"""Bench test: cameras + IMU + localization (robot/estimation/localization.py), no driving. Prints the pose live.

Usage:
    python tools/localization_test.py            # with the Arduino (/dev/ttyACM0 on the Pi, COM3 on Windows)
    python tools/localization_test.py --no-imu   # cameras only (tags alone)
    Encoders are used automatically whenever the Arduino streams them.
    add --debug to also print what each camera computes from each tag on its own
    add --preview to view the map and both cameras in a browser (URL is printed)
    add --log run.csv to record every loop (estimate, tag fix, gyro) for analysis
    add --drive to drive the robot from the preview page (needs --preview and the Arduino)
    the preview page also has a tests panel (mark origin, still, drive 1-2 m, spin 360):
    see robot/debug/bench_tests.py. Results go to tests.csv.

Keep the robot still until "tracking" appears (it maps the tags it sees), then move
it by hand to tape marks and compare. Pose is relative to where it started:
x forward, y left, heading CCW positive. Ctrl+C to quit.
"""

import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `robot` importable
from robot.estimation.localization import create_localization

NoIMU = lambda: SimpleNamespace(update=lambda: None, close=lambda: None,
                                get_encoder_positions=lambda: (0.0, 0.0))   # no encoders, no gyro


no_imu = "--no-imu" in sys.argv
if no_imu:
    io = NoIMU()
else:
    from robot.estimation.arduino_io import ArduinoIO
    default_port = "COM3" if sys.platform == "win32" else "/dev/ttyACM0"
    values = {sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--log"}   # not the port
    port = next((a for a in sys.argv[1:] if not a.startswith("-") and a not in values), default_port)
    print(f"opening Arduino on {port}...", flush=True)
    io = ArduinoIO.from_config(port, Path(__file__).resolve().parents[1] / "config" / "robot.yaml")
print("opening cameras (if this hangs, another program has them open)...", flush=True)
est = create_localization(io)
print("cameras open", flush=True)
if no_imu:
    # Nothing senses motion, so allow ~3 cm / 3 deg per loop and lean on the tags.
    est.cfg["unsensed_xy_std"], est.cfg["unsensed_heading_std"] = 0.03, 0.05
else:
    # Used only while the encoders aren't streaming: then nothing senses position.
    est.cfg["unsensed_xy_std"], est.cfg["unsensed_heading_std"] = 0.03, 0.002

debug = "--debug" in sys.argv
recent = {}   # (camera_id, tag_id) -> (detection, time seen); each poll holds only part of a frame pair
_poll = est.tag_source.poll
def poll():
    d = _poll()
    now = time.monotonic()
    for det in d:
        recent[(det.camera_id, det.tag_id)] = (det, now)
    return d


def fresh_dets(now, max_age=0.3):
    """Latest detection of each tag in each camera, if seen within max_age seconds."""
    return [det for det, t in recent.values() if now - t < max_age]
est.tag_source.poll = poll
if not debug:
    est.log = lambda msg: print("\n" + msg)   # keep messages off the live status line

log_file = None
if "--log" in sys.argv:
    import csv
    log_path = sys.argv[sys.argv.index("--log") + 1]
    log_file = open(log_path, "w", newline="")
    map_log_path = str(Path(log_path).with_name(Path(log_path).stem + "_map.csv"))   # run_map.csv: how each tag was mapped
    map_written = 0
    log = csv.writer(log_file)
    log.writerow(["t", "state", "x", "y", "heading_deg", "std_xy", "std_heading_deg",
                  "fix_x", "fix_y", "fix_heading_deg", "fix_reproj_px", "fix_tags", "fix_result",
                  "gyro_yaw_deg", "gyro_status", "enc_left", "enc_right", "enc_status", "mapped", "imu_still", "accel_spread"])
    print(f"logging to {log_path}")


def log_row(now):
    p, P, f = est.get_pose(), est.ekf.P if est.ekf is not None else None, est.fix
    yaw = getattr(io, "yaw", None)
    enc = io.get_encoder_positions()
    log.writerow([f"{now:.3f}", est.state, f"{p['x']:.4f}", f"{p['y']:.4f}", f"{math.degrees(p['theta']):.3f}",
                  "" if P is None else f"{math.sqrt(P[0, 0] + P[1, 1]):.4f}",
                  "" if P is None else f"{math.degrees(math.sqrt(P[2, 2])):.3f}",
                  *(("", "", "", "", "") if f is None else
                    (f"{f.x:.4f}", f"{f.y:.4f}", f"{math.degrees(f.heading):.3f}", f"{f.reprojection_error:.2f}",
                     " ".join(map(str, f.tag_ids)))),
                  est.fix_result or "", "" if yaw is None else f"{math.degrees(yaw):.3f}", est.gyro_status,
                  f"{enc[0]:.4f}", f"{enc[1]:.4f}", est.encoder_status, " ".join(map(str, est.tag_map.ids)),
                  int(est.still), "" if est.accel_spread is None else f"{est.accel_spread:.3f}"])


# Driving from the web page. The page sends commands only while a control is held; with no
# command for DRIVE_TIMEOUT_S the robot is stopped (key released, tab closed, network drop).
DRIVE_TIMEOUT_S = 0.5   # the page repeats every 0.1 s; this rides out Wi-Fi hiccups
drive_enabled = "--drive" in sys.argv and not no_imu
drive_cmd = {"forward": 0.0, "turn": 0.0, "t": 0.0}
drive_lock = threading.RLock()   # (re-entrant: on_command calls apply_drive) the web thread and the main loop both apply commands


def on_command(cmd):
    if tests is not None:
        tests.cancel()   # any manual command takes over from a running test
    if not drive_enabled:
        return "driving is off: restart with --drive" + (" (needs the Arduino, not --no-imu)" if no_imu else "")
    with drive_lock:
        drive_cmd.update(forward=max(-0.5, min(0.5, cmd["forward"])), turn=max(-1.6, min(1.6, cmd["turn"])),
                         t=time.monotonic())
        apply_drive(drive_cmd["t"])   # now, from this web thread, instead of waiting for the main loop
    if cmd["forward"] or cmd["turn"]:
        return f"driving: {drive_cmd['forward']:+.2f} m/s, {math.degrees(drive_cmd['turn']):+.0f} deg/s"
    return "stopped"


def apply_drive(_now=None):
    if not drive_enabled:
        return
    with drive_lock:   # read and send together, so an older command can't follow a newer one
        fresh = time.monotonic() - drive_cmd["t"] < DRIVE_TIMEOUT_S
        auto = tests.command if tests is not None else None
        v, w = (drive_cmd["forward"], drive_cmd["turn"]) if fresh else (auto or (0.0, 0.0))
        half = est.track_width / 2
        io.set_wheel_speeds(v - w * half, v + w * half)


view = preview = tests = None
if "--preview" in sys.argv:
    from robot.debug.bench_tests import BenchTests
    tests = BenchTests(est, io=None if no_imu else io, track_width=est.track_width)
    from robot.debug.localization_view import TopDown, camera
    from robot.debug.web_preview import WebPreview
    cams = {cam.camera_id: cam for cam in est.tag_source.cameras}

    def on_exposure(camera_id, value):
        if camera_id not in cams:
            return f"no camera {camera_id}"
        error = cams[camera_id].set_exposure(value)
        if error:
            return error
        return (f"{camera_id} exposure {value / 10:.1f} ms. Not saved: to keep it, set "
                f"exposure_time_absolute: {int(value)} in config/camera_{camera_id}.yaml")

    exposure = {c: (cam.config.get("controls") or {}).get("exposure_time_absolute", 60) for c, cam in cams.items()}
    preview = WebPreview(on_command=on_command, on_exposure=on_exposure, exposure=exposure,
                         on_test=lambda name: tests.action(name, can_drive=drive_enabled))
    view = TopDown(est)
    if drive_enabled:
        print("driving enabled from the preview page (hold W/A/S/D; Space stops)")
print("hold still: surveying tags")

def status_chips(now):
    """[(text, BGR colour)] for the map: green = fine, red = a problem, gray = info."""
    ok, bad, info = (80, 220, 80), (70, 70, 235), (170, 170, 170)
    if no_imu:
        return [("gyro off (--no-imu)", info)]
    if io.down_since is not None:
        return [(f"Arduino DISCONNECTED {now - io.down_since:.0f} s", bad)]
    chips = []
    if est.gyro_status == "ok":
        chips.append(("gyro OK", ok))
    elif est.gyro_age is None:
        chips.append(("gyro NO DATA yet", bad))
    else:
        chips.append((f"gyro NO DATA {est.gyro_age:.1f} s", bad))
    chips.append(("encoders OK", ok) if est.encoder_status == "ok" else ("encoders NO DATA", bad))
    if est.state == est.TRACKING and est.accel_spread is not None:
        chips.append(("still", info) if est.still else ("moving", info))
    if getattr(io, "alarm", None):
        chips.append((f"MOTOR ALARM {io.alarm}", bad))
    ms = loop_ms["loop"]
    chips.append((f"loop {ms:.0f} ms (loc {loop_ms['localize']:.0f}, view {loop_ms['view']:.0f})",
                  ok if ms < 50 else (70, 200, 255) if ms < 120 else bad))
    return chips


def gyro_text(now):
    if no_imu:
        return "gyro off (--no-imu)"
    if io.down_since is not None:
        return f"gyro DISCONNECTED {now - io.down_since:.0f}s (reconnecting)"
    enc = {"ok": ", encoders OK", "lost": ", encoders NO DATA"}.get(est.encoder_status, "")
    if getattr(io, "alarm", None):
        enc += f", MOTOR DRIVER ALARM {io.alarm} (motors stopped: check wiring/load, power-cycle the drivers)"
    if est.gyro_status == "ok":
        motion = "" if est.state != est.TRACKING else (", IMU: still" if est.still else ", IMU: moving")
        return f"gyro OK ({est.gyro_age * 1000:.0f} ms ago){motion}{enc}"
    if est.gyro_age is None:
        return f"gyro NO DATA yet (Arduino calibrating?){enc}"
    return f"gyro NO DATA for {est.gyro_age:.1f}s{enc}"


# The Arduino link and motor commands run in their own thread at 50 Hz: the main loop (cameras,
# localization, drawing) manages only a few loops a second on the Pi, too slow to stop on time.
# Only this thread reads the serial port (io.update); the main loop just reads its values.
running = True
loop_ms = {"loop": 0.0, "localize": 0.0, "view": 0.0}   # smoothed main-loop timings, for the map


def io_loop():
    while running:
        t = time.monotonic()
        try:
            io.update()
        except Exception as e:   # keep the link alive; report and carry on
            print(f"\nio thread (serial): {e!r}")
        try:
            if tests is not None:
                tests.update(t)
            apply_drive(t)
        except Exception as e:
            # Never leave the last speed standing: io.update() would keep repeating it.
            print(f"\nio thread (driving): {e!r}; stopping")
            if tests is not None:
                tests.cancel(f"error: {e!r}")
            try:
                io.set_wheel_speeds(0.0, 0.0)
            except Exception:
                pass
        time.sleep(max(0.0, 0.02 - (time.monotonic() - t)))


io_thread = threading.Thread(target=io_loop, daemon=True)
io_thread.start()


def smooth(key, ms):
    loop_ms[key] = ms if loop_ms[key] == 0 else 0.8 * loop_ms[key] + 0.2 * ms


last_print, last_preview, was_down = 0.0, 0.0, False
try:
    while True:
        t0 = time.monotonic()
        if not no_imu and was_down and io.connected:
            print("\nArduino reconnected: hold still while the gyro recalibrates")
        was_down = not no_imu and not io.connected
        odom = tests.odometry() if tests is not None else None
        est.periodic()
        if tests is not None:
            tests.sync(odom)
        smooth("localize", (time.monotonic() - t0) * 1000)
        if log_file and est.state == est.TRACKING:
            log_row(t0)
        if log_file and len(est.map_events) > map_written:   # rewrite the map log when a tag joins
            import csv as _csv
            with open(map_log_path, "w", newline="") as f:
                w = _csv.DictWriter(f, fieldnames=list(est.map_events[0]))
                w.writeheader()
                for e in est.map_events:
                    w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in e.items()})
            map_written = len(est.map_events)
        if preview and t0 - last_preview > 0.1:   # 10 frames a second on the page
            last_preview = t0
            tv = time.monotonic()
            fresh = fresh_dets(t0)
            preview.show("map", view.draw({d.tag_id for d in fresh}, tests.lines(), fresh,
                                          chips=status_chips(t0), ghost=tests.origin, route=tests.view()))
            for cam in est.tag_source.cameras:
                frame = cam.latest()
                if frame is not None:
                    preview.show(cam.camera_id, camera(frame, fresh, est.tag_map))
            smooth("view", (time.monotonic() - tv) * 1000)
        if t0 - last_print > 0.25:
            last_print = t0
            p, fix = est.get_pose(), est.last_fix
            gyro = gyro_text(t0)
            line = (f"{est.state:9s}  x {p['x'] * 100:+7.1f} cm  y {p['y'] * 100:+7.1f} cm  "
                    f"hdg {math.degrees(p['theta']):+7.2f} deg  {gyro}  map {est.tag_map.ids}")
            if fix:
                line += (f"  | tag fix x {fix.x * 100:+6.1f} y {fix.y * 100:+6.1f} "
                         f"hdg {math.degrees(fix.heading):+6.1f}  reproj {fix.reprojection_error:.2f} px")
            if not debug:
                print("\r" + line + "   ", end="")
            else:
                print(line)
                for d in sorted(fresh_dets(t0), key=lambda d: (d.tag_id, d.camera_id)):
                    edge = min(np.linalg.norm(d.corners - np.roll(d.corners, -1, axis=0), axis=1))
                    msg = f"    tag {d.tag_id} {d.camera_id:5s} {edge:5.1f} px"
                    if d.tag_id in est.tag_map:
                        for k, g in enumerate(est.localizer.solve_single(d)):
                            msg += (f"   {'alone' if k == 0 else 'mirror'} -> x {g[0] * 100:+6.1f} "
                                    f"y {g[1] * 100:+6.1f} hdg {math.degrees(g[2]):+6.1f}")
                    print(msg)
        smooth("loop", (time.monotonic() - t0) * 1000)
        time.sleep(max(0.0, 0.02 - (time.monotonic() - t0)))
except KeyboardInterrupt:
    print()
finally:
    running = False
    io_thread.join(timeout=1)
    est.tag_source.close()
    io.close()
    if log_file:
        log_file.close()

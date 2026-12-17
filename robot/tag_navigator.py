"""Connects the AprilTag mapping and localization to the Drivetrain in main.py.

TagNavigator is a DrivetrainIO, so Drivetrain drives through it as before. Behind it:
    - an io thread (50 Hz) talks to the Arduino and runs the 360 degree mapping spin
    - a localization thread reads the cameras and corrects the pose with the tags
    - main.py's loop runs the mission
map_surroundings() is the startup step: survey the tags in view, spin to map the rest,
check the map and lock it. After that pose() is the tag-corrected pose.
"""

import math
import threading
import time
from pathlib import Path

import yaml

from robot.debug import bench_tests
from robot.debug.bench_tests import BenchTests
from robot.estimation.localization import create_localization
from subsystems.drivetrain.drivetrain_io import DrivetrainIO

ROOT = Path(__file__).resolve().parents[1]
LOOP_S = 0.02

# Startup mapping spin (bench_tests.py's "localize"), tuned for speed. The bench tool keeps its own
# slower defaults: at each stop it waits up to 20 s for an unmapped tag in view, and turns up to
# 3 laps while any tag is still unmapped.
MAPPING_MAX_WAIT_S = 5.0   # at a stop, wait at most this long for an unmapped tag in view
MAPPING_MAX_LAPS = 1       # one lap; a tag that hasn't been mapped by then isn't used
MAPPING_TIME_LIMIT_S = 600.0   # give up on the spin after this long (the bench tool's limit shrinks with the laps)
PROGRESS_EVERY_S = 10.0    # print what the spin is doing this often


class TagNavigator(DrivetrainIO):
    def __init__(self, port=None, sim=False, spray_enabled=True):
        """port: the Arduino's serial port (real robot). sim=True needs no hardware."""
        cfg = yaml.safe_load((ROOT / "config" / "robot.yaml").read_text())
        radius, track = float(cfg["wheel_radius"]), float(cfg["wheel_base"])
        if sim:
            from robot.sim.sim_arduino import SimArduino
            self.arduino = SimArduino(radius, track)
            self.localization = create_localization(self.arduino, sim_pose=self.arduino.true_pose)
        else:
            from robot.estimation.arduino_io import ArduinoIO
            self.arduino = ArduinoIO.from_config(port, ROOT / "config" / "robot.yaml")
            self.localization = create_localization(self.arduino)
        self.spray_enabled = spray_enabled
        # Remember what the cameras report, for the status messages while surveying
        self._seen = {}   # (camera, tag) -> time last detected
        source = self.localization.tag_source
        poll = source.poll
        def recording_poll():
            dets = poll()
            now = time.monotonic()
            for d in dets:
                self._seen[(d.camera_id, d.tag_id)] = now
            return dets
        source.poll = recording_poll
        self.tests = BenchTests(self.localization, io=self.arduino, track_width=track)
        self._half_track = track / 2
        self._mapping = False    # True while the mapping spin owns the wheels
        self._error = None       # exception that stopped a background thread
        self._running = True
        self._threads = [threading.Thread(target=self._run, args=(step,), daemon=True)
                         for step in (self._io_step, self._localization_step)]
        for thread in self._threads:
            thread.start()

    # Background threads

    def _run(self, step):
        try:
            while self._running:
                start = time.monotonic()
                step()
                time.sleep(max(0.0, LOOP_S - (time.monotonic() - start)))
        except Exception as e:   # reported by check(), so the robot doesn't drive on blind
            self._error = e
            self.arduino.set_wheel_speeds(0.0, 0.0)

    def _io_step(self):
        self.arduino.update()
        self.tests.update(time.monotonic())
        if self._mapping:
            v, w = self.tests.command or (0.0, 0.0)
            self.arduino.set_wheel_speeds(v - w * self._half_track, v + w * self._half_track)

    def _localization_step(self):
        odometry = self.tests.odometry()
        self.localization.periodic()
        self.tests.sync(odometry)

    def check(self):
        """Raise if it is no longer safe to drive. Call every loop."""
        if self._error is not None:
            raise RuntimeError(f"localization or serial thread stopped: {self._error!r}")
        if self.arduino.down_since is not None:
            raise RuntimeError("lost the Arduino connection")
        if self.arduino.alarm:
            raise RuntimeError(f"motor driver alarm: {self.arduino.alarm}")
        # Only once they have started: the Arduino takes a few seconds to boot
        last = self.arduino.last_enc_t
        if last is not None and time.monotonic() - last > 1.0:
            raise RuntimeError("encoders stopped reporting")

    # Startup

    def map_surroundings(self):
        """Generator: yields once per main loop until the tags around the robot are mapped."""
        self._start = time.monotonic()
        print("Mapping: hold still, surveying the tags in view (at least one must be visible)")
        next_report = time.monotonic() + 3.0
        while not (self.localization.is_ready() and self.localization.encoder_status == "ok"):
            yield
            now = time.monotonic()
            if now >= next_report:
                next_report = now + 5.0
                print("Mapping: still surveying. " + self._survey_status(now))
        bench_tests.LOCALIZE_WAIT_S = MAPPING_MAX_WAIT_S
        bench_tests.LOCALIZE_MAX_LAPS = MAPPING_MAX_LAPS
        # BenchTests works out its time limit from LOCALIZE_MAX_LAPS; keep the long one for localize
        default_limit = BenchTests._time_limit
        self.tests._time_limit = lambda t: (MAPPING_TIME_LIMIT_S if t["kind"] == "localize"
                                            else default_limit(t))
        surveyed = time.monotonic()
        times = {}   # what the spin spent its time on (s)
        self._mapping = True
        try:
            print("Mapping: " + self.tests.action("localize"))
            last = next_report = time.monotonic()
            while self.tests.test is not None:
                test = self.tests.test or {}
                phase = test.get("phase")
                if phase == "dwell" and test.get("waiting_on"):
                    phase = "waiting on unmapped tags"
                yield
                now = time.monotonic()
                times[phase] = times.get(phase, 0.0) + now - last
                last = now
                if now >= next_report:
                    next_report = now + PROGRESS_EVERY_S
                    turned = abs(math.degrees(self.tests.turned))
                    print(f"Mapping: {now - surveyed:.0f} s in, turned {turned:.0f} deg, "
                          f"{phase or 'finishing'}, {len(self.localization.tag_map)} tags mapped")
        finally:
            self._mapping = False
            self.arduino.set_wheel_speeds(0.0, 0.0)
        result = self.tests.result or "no result"
        print("\n".join([result, *self.tests.result_lines]))
        names = {"dwell": "holding still", "turn": "turning", "refine": "checking the map",
                 "apply": "checking the map", "settle": "settling"}
        spent = {}
        for phase, s in times.items():
            name = names.get(phase, phase or "other")
            spent[name] = spent.get(name, 0.0) + s
        print(f"Mapping took {time.monotonic() - self._start:.0f} s: survey {surveyed - self._start:.0f} s, "
              + ", ".join(f"{name} {s:.0f} s" for name, s in sorted(spent.items(), key=lambda kv: -kv[1])))
        # "stalled" (not enough power to turn) still reports "done", with an incomplete map
        if not result.startswith("localize done") or "stopped early" in result:
            raise RuntimeError(f"mapping failed, not drawing: {result}")

    def _survey_status(self, now):
        """What the cameras and the Arduino are doing, for when the survey seems stuck."""
        parts = []
        for cam in getattr(self.localization.tag_source, "cameras", []):
            if not hasattr(cam, "frame_count"):
                continue   # simulated camera
            tags = sorted(t for (c, t), seen in self._seen.items() if c == cam.camera_id and now - seen < 2.0)
            frame = cam.latest()
            if frame is None:
                state = "NO PICTURES (another program using it? unplugged?)"
            elif now - frame.t > 1.0:
                state = f"pictures STOPPED {now - frame.t:.0f} s ago"
            else:
                state = "pictures OK"
            parts.append(f"{cam.camera_id} camera: {state}, sees tags {tags or 'none'}")
        if not parts:
            tags = sorted({t for (c, t), seen in self._seen.items() if now - seen < 2.0})
            parts.append(f"sees tags {tags or 'none'}")
        enc = "OK" if self.localization.encoder_status == "ok" else "NOT REPORTING"
        parts.append(f"encoders {enc}")
        return "; ".join(parts)

    def pose(self):
        """(x, y, theta) in the frame the robot started in."""
        x, y, theta = self.tests.pose()
        return x, y, math.atan2(math.sin(theta), math.cos(theta))

    # DrivetrainIO, used by Drivetrain

    def set_velocity(self, left_vel, right_vel):
        if not self._mapping:
            self.arduino.set_wheel_speeds(left_vel, right_vel)

    def get_encoder_positions(self):
        return self.arduino.get_encoder_positions()

    def spray_dot(self, duration):
        if self.spray_enabled:
            self.arduino.spray(duration)

    def update(self):
        pass   # the io thread does this

    def close(self):
        self._running = False
        for thread in self._threads:
            thread.join(timeout=1)
        self.arduino.close()     # stops and brakes
        source = self.localization.tag_source
        if hasattr(source, "close"):
            source.close()       # cameras

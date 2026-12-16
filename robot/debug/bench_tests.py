"""Accuracy tests run from the preview page (tools/localization_test.py --preview --drive).

Measuring:
    "mark origin" saves the current pose estimate. From then on the map shows, continuously, how
    far the estimate says the robot is from that spot: forward / left of where it faced, and the
    heading change. Put tape at the wheels when you mark it, move the robot, and compare that
    readout with the tape measure.

Tests (each marks the origin first, so the readout starts at zero):
    still     30 s without moving: how much the estimate wobbles (noise floor)
    forward   drive 1 or 2 m straight ahead (or back), stopping when the ESTIMATE says it got
              there; then tape-measure where it really is. The gap is the localization error.
    spin      turn 360 deg in place by the estimate; then check the wheels against the tape.
    go to origin (does not re-mark): turn toward the marked origin, drive to it, then turn to
              the heading it was marked with. Then the tape at the origin shows the error.

Results are shown on the map and appended to tests.csv, with an empty column for what you measured.
Any manual drive command (keys, buttons, STOP, Space) cancels a running test.
"""

import csv
import math
import threading
import time
from pathlib import Path

import numpy as np

from robot.geometry import wrap_angle

# The BLD-510B drivers stop a wheel below 6% duty, which with Mason's gearing (15:1, 2800 rpm at
# full duty, 0.1 m wheels) is about 0.12 m/s per wheel. So nothing here asks a wheel for less than
# 0.13 m/s: the tests drive at a steady speed and rely on the brake ("X") to stop short.
DRIVE_SPEED = 0.15        # m/s, cruising
DRIVE_MIN_SPEED = 0.13    # m/s, slowest a wheel reliably turns
DRIVE_SLOW_GAIN = 0.5     # speed = gain x distance left: eases from 0.15 to 0.13 m/s in the last 30 cm
SPIN_RATE = math.radians(35)       # wheels at 0.19 m/s on the 0.61 m track
SPIN_MIN_RATE = math.radians(26)   # wheels at 0.14 m/s
SPIN_SLOW_GAIN = 1.0      # rate = gain x angle left
STALL_S = 2.0             # no progress for this long while creeping: stop where it is
# Moves stop this long early, because the robot keeps going for a moment after the stop command.
# Starting guesses; each drive or spin test then corrects them from its own overshoot.
DRIVE_LEAD_S = 0.10
TURN_LEAD_S = 0.15
SETTLE_S = 1.5            # wait after stopping before reading the result (robot coasts, filter catches up)
STILL_S = 30.0
STOP_AT = 0.005           # m: close enough
GYRO_FRESH_S = 0.3        # gyro reading older than this: use the encoders' heading
CONFIRM = {"path:waypoints": "paint arrow", "mason": "Mason's arrow"}   # actions that preview first
CONFIRM_S = 30.0          # time to confirm a preview
# Paint arrow is centred on where the robot is and scaled to fit inside the mapped tags: every
# point at least TAG_CLEARANCE from the nearest tag (robot half-length ~0.3 m + ~0.5 m for the
# cameras to keep tags in view), between PATH_SCALE_MIN and PATH_SCALE_MAX times the CSV size.
# (Mason's arrow is his code and his file: not scaled or moved.)
TAG_CLEARANCE = 0.8
PATH_SCALE_MIN, PATH_SCALE_MAX = 1.0, 2.5
# Localize: turn in steps and hold still between them, because mapping skips frames taken while
# turning (blur, uncertain heading) and the slowest spin the drivers allow is above that limit.
LOCALIZE_STEP = math.radians(25)   # about a third of a camera's view
LOCALIZE_DWELL_S = 2.0             # still time per step: enough sightings to map a tag
LOCALIZE_MAX_LAPS = 3
LOCALIZE_WAIT_S = 20.0            # at a stop, keep still up to this long while a yellow tag is in view
PAINT_SCALE = 1.3                 # paint arrow: this much bigger than the fit inside the tags
WHEEL_CLEAR = 0.07                # m: a wheel's centre stays this far from paint already down (the right
                                  # wheel runs 7.5 cm beside the line it is painting, so more is not possible)
STOP_AT_TURN = math.radians(1.0)   # the slowest turn the drivers allow (~30 deg/s) can't settle finer
GOTO_CLOSE = 0.015        # m: close enough to a goal
GOTO_TRIES = 8            # approaches (each may back up or line up again) before giving up
GOTO_TURN_TOL = math.radians(1.0)   # final heading at the origin
PULSE_BELOW = 0.06        # m: closer than this, drive by a timed pulse instead of watching the position
BACK_OFF_BELOW = 0.08     # m: beside the goal and closer than this: back off and come in again
BACK_OFF = 0.15           # m: how far to back off
PAUSE_S = 0.4             # wait after each stop before measuring (the robot settles, like Mason's SETTLE_TIME)
DRIVE_TOL = 0.01          # m: drive tests correct until this close
TURN_TOL = math.radians(1.5)   # turns correct until this close
MAX_CORRECTIONS = 3       # slow correction moves after the first stop

ACTIONS = {   # web action -> (kind, target, sign, label)
    "still": ("still", STILL_S, 1, "still 30 s"),
    "fwd1": ("drive", 1.0, 1, "forward 1 m"),
    "fwd2": ("drive", 2.0, 1, "forward 2 m"),
    "back2": ("drive", 2.0, -1, "back 2 m"),
    "spinl": ("spin", 2 * math.pi, 1, "spin 360 left"),
    "spinr": ("spin", 2 * math.pi, -1, "spin 360 right"),
}


class _MapSnapshot:
    """A copy of the tag map's tags for the refinement thread (the live map keeps changing)."""

    def __init__(self, tags, tag_size):
        self.tags, self.tag_size = tags, tag_size

    def __contains__(self, tag_id):
        return tag_id in self.tags


class BenchTests:
    """est: Localization. io, track_width: when given, update() may run in a fast thread: between
    est updates it moves the pose on with the encoder and gyro readings since (see sync())."""

    def __init__(self, est, log_path="tests.csv", io=None, track_width=None):
        self.est = est
        self.io, self.track_width = io, track_width
        self._anchor = None        # (est pose, odometry reading) from the last sync()
        self._speed = (0.0, 0.0)   # measured (m/s, rad/s) of the fast pose, smoothed
        self._prev = None          # (time, pose) for that
        self.lead = {"drive": DRIVE_LEAD_S, "spin": TURN_LEAD_S}   # learned stop leads (s)
        self.log_path = Path(log_path)
        self.lock = threading.Lock()
        self.origin = None         # (x, y, heading) of the marked spot
        self.turned = 0.0          # total heading change since the mark, unwrapped (rad)
        self._last_th = None
        self.test = None           # running test (dict), or None
        self.command = None        # (forward m/s, turn rad/s) the running test wants, or None
        self.result = None         # text of the last finished test
        self.result_lines = []     # extra result lines (localize: what the map check found)
        self.status = "no test running"
        self.route = None          # (planned path, painted trail) of the last finished path, for the map
        self.preview = None        # planned path shown before the confirming click
        self.path_scale = 1.0      # scale of the last paint arrow layout
        self._pending = None       # (action, time) waiting for that click

    # Called from the web page thread

    def action(self, name, can_drive=True):
        with self.lock:
            if name not in CONFIRM:   # any other button cancels a preview waiting for confirmation
                self._pending, self.preview = None, None
            if name != "stop":
                self.result_lines = []
            if name == "stop":
                return self._abort("stopped")
            if name == "resetmap":
                self._abort("map reset")
                self.origin, self.route, self.result_lines = None, None, []
                self.est.request_reset()
                return "map cleared: hold still while it surveys the tags in view again (this spot is the new origin)"
            if self.est.state != self.est.TRACKING or getattr(self.est, "reset_pending", False):
                return "wait until the map says tracking"
            if name == "origin":
                self._abort(None)
                self._mark()
                self.route = None
                return "origin marked: the map now shows the distance from here"
            if name == "goorigin":
                return self._start_goto(can_drive)
            if name in CONFIRM:
                # First click: show the arrow on the map from where the robot is. Second click: go.
                pending, self._pending = self._pending, None
                if not (pending and pending[0] == name and time.monotonic() - pending[1] < CONFIRM_S):
                    if not can_drive:
                        return "driving is off: restart with --drive"
                    try:
                        self.preview = self._preview_path(name)
                    except Exception as e:
                        return f"can't preview: {e!r}"
                    self._pending = (name, time.monotonic())
                    size = (f" at {self.path_scale:.2f}x ({self.path_scale:.2f} m long)"
                            if name.startswith("path:") else "")
                    return (f"preview: {CONFIRM[name]}{size} shown on the map (dashed). "
                            f"Click it again within {CONFIRM_S:.0f} s to start; any other button cancels")
                self.preview = None
            if name == "localize":
                return self._start_localize(can_drive)
            if name == "mason":
                return self._start_mason(can_drive)
            if name.startswith("path:"):   # e.g. "path:waypoints" drives robot/waypoints.csv
                return self._start_path(name[5:], can_drive)
            if name not in ACTIONS:
                return f"unknown test {name}"
            kind, target, sign, label = ACTIONS[name]
            if kind != "still" and not can_drive:
                return "driving is off: restart with --drive"
            self._mark()
            self.test = dict(kind=kind, target=target, sign=sign, label=label, t0=time.monotonic(),
                             phase="run", settle_t=None, samples=[], start=self.origin)
            self.status = f"running: {label} (watch the map for progress and the result)"
            self.result = None
            return self.status

    def cancel(self, reason="cancelled by manual driving"):
        with self.lock:
            if self.test is not None:
                self._abort(reason)

    # Odometry between localization updates (the main loop runs only a few times a second)

    def odometry(self):
        """(distance, heading) from the raw sensors: encoder average, and gyro yaw if it is
        working, else encoder heading. Take it right before est.periodic() and pass it to sync()."""
        if self.io is None:
            return None
        left, right = self.io.get_encoder_positions()
        yaw, t = getattr(self.io, "yaw", None), getattr(self.io, "last_gyro_t", None)
        # The gyro's own freshness, not est.gyro_status, which the slow main loop updates.
        gyro = yaw is not None and t is not None and time.monotonic() - t < GYRO_FRESH_S
        return ((left + right) / 2, ("g", yaw) if gyro else ("e", (right - left) / self.track_width))

    def sync(self, odom):
        """Call right after est.periodic(), with odometry() taken just before it."""
        if odom is not None and self.est.state == self.est.TRACKING:
            p = self.est.get_pose()
            with self.lock:
                self._anchor = ((p["x"], p["y"], p["theta"]), odom)

    # Called often (a fast thread, or the main loop)

    def update(self, now):
        with self.lock:
            pose = self._pose()
            # Speed from the raw odometry, not from the pose, which jumps when a tag fix arrives.
            odom = self.odometry()
            if odom is not None:
                if self._prev is not None and now - self._prev[0] > 1e-3:
                    dt, (d0, h0) = now - self._prev[0], self._prev[1]
                    v = abs(odom[0] - d0) / dt
                    w = wrap_angle(odom[1][1] - h0[1]) / dt if odom[1][0] == h0[0] else self._speed[1]
                    self._speed = (0.7 * self._speed[0] + 0.3 * v, 0.7 * self._speed[1] + 0.3 * w)
                self._prev = (now, odom)
            if self.origin is not None:
                self.turned += wrap_angle(pose[2] - self._last_th)
                self._last_th = pose[2]
            t = self.test
            if t is None:
                self.command = None
                return
            if self.est.state != self.est.TRACKING:
                self._abort("localization lost")
                return
            if now - t["t0"] > self._time_limit(t):
                self._abort("took too long")
                return
            if t["kind"] != "still" and t["phase"] != "settle":
                # The test stops by the estimate; if a sensor drops out the estimate may stop
                # moving, so don't keep driving on it.
                if getattr(self.est, "encoder_status", "ok") == "lost":
                    self._abort("encoders stopped streaming")
                    return
                if getattr(self.est, "gyro_status", "ok") == "lost":
                    t["no_gyro"] = True   # heading from the encoders alone: still drives, but say so
            if t["phase"] == "settle":
                self.command = (0.0, 0.0)
                if now - t["settle_t"] >= SETTLE_S:
                    self._finish(now)
                return
            if t["kind"] == "still":
                self.command = None
                t["samples"].append(pose)
                if now - t["t0"] >= STILL_S:
                    self._finish(now)
                return
            if t["kind"] == "goto":
                self._goto_step(now, pose)
                return
            if t["kind"] == "mason":
                self._mason_step(now, pose)
                return
            if t["kind"] == "localize":
                self._localize_step(now)
                return
            fwd, left, dth = self._relative(pose)
            if t["phase"] == "pause":   # stopped, waiting for the robot to settle before checking
                self.command = (0.0, 0.0)
                if now >= t["pause_until"]:
                    self._check(now, fwd, left)
                return
            if t["phase"] == "correct":   # a timed pulse at the slowest speed, then stop and check
                if now >= t["pulse_end"]:
                    self._stop(now)
                elif t["kind"] == "drive":
                    v = t["dir"] * t["sign"] * DRIVE_MIN_SPEED
                    w = -1.5 * dth - 2.0 * (1 if v > 0 else -1) * left
                    self.command = (v, max(-0.3, min(0.3, w)))
                else:
                    self.command = (0.0, t["dir"] * t["sign"] * SPIN_MIN_RATE)
                return
            if t["kind"] == "drive":
                rem = t["target"] - t["sign"] * fwd          # > 0: not there yet; < 0: went past
                d = t.get("dir", 1)                          # 1 = toward the target, -1 = backing up
                if d * rem <= STOP_AT + self._speed[0] * self.lead["drive"]:
                    self._stop(now)
                    return
                if self._stalled(t, now, d * t["sign"] * fwd):
                    return
                speed = DRIVE_MIN_SPEED if t["phase"] == "correct" else \
                    min(DRIVE_SPEED, max(DRIVE_MIN_SPEED, DRIVE_SLOW_GAIN * rem))
                v = d * t["sign"] * speed
                w = -1.5 * dth - 2.0 * (1 if v > 0 else -1) * left    # hold the heading and the line
                self.command = (v, max(-0.3, min(0.3, w)))
            else:
                rem = t["target"] - t["sign"] * self.turned
                d = t.get("dir", 1)
                if d * rem <= STOP_AT_TURN + abs(self._speed[1]) * self.lead["spin"]:
                    self._stop(now)
                    return
                if self._stalled(t, now, d * t["sign"] * self.turned / 10):   # 1 deg ~ 1.7 mm of "progress"
                    return
                rate = SPIN_MIN_RATE if t["phase"] == "correct" else \
                    min(SPIN_RATE, max(SPIN_MIN_RATE, SPIN_SLOW_GAIN * rem))
                self.command = (0.0, d * t["sign"] * rate)

    def _stop(self, now):
        """Brake, then check the result after PAUSE_S (see _check)."""
        t = self.test
        if "stop_speed" not in t:   # the first stop is what the lead learns from
            t["stop_speed"] = self._speed
        t["phase"], t["pause_until"] = "pause", now + PAUSE_S
        t.pop("best", None)   # stall detection starts over for the next move
        self.command = (0.0, 0.0)

    def _check(self, now, fwd, left):
        """After a stop: within tolerance, or out of corrections, finish; else correct."""
        t = self.test
        if t["kind"] == "drive":
            rem, tol = t["target"] - t["sign"] * fwd, DRIVE_TOL
        else:
            rem, tol = t["target"] - t["sign"] * self.turned, TURN_TOL
        if "first_over" not in t:
            t["first_over"] = -rem   # overshoot of the first stop, for learning the lead
        if abs(rem) <= tol or t.get("corrections", 0) >= MAX_CORRECTIONS:
            self._settle(now)
            return
        t["corrections"] = t.get("corrections", 0) + 1
        t["dir"] = 1 if rem > 0 else -1
        t["phase"] = "correct"
        # Small moves can't be stopped by watching the position (the robot reacts too late), so
        # drive at the slowest speed for exactly as long as the distance needs: a delay shifts
        # the move but doesn't lengthen it.
        speed = DRIVE_MIN_SPEED if t["kind"] == "drive" else SPIN_MIN_RATE
        t["pulse_end"] = now + abs(rem) / speed

    # For the map

    def lines(self):
        """[(text, BGR colour)] for the map: distance from the origin, the running test, the last result."""
        with self.lock:
            out = []
            if self.origin is not None:
                fwd, left, dth = self._relative(self._pose())
                out.append((f"from origin: fwd {fwd * 100:+.1f}  left {left * 100:+.1f}  "
                            f"dist {math.hypot(fwd, left) * 100:.1f} cm   turn {math.degrees(dth):+.1f} deg "
                            f"(total {math.degrees(self.turned):+.0f})", (230, 215, 120)))
            if self.test is not None:
                t = self.test
                left_s = (STILL_S - (time.monotonic() - t["t0"])) if t["kind"] == "still" else None
                where = (f", waypoint {t['gi'] + 1}/{len(t['goals'])}"
                         if t["kind"] == "goto" and len(t["goals"]) > 1 else "")
                if t["kind"] == "localize":
                    waiting = sorted(self._unmapped_seen())
                    where = (f", turned {abs(math.degrees(self.turned)):.0f}/360 deg, {len(self.est.tag_map.ids)} tags "
                             f"green" + (f", waiting on {waiting}" if waiting else ""))
                    if t.get("waiting_on"):
                        where += f"; holding still until {t['waiting_on']} turn green"
                out.append((f"TEST {t['label']}: {t['phase']}{where}" + (f", {left_s:.0f} s left" if left_s else ""),
                            (0, 220, 255)))
            elif self.result:
                out.append((self.result, (255, 255, 255)))
                out += [(line, (120, 230, 120)) for line in self.result_lines]
            return out

    def view(self):
        """For the map: {"path": planned [(x, y)], "trail": painted [(x, y)], "goal": (x, y) or None}."""
        with self.lock:
            t = self.test
            if t is not None and t["kind"] in ("goto", "mason"):
                goal = t["goals"][t["gi"]][:2]
                return {"path": t["path"], "trail": list(t["trail"]), "goal": goal,
                        "odom": list(t.get("odom", []))}
            if self.preview is not None:
                if self._pending is None or time.monotonic() - self._pending[1] > CONFIRM_S:
                    self.preview, self._pending = None, None   # not confirmed in time
                else:
                    return {"path": self.preview, "trail": [], "goal": None, "odom": []}
            if self.route is not None:
                return {"path": self.route[0], "trail": self.route[1], "goal": None,
                        "odom": self.route[2] if len(self.route) > 2 else []}
            return None

    # Internals (lock held)

    def _pose(self):
        """Pose now: the last localization update, moved on by the odometry since then."""
        if self._anchor is None or self.io is None:
            p = self.est.get_pose()
            return (p["x"], p["y"], p["theta"])
        (x, y, th), (d0, h0) = self._anchor
        d1, h1 = self.odometry()
        if h1[0] != h0[0]:   # heading source changed (gyro came or went): no turn from it
            dth = 0.0
        else:
            dth = wrap_angle(h1[1] - h0[1])
        dd = d1 - d0
        mid = th + dth / 2
        return (x + dd * math.cos(mid), y + dd * math.sin(mid), th + dth)

    def _mark(self):
        self.origin = self._pose()
        self._last_th = self.origin[2]
        self.turned = 0.0

    def _relative(self, pose):
        """(forward, left, heading change) of pose in the origin's frame."""
        ox, oy, oth = self.origin
        dx, dy = pose[0] - ox, pose[1] - oy
        c, s = math.cos(oth), math.sin(oth)
        return c * dx + s * dy, -s * dx + c * dy, wrap_angle(pose[2] - oth)

    def _start_goto(self, can_drive):
        if not can_drive:
            return "driving is off: restart with --drive"
        if self.origin is None:
            return "mark an origin first"
        return self._start_route("go to origin", [tuple(self.origin)], path=None)

    def _start_path(self, name, can_drive):
        """Drive through the waypoints in robot/<name>.csv (x, y in m: x forward, y left of where
        the robot is now, like Mason's mission.py). Paint is on from the second waypoint on."""
        if not can_drive:
            return "driving is off: restart with --drive"
        path_file = Path(__file__).resolve().parents[1] / f"{name}.csv"
        try:
            with path_file.open() as f:
                pts = [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]
        except (OSError, KeyError, ValueError) as e:
            return f"can't read {path_file.name}: {e}"
        if len(pts) < 2:
            return f"{path_file.name} needs at least 2 waypoints"
        self._mark()                      # the path is laid out from here
        nozzle_path = self._fit_path(pts, self.origin)
        from robot.debug.paint_route import plan
        half = (self.track_width or self.est.track_width) / 2
        p = plan(nozzle_path, self.origin, nozzle=self._nozzle(), half_track=half, clearance=WHEEL_CLEAR)
        label = "paint arrow" if name == "waypoints" else f"path {name}"
        status = self._start_route(label, p["goals"], path=nozzle_path, paint=p["paint"])
        self.test["target"] = p["length"]
        if p["conflicts"]:
            status += f". WARNING: no order found that keeps the wheels off the paint ({p['conflicts']} moves touch it)"
        else:
            status += f": {sum(p['paint'])} lines, ordered so the wheels never cross paint ({p['length']:.1f} m of driving)"
        self.status = status
        return status

    def _preview_path(self, name):
        """The path an arrow action would drive, laid out from the current pose."""
        if name == "mason":
            from robot.debug.mason_drive import load_waypoints
            from robot.subsystems.drivetrain.drivetrain import Drivetrain
            pts = load_waypoints("waypoints")
            k = self.io.wheel_radius / Drivetrain.WHEEL_RADIUS if self.io is not None else 1.0
        else:
            from robot.debug.mason_drive import load_waypoints
            return self._fit_path(load_waypoints(name[5:]), self._pose())
        ox, oy, oth = self._pose()
        c, s = math.cos(oth), math.sin(oth)
        return [(ox + k * (c * px - s * py), oy + k * (s * px + c * py)) for px, py in pts]

    def _start_localize(self, can_drive):
        if not can_drive:
            return "driving is off: restart with --drive"
        self._mark()   # turned counts from here
        self.est.request_unfreeze()   # map again: tags may have moved since the last localize
        now = time.monotonic()
        self.test = dict(kind="localize", label="localize", t0=now, phase="dwell", dwell_start=now,
                         dwell_until=now + LOCALIZE_DWELL_S, cap_from=now, step_from=0.0,
                         settle_t=None, samples=[], target=0.0, sign=1, start_ids=set(self.est.tag_map.ids),
                         dwells=[], refines=0, refine_log=[])
        self.result = None
        self.status = "running: localize (turning in 25 deg steps, holding still between them)"
        return self.status

    def _yellow_in_view(self, now):
        """Unmapped tags detected in the last half second (from the detections recorded at this stop)."""
        cap = self.est.capture or []
        return sorted({d.tag_id for d in cap[-60:] if now - d.t < 0.5 and d.tag_id not in self.est.tag_map})

    def _unmapped_seen(self):
        """Tags seen but not on the map yet (yellow)."""
        return set(getattr(self.est.tag_map, "_sightings", {})) - set(self.est.tag_map.ids)

    def _localize_step(self, now):
        t = self.test
        if t["phase"] == "apply":   # wait until the main loop has put the refined map in
            self.command = (0.0, 0.0)
            if t["refined"].get("applied") or now - t["apply_t"] > 5.0:
                self._continue_after_refine(now, t["refined"])
            return
        if t["phase"] == "refine":   # solving in a background thread; the robot holds still
            self.command = (0.0, 0.0)
            job = t["job"]
            if job.is_alive():
                return
            self._after_refine(now, t.get("refined"))
            return
        if t["phase"] == "dwell":
            self.command = (0.0, 0.0)
            if now >= t["cap_from"] and self.est.capture is None and not t.get("captured"):
                self.est.capture = []   # record every detection while the robot is still
            if now < t["dwell_until"]:
                return
            # A yellow tag in view: stay still until it turns green (like stopping by hand),
            # but not forever (a tag whose sightings disagree never qualifies).
            yellow = self._yellow_in_view(now)
            if yellow and now - t["dwell_start"] < LOCALIZE_WAIT_S:
                t["waiting_on"] = yellow
                return
            t.pop("waiting_on", None)
            self._end_dwell(t)
            laps = abs(self.turned) / (2 * math.pi)
            waiting = self._unmapped_seen()
            lap_done = abs(self.turned) >= t["lap_end"] if t.get("extra_lap") else laps >= 1.0
            if (lap_done and not waiting) or laps >= LOCALIZE_MAX_LAPS:
                self._start_refine(t)
                return
            t["phase"], t["step_from"] = "turn", self.turned
            t.pop("best", None)
        else:
            done = abs(self.turned - t["step_from"])
            if done >= LOCALIZE_STEP - abs(self._speed[1]) * self.lead["spin"]:
                t["phase"], t["dwell_until"] = "dwell", now + LOCALIZE_DWELL_S + PAUSE_S
                t["dwell_start"] = now
                t["cap_from"], t["captured"] = now + PAUSE_S, False   # record once it has settled
                self.command = (0.0, 0.0)
                return
            if self._stalled(t, now, done / 10):
                return
            self.command = (0.0, SPIN_MIN_RATE)   # left (counterclockwise), slowest

    def _end_dwell(self, t):
        """Store this stop for map refinement: median corners per camera and tag, odometry, pose."""
        dets, self.est.capture = self.est.capture or [], None
        t["captured"] = True
        groups = {}
        for d in dets:
            groups.setdefault((d.camera_id, d.tag_id), []).append(d.corners)
        obs = {k: np.median(np.array(v), axis=0) for k, v in groups.items() if len(v) >= 3}
        p = self.est.get_pose()
        left, right = self.io.get_encoder_positions() if self.io is not None else (0.0, 0.0)
        yaw = getattr(self.io, "yaw", None)
        gt = getattr(self.io, "last_gyro_t", None)
        fresh = yaw is not None and gt is not None and time.monotonic() - gt < GYRO_FRESH_S
        t["dwells"].append({"pose": (p["x"], p["y"], p["theta"]), "obs": obs, "yaw": yaw if fresh else None,
                            "enc": (left, right)})

    def _start_refine(self, t):
        """Solve the map and all dwell poses together (robot/estimation/map_refine.py), in a thread."""
        from robot.estimation.map_refine import refine
        dwells = t["dwells"]
        tw = self.track_width or self.est.track_width
        use_gyro = all(d["yaw"] is not None for d in dwells)
        for d in dwells:   # odometry in one consistent source for every dwell
            l, r = d["enc"]
            d["heading"] = d["yaw"] if use_gyro else (r - l) / tw
            d["dist"] = (l + r) / 2
        if not use_gyro:   # encoder heading starts at 0: put it in the map frame like the gyro's offset
            off = dwells[0]["pose"][2] - dwells[0]["heading"] if dwells else 0.0
            for d in dwells:
                d["heading"] += off
        tm = self.est.tag_map
        snapshot = _MapSnapshot(dict(tm.tags), tm.tag_size)
        cams = self.est.calib_cameras   # mount corrections are solved relative to the calibrated mounts

        def job():
            try:
                t["refined"] = refine([dict(d) for d in dwells], cams, snapshot)
            except Exception as e:   # report, don't crash the io thread
                t["refined"] = {"error": repr(e)}
        t["job"] = threading.Thread(target=job, daemon=True)
        t["job"].start()
        t["phase"] = "refine"

    def _after_refine(self, now, res):
        t = self.test
        t["refines"] += 1
        if not res or "error" in res:
            t["refine_log"].append("map check failed: " + (res["error"] if res else "too few stops with tags"))
            self._settle(now)
            return
        self.est.request_refined(res)
        moved = sorted(((m, tid) for tid, m in res["moved"].items() if tid not in res["bad"]), reverse=True)
        big = [f"{tid} by {m * 100:.0f} cm" for m, tid in moved if m >= 0.03][:4]
        line = (f"map check: {len(res['tags']) - len(res['bad'])} tags agree to {res['rms_px']:.1f} px"
                + (f"; corrected tag {', '.join(big)}" if big else "; no tag needed moving")
                + (f"; dropped tag {res['bad']} (don't fit: moved or duplicate?)" if res["bad"] else ""))
        mounts = res.get("mounts") or {}
        if res.get("mounts_rejected"):
            line += "; cameras look further off than localize will fix (" + ", ".join(
                f"{cid} {math.hypot(m[0], m[1]) * 100:.1f} cm {math.degrees(m[2]):+.1f} deg" for cid, m in sorted(res['mounts_rejected'].items()))
            line += "): rerun calibrate_mounts"
        if any(abs(m[0]) > 0.003 or abs(m[1]) > 0.003 or abs(m[2]) > math.radians(0.15) for m in mounts.values()):
            line += "; camera mounts adjusted " + ", ".join(
                f"{cid} x{m[0] * 1000:+.0f} y{m[1] * 1000:+.0f} mm yaw{math.degrees(m[2]):+.2f} deg" for cid, m in sorted(mounts.items()))
        t["refine_log"].append(line)
        t["phase"], t["apply_t"] = "apply", now
        self.command = (0.0, 0.0)

    def _continue_after_refine(self, now, res):
        t = self.test
        if res["bad"] and t["refines"] < 2 and abs(self.turned) / (2 * math.pi) < LOCALIZE_MAX_LAPS:
            for d in t["dwells"]:   # forget the bad tags' old sightings; map them again on another lap
                d["obs"] = {k: v for k, v in d["obs"].items() if k[1] not in res["bad"]}
            t["lap_end"] = abs(self.turned) + 2 * math.pi
            t["phase"], t["dwell_until"], t["cap_from"], t["captured"] = "dwell", now, now, True
            t["extra_lap"] = True
            return
        self.est.request_freeze()   # the map is checked: lock it for the runs that follow
        t["refine_log"].append("map locked: tags stay put until reset map or the next localize")
        self._settle(now)

    @staticmethod
    def _nozzle():
        """Spray nozzle (x forward, y left) in the chassis frame, from config/robot.yaml."""
        import yaml
        try:
            cfg = yaml.safe_load((Path(__file__).resolve().parents[2] / "config" / "robot.yaml").read_text())
            n = cfg.get("nozzle_offset") or {}
            return float(n.get("x") or 0.0), float(n.get("y") or 0.0)
        except (OSError, ValueError, AttributeError):
            return 0.0, 0.0

    def nozzle_at(self, pose):
        """World position of the nozzle for a robot pose (x, y, heading)."""
        a, b = self._nozzle()
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return (pose[0] + a * c - b * s, pose[1] + a * s + b * c)

    def _fit_path(self, pts, pose):
        """World points for a CSV path: centred on pose (x along its heading), scaled to fit
        inside the mapped tags with TAG_CLEARANCE to spare."""
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        reach = max(math.hypot(px - cx, py - cy) for px, py in pts) or 1.0   # farthest point at scale 1
        ox, oy, oth = pose
        tags = self.est.tag_map.tags.values()
        nearest = min((math.hypot(t.x - ox, t.y - oy) for t in tags), default=None)
        a, b = self._nozzle()   # the robot centre runs up to this far outside the painted lines
        k = PATH_SCALE_MAX if nearest is None else (nearest - TAG_CLEARANCE - math.hypot(a, b)) / reach
        k = max(PATH_SCALE_MIN, min(PATH_SCALE_MAX, k)) * PAINT_SCALE
        self.path_scale = k
        c, s = math.cos(oth), math.sin(oth)
        return [(ox + k * (c * (px - cx) - s * (py - cy)), oy + k * (s * (px - cx) + c * (py - cy)))
                for px, py in pts]

    def _start_mason(self, can_drive):
        """Mason's arrow with his own code (robot/debug/mason_drive.py); the localization only watches."""
        if not can_drive:
            return "driving is off: restart with --drive"
        if self.io is None:
            return "needs the Arduino"
        from robot.debug.mason_drive import MasonRun, load_waypoints
        try:
            wps = load_waypoints("waypoints")
            run = MasonRun(self.io, wps)
        except Exception as e:   # his module missing a package (simple_pid), a bad CSV, ...
            return f"can't start Mason's drive: {e!r}"
        self._mark()
        ox, oy, oth = self.origin
        c, s = math.cos(oth), math.sin(oth)
        k = 1.0 / run.mio.scale    # his metres -> real metres: his wheel radius differs from ours
        to_world = lambda px, py: (ox + k * (c * px - s * py), oy + k * (s * px + c * py))
        path = [to_world(px, py) for px, py in wps]
        self.test = dict(kind="mason", label="Mason's arrow", run=run, to_world=to_world, path=path,
                         trail=[], odom=[], misses=[], t0=time.monotonic(), phase="run", settle_t=None,
                         samples=[], target=0.0, sign=1, goals=path, gi=0)
        self.route = None
        self.result = None
        self.status = (f"running: Mason's arrow, his code (his wheel radius {run.mio._his_radius} m: "
                       f"drawn x{k:.2f} the size in waypoints.csv)")
        return self.status

    def _mason_step(self, now, pose):
        t, run = self.test, self.test["run"]
        before = run.index
        run.step()
        if run.index != before and before < len(t["path"]):   # he finished a waypoint
            t["misses"].append(math.dist(pose[:2], t["path"][before]))
        t["gi"] = min(run.index, len(t["path"]) - 1)
        p = self.est.get_pose()   # what the localization itself says (not the odometry between updates)
        here = (p["x"], p["y"])
        if run.index >= 1 and (not t["trail"] or math.dist(t["trail"][-1], here) > 0.005):
            t["trail"].append(here)
        hx, hy, _ = run.pose()
        his = t["to_world"](hx, hy)
        if not t["odom"] or math.dist(t["odom"][-1], his) > 0.005:
            t["odom"].append(his)
        if run.done:
            self.command = (0.0, 0.0)
            self._settle(now)
            return
        left, right = run.mio.wheel_speeds()
        self.command = ((left + right) / 2, (right - left) / self.track_width)

    def _start_route(self, label, goals, path, paint=None):
        x, y, _ = self._pose()
        length = sum(math.dist(a[:2], b[:2]) for a, b in zip([(x, y)] + goals[:-1], goals))
        self.test = dict(kind="goto", label=label, goals=goals, gi=0, target=length, sign=1,
                         t0=time.monotonic(), phase="face", settle_t=None, samples=[], tries=0,
                         path=path, trail=[], misses=[], paint=paint)
        self.route = None
        self.result = None
        self.status = f"running: {label} ({length * 100:.0f} cm to drive)"
        return self.status

    def _turn_to(self, heading, pose):
        """Command a turn in place toward heading; True once within STOP_AT_TURN."""
        err = wrap_angle(heading - pose[2])
        if abs(err) <= STOP_AT_TURN + abs(self._speed[1]) * self.lead["spin"]:
            self.command = (0.0, 0.0)
            return True
        self.command = (0.0, math.copysign(min(SPIN_RATE, max(SPIN_MIN_RATE, SPIN_SLOW_GAIN * abs(err))), err))
        return False

    def _goto_step(self, now, pose):
        """Go to the current goal: face it, drive (or back up) to it, nudge with timed pulses,
        back off and come in again if it ends up beside it, then the final heading if the goal
        has one. A short pause after every stop lets the robot settle before it is measured."""
        t = self.test
        gx, gy, gth = t["goals"][t["gi"]]
        dx, dy = gx - pose[0], gy - pose[1]
        dist = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx)
        err = wrap_angle(bearing - pose[2])
        along = dist * math.cos(err)      # distance to go along the way the robot faces (< 0: behind)
        aside = dist * math.sin(err)      # sideways offset a straight move can't fix
        on = t["paint"][t["gi"]] if t.get("paint") else t["gi"] >= 1
        painting = t["path"] is not None and on and t["phase"] in ("drive", "pulse")
        t["painting"] = painting      # the spray would be on (driving along a segment)
        if painting:                  # record where the paint actually went (the nozzle)
            tr = t["trail"]
            here = self.nozzle_at(pose)
            if not tr or math.dist(tr[-1], here) > 0.005:
                tr.append(here)
        ph = t["phase"]
        if ph == "pause":
            self.command = (0.0, 0.0)
            if now >= t["pause_until"]:
                t["phase"] = t.pop("then")
                self._goto_plan(t, now, dist, aside, pose)
        elif ph == "face":
            if dist <= GOTO_CLOSE:
                self._goto_pause(t, now, "check")
            elif self._turn_to(bearing, pose):
                self._goto_pause(t, now, "drive")
        elif ph == "drive":
            d = 1 if along >= 0 else -1   # back up if it went past
            aim = err if d > 0 else wrap_angle(err - math.pi)   # point the back at it when reversing
            if abs(along) < PULSE_BELOW:
                # Too close to stop by watching the position: a timed pulse at the slowest speed.
                t["phase"], t["pdir"] = "pulse", d
                t["pulse_end"] = now + abs(along) / DRIVE_MIN_SPEED
            elif abs(along) <= STOP_AT + self._speed[0] * self.lead["drive"]:
                t["tries"] += 1
                self._goto_pause(t, now, "check")
            elif abs(aim) > math.radians(30):
                self._goto_pause(t, now, "face")   # knocked off course: line up again
            else:
                v = d * min(DRIVE_SPEED, max(DRIVE_MIN_SPEED, DRIVE_SLOW_GAIN * abs(along)))
                self.command = (v, max(-0.3, min(0.3, 1.5 * aim)))
        elif ph in ("pulse", "back off"):
            if now >= t["pulse_end"]:
                t["tries"] += 1
                self._goto_pause(t, now, "check" if ph == "pulse" else "face")
            else:
                self.command = (t["pdir"] * DRIVE_MIN_SPEED, 0.0)
        elif ph == "final turn":
            if self._turn_to(gth, pose):
                self._goto_pause(t, now, "final check")

    def _goto_pause(self, t, now, then):
        if t["phase"] in ("drive", "pulse") and "stop_speed" not in t:
            t["stop_speed"] = self._speed
        t["phase"], t["then"], t["pause_until"] = "pause", then, now + PAUSE_S
        self.command = (0.0, 0.0)

    def _goto_plan(self, t, now, dist, aside, pose):
        """After a pause: decide the next move."""
        gth = t["goals"][t["gi"]][2]
        if t["phase"] == "check":
            if dist <= GOTO_CLOSE or t["tries"] >= GOTO_TRIES:
                if gth is None:
                    self._goal_reached(t, now, dist)
                else:
                    t["phase"] = "final turn"
            elif abs(aside) > GOTO_CLOSE and dist < BACK_OFF_BELOW:
                # Close but beside it: turning to face it barely helps, so back away and come again.
                t["phase"], t["pdir"] = "back off", -1
                t["pulse_end"] = now + BACK_OFF / DRIVE_MIN_SPEED
            elif abs(aside) > GOTO_CLOSE:
                t["phase"] = "face"
            else:
                t["phase"] = "drive"   # straight ahead or behind: drive (or back up) again
        elif t["phase"] == "final check":
            heading_err = abs(wrap_angle(gth - pose[2]))
            if dist > 2 * GOTO_CLOSE and t["tries"] < GOTO_TRIES:
                t["tries"] += 1       # a tag fix moved the estimate while turning: go again
                t["phase"] = "face"
            elif heading_err > GOTO_TURN_TOL and t.get("turn_tries", 0) < GOTO_TRIES:
                t["turn_tries"] = t.get("turn_tries", 0) + 1
                t["phase"] = "final turn"
            else:
                self._goal_reached(t, now, dist)

    def _goal_reached(self, t, now, dist):
        t["misses"].append(dist)
        if t["gi"] + 1 < len(t["goals"]):
            t["gi"] += 1
            t["tries"], t["turn_tries"] = 0, 0
            t["phase"] = "face"
        else:
            self._settle(now)

    @staticmethod
    def _time_limit(t):
        """Twice the time the move should take at cruising speed, plus slack for starting and settling."""
        if t["kind"] == "still":
            return STILL_S + 5
        if t["kind"] == "mason":   # his robot crawls (0.05 m/s commands) and settles at every corner
            return 300.0
        if t["kind"] == "localize":   # up to 3 laps of 15 steps, each a turn and a dwell
            return LOCALIZE_MAX_LAPS * (2 * math.pi / LOCALIZE_STEP + 1) * (LOCALIZE_DWELL_S + PAUSE_S + 2.0) + 130
        if t["kind"] == "goto":   # per goal: turns, corrections and pauses; plus the driving
            return 2 * t["target"] / DRIVE_SPEED + 25 * len(t["goals"]) + 10
        rate = DRIVE_SPEED if t["kind"] == "drive" else SPIN_RATE
        return 2 * t["target"] / rate + 5

    def _stalled(self, t, now, progress):
        """True (and stops the test there) if progress hasn't grown 5 mm in STALL_S: the slowest
        command may be too little power to move the robot."""
        best = t.get("best")
        if best is None or progress > best[0] + 0.005:
            t["best"] = (progress, now)
            return False
        if now - best[1] < STALL_S:
            return False
        t["stalled"] = True
        self._settle(now)
        return True

    def _settle(self, now):
        if self.test is not None and "stop_speed" not in self.test:
            self.test["stop_speed"] = self._speed
        self.test["phase"], self.test["settle_t"] = "settle", now
        self.command = (0.0, 0.0)

    def _abort(self, reason):
        if self.test is None:
            self.command = None
            return "no test running"
        label = self.test["label"]
        self.est.capture = None   # stop recording detections (localize)
        if self.test.get("run") is not None:
            self.test["run"].stop()
        self.test, self.command = None, None
        if reason:
            self.result = f"{label}: {reason}"
            self.status = self.result
        return self.status

    def _finish(self, now):
        t = self.test
        fwd, left, dth = self._relative(self._pose())
        row = dict(test=t["label"], fwd_cm=fwd * 100, left_cm=left * 100, turn_deg=math.degrees(dth),
                   total_turn_deg=math.degrees(self.turned))
        if t["kind"] == "still":
            a = np.array(t["samples"])
            a[:, 2] = np.unwrap(a[:, 2])
            std = a.std(axis=0)
            dev = np.hypot(a[:, 0] - a[:, 0].mean(), a[:, 1] - a[:, 1].mean()).max()
            row.update(std_x_cm=std[0] * 100, std_y_cm=std[1] * 100, std_heading_deg=math.degrees(std[2]),
                       max_dev_cm=dev * 100)
            self.result = (f"still: wobble x {std[0] * 100:.2f} y {std[1] * 100:.2f} cm, heading "
                           f"{math.degrees(std[2]):.2f} deg (std); worst {dev * 100:.2f} cm")
        elif t["kind"] == "localize":
            new = sorted(set(self.est.tag_map.ids) - t["start_ids"])
            waiting = sorted(self._unmapped_seen())
            self.result = (f"localize done after {abs(math.degrees(self.turned)):.0f} deg: "
                           f"{len(self.est.tag_map.ids)} tags on the map" + (f" ({len(new)} new)" if new else "")
                           + (f"; still yellow: {waiting}" if waiting else ", all seen tags green"))
            self.result_lines = list(t.get("refine_log", []))
        elif t["kind"] == "mason":
            m = t["misses"] or [0.0]
            self.route = (t["path"], list(t["trail"]), list(t["odom"]))
            self.result = (f"Mason's arrow done. Localization says his corner stops were off by avg "
                           f"{sum(m) / len(m) * 100:.1f} max {max(m) * 100:.1f} cm")
        elif t["kind"] == "goto" and t["path"] is not None:
            m = t["misses"]
            self.route = (t["path"], list(t["trail"]))   # stays on the map after the run
            self.result = (f"{t['label']} done: {len(m)} waypoints, off by avg {sum(m) / len(m) * 100:.1f} "
                           f"max {max(m) * 100:.1f} cm (estimate)")
        elif t["kind"] == "goto":
            self.result = (f"go to origin done. Estimate: fwd {fwd * 100:+.1f} left {left * 100:+.1f} cm, "
                           f"turn {math.degrees(dth):+.1f} deg from origin. Now tape-measure vs the origin marks")
        elif t["kind"] == "drive":
            self._learn("drive", t.get("first_over", 0.0), t.get("stop_speed", (0, 0))[0])
            self.result = (f"{t['label']}: robot thinks it went fwd {fwd * 100:+.1f} left {left * 100:+.1f} cm, "
                           f"turn {math.degrees(dth):+.1f} deg. Compare THIS with the tape, not {t['target']:.0f} m")
        else:
            self._learn("spin", t.get("first_over", 0.0), abs(t.get("stop_speed", (0, 0))[1]))
            self.result = (f"{t['label']}: robot thinks it turned {math.degrees(self.turned):+.1f} deg and moved "
                           f"{math.hypot(fwd, left) * 100:.1f} cm. Compare THIS with the tape, not 360")
        n = t.get("corrections", 0) + t.get("tries", 0) + t.get("turn_tries", 0)
        if n:
            self.result += f" ({n} correction move{'s' if n > 1 else ''})"
        if t.get("no_gyro"):
            self.result += " (WARNING: no gyro during the test, heading from encoders only)"
        if t.get("stalled"):
            self.result += " (stopped early: too little power to keep moving)"
        self.test, self.command = None, None
        self.status = self.result
        self._write(row)

    def _learn(self, kind, overshoot, speed):
        """Correct the stop lead from this test's overshoot (m or rad) at its stopping speed."""
        if speed > 0.03:
            self.lead[kind] = min(0.8, max(0.0, self.lead[kind] + 0.7 * overshoot / speed))

    def _write(self, row):
        cols = ["time", "test", "fwd_cm", "left_cm", "turn_deg", "total_turn_deg", "std_x_cm", "std_y_cm",
                "std_heading_deg", "max_dev_cm", "measured (fill in)"]
        new = not self.log_path.exists()
        with self.log_path.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(cols)
            w.writerow([time.strftime("%H:%M:%S")] + [
                (f"{row[c]:.2f}" if isinstance(row.get(c), float) else row.get(c, "")) for c in cols[1:]])

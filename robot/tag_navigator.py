"""Connects the Arduino and the AprilTag localization to the Drivetrain in main.py.

TagNavigator is a DrivetrainIO, so Drivetrain drives through it as before. Behind it:
    - an io thread (50 Hz) talks to the Arduino and feeds the encoders and gyro to the localization
    - the localization reads the cameras in its own thread and corrects the pose with the tags
    - main.py's loop runs the mission
Creating it measures the tags in view (robot standing still). map_surroundings() then spins once to
map the rest. pose() is the tag-corrected pose.
"""

import math
import threading
import time

import numpy as np

from localization import Localization
from localization.camera import ROOT, load_config
from localization.tags import wrap_angle
from subsystems.drivetrain.drivetrain_io import DrivetrainIO

LOOP_S = 0.02
RESTART_AFTER_S = 5.0      # restart the Arduino if the encoders or IMU don't recover in this long. Longer than its
                           # own watchdog needs (2.8 s + startup), or this would interrupt that
GIVE_UP_S = 30.0           # ... and give up after this long. Restarting takes up to about 15 s
MAX_RESTARTS = 10          # per run
GYRO_FRESH_S = 0.3         # gyro reading older than this: use the encoders' heading

# Mapping spin: turn in steps and hold still between them, because tags aren't mapped while turning
SPIN_RATE = math.radians(26)    # the slowest turn the motor drivers do reliably (wheels at 0.14 m/s)
SPIN_STEP = math.radians(15)    # about a fifth of a camera's view
SPIN_LEAD_S = 0.15         # the robot keeps turning about this long after the stop command
SIGHTINGS = 8              # hold still until each camera has seen each tag in view this often. refine_map() needs 5
MIN_STILL_S = 1.0          # ... but at least this long: settle (0.65 s), and let new tags come into view
MAX_STILL_S = 3.0          # ... and at most this long
STALL_S = 2.0              # turned less than 1 degree in this long: the robot is stuck


class TagNavigator(DrivetrainIO):
    def __init__(self, port=None, sim=False, spray_enabled=True):
        """port: the Arduino's serial port (real robot). sim=True needs no hardware, and has no tags:
        the pose is the simulated odometry."""
        cfg = load_config("robot")
        radius, self._track, self._body = float(cfg["wheel_radius"]), float(cfg["wheel_base"]), cfg["body"]
        if sim:
            from sim.sim_arduino import SimArduino
            self.arduino = SimArduino(radius, self._track)
        else:
            from estimation.arduino_io import ArduinoIO
            self.arduino = ArduinoIO.from_config(port, ROOT / "config" / "robot.yaml")
        self.spray_enabled = spray_enabled
        self.localization = None
        self._last = None        # (distance, heading source, heading) of the last reading
        self._odometry = {"x": 0.0, "y": 0.0, "theta": 0.0}   # theta isn't wrapped: it counts the turns
        self._error = None       # exception that stopped the io thread
        self.sensors = {}        # {"IMU": working?, "ENCODERS": working?}
        self._failed_t, self._resumed = None, 0.0   # since when one doesn't work, and when they last came back
        self._restarted, self._restarts, self._without_imu = False, 0, False
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not sim:
            try:
                self.localization = Localization(radius, preview=True)   # waits until a tag in view is measured
            except BaseException:   # no camera, or Ctrl+C
                self.close()
                raise

    # Background thread

    def _run(self):
        try:
            while self._running:
                start = time.monotonic()
                self.arduino.update()
                self._update_odometry()
                self._update_sensors()
                if self.localization is not None:
                    self.localization.get_position(self._odometry)
                time.sleep(max(0.0, LOOP_S - (time.monotonic() - start)))
        except Exception as e:   # reported by check(), so the robot doesn't drive on blind
            self._error = e
            self.arduino.set_wheel_speeds(0.0, 0.0)

    def _update_odometry(self):
        """Distance from the encoders, heading from the gyro if it is working, else the encoders."""
        left, right = self.arduino.get_encoder_positions()
        t = self.arduino.last_gyro_t
        if t is not None and time.monotonic() - t < GYRO_FRESH_S:
            now = ((left + right) / 2, "gyro", self.arduino.yaw)
        else:
            now = ((left + right) / 2, "encoders", (right - left) / self._track)
        last, self._last = self._last or now, now
        distance = now[0] - last[0]
        turn = wrap_angle(now[2] - last[2]) if now[1] == last[1] else 0.0   # the source changed: no turn from it
        o = self._odometry
        mid = o["theta"] + turn / 2
        self._odometry = {"x": o["x"] + distance * math.cos(mid), "y": o["y"] + distance * math.sin(mid),
                          "theta": o["theta"] + turn}

    def _update_sensors(self):
        now, a = time.monotonic(), self.arduino
        fresh = lambda t: t is not None and now - t < 1.0
        self.sensors = {"IMU": fresh(a.last_gyro_t), "ENCODERS": fresh(a.last_enc_t) and a.stuck is None}
        if self.localization is not None:
            self.localization.sensors = self.sensors   # for the preview

    def check(self):
        """Call every loop. True if it is safe to drive. While the encoders or the IMU don't work it returns False,
        and restarts the Arduino. Raises if the encoders don't come back, or something else is wrong."""
        if self._error is not None:
            raise RuntimeError(f"serial thread stopped: {self._error!r}")
        if self.arduino.alarm:
            raise RuntimeError(f"motor driver alarm: {self.arduino.alarm}")
        if self.arduino.last_enc_t is None:
            return True   # not started yet: the Arduino takes a few seconds to boot
        now, failed = time.monotonic(), [name for name, ok in self.sensors.items() if not ok]
        if not failed or (self._without_imu and failed == ["IMU"]):
            if self._failed_t is not None:
                print("Continuing")
                self._failed_t, self._resumed = None, now
            return True
        self.arduino.set_wheel_speeds(0.0, 0.0)
        if self._failed_t is None:
            self._failed_t, self._restarted = now, False
            print(f"{' and '.join(failed)} stopped working, pausing"
                  + (f": the {self.arduino.stuck} wheel isn't counting (blocked?)" if self.arduino.stuck else "")
                  + ("" if self.arduino.connected else ": the USB connection was lost"))
        if not self._restarted and now - self._failed_t > RESTART_AFTER_S:
            print("Restarting the Arduino")
            self.arduino.reset()
            self._restarted, self._restarts = True, self._restarts + 1
        if now - self._failed_t > GIVE_UP_S or self._restarts > MAX_RESTARTS:
            if "ENCODERS" in failed:
                raise RuntimeError("the encoders don't work, also after restarting the Arduino")
            print("The IMU doesn't come back: continuing with the heading from the wheels")
            self._without_imu = True
        return False

    # Startup

    def map_surroundings(self):
        """Generator: turns the robot once around, stopping to map the tags. Yields once per main loop."""
        if self.localization is None:
            return   # simulation: no tags
        next_report = time.monotonic() + 3.0
        while self.arduino.last_enc_t is None:
            if time.monotonic() >= next_report:
                print("Mapping: waiting for the encoders")
                next_report += 5.0
            yield
        print("Mapping: turning once around")
        start, start_heading = time.monotonic(), self._odometry["theta"]
        try:
            while True:
                yield from self.hold_still()
                turned = self._odometry["theta"] - start_heading
                print(f"Mapping: turned {math.degrees(turned):.0f} deg, {len(self.localization.tag_map)} tags mapped")
                if turned >= 2 * math.pi - SPIN_STEP / 2:
                    break
                yield from self._turn_step()
        finally:
            self.arduino.set_wheel_speeds(0.0, 0.0)
        print(f"Mapping: done in {time.monotonic() - start:.0f} s, tags {self.localization.tag_map.ids}")

    def hold_still(self):
        """Stop until the tags in view have been seen often enough."""
        self.arduino.set_wheel_speeds(0.0, 0.0)
        start = time.monotonic()
        while True:
            held = time.monotonic() - start
            if held >= MAX_STILL_S or (held >= MIN_STILL_S and self.localization.seen_enough(SIGHTINGS)):
                return
            yield

    def _turn_step(self):
        """Turn left by SPIN_STEP."""
        speed = SPIN_RATE * self._track / 2
        start = best = self._odometry["theta"]
        progress_t = time.monotonic()
        while self._odometry["theta"] - start < SPIN_STEP - SPIN_RATE * SPIN_LEAD_S:
            self.arduino.set_wheel_speeds(-speed, speed)
            yield
            if self._odometry["theta"] - best > math.radians(1):
                best, progress_t = self._odometry["theta"], time.monotonic()
            elif time.monotonic() - max(progress_t, self._resumed) > STALL_S:
                raise RuntimeError("mapping failed, not drawing: the robot isn't turning")

    def refine_map(self):
        """Generator: stands still while the tag positions are corrected and the missing tags added, then finds
        its position again."""
        if self.localization is None:
            return   # simulation: no tags
        self.arduino.set_wheel_speeds(0.0, 0.0)
        self.localization.refine_map()
        yield from self.hold_still()

    def missed_tags(self):
        """{tag id: rough (x, y)} of the tags seen but not localized: the mean of both cameras."""
        rough = self.localization.rough_tags() if self.localization else {}
        return {i: np.mean([p for (j, _), p in rough.items() if j == i], axis=0) for i, _ in rough}

    def tag_center(self):
        """Middle of the area the tags take up."""
        if self.localization is None:
            return 0.0, 0.0   # simulation: no tags
        points = np.array([(t.x, t.y) for t in self.localization.tag_map.tags.values()])
        return (points.min(axis=0) + points.max(axis=0)) / 2

    def obstacles(self):
        """{tag id: (x, y)} of every tag, also roughly of those not localized."""
        if self.localization is None:
            return {}   # simulation: no tags
        return {**self.missed_tags(), **{t.id: (t.x, t.y) for t in self.localization.tag_map.tags.values()}}

    def clearance(self, points, heading):
        """(m, tag id): the closest the robot's body comes to the middle of a tag, when it starts at heading and
        drives from point to point, turning in place at each."""
        tags = self.obstacles()
        if not tags:
            return math.inf, None
        ids, xy, body, closest = list(tags), np.array(list(tags.values())), self._body, (math.inf, None)
        for a, b in zip(points, points[1:]):
            turn = wrap_angle(math.atan2(b[1] - a[1], b[0] - a[0]) - heading)
            poses = [(*a, heading + f * turn) for f in np.linspace(0, 1, 20)]
            heading += turn
            poses += [(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), heading) for f in np.linspace(0, 1, 20)]
            for x, y, th in poses:
                dx, dy, c, s = xy[:, 0] - x, xy[:, 1] - y, math.cos(th), math.sin(th)
                forward, left = c * dx + s * dy, c * dy - s * dx
                gaps = np.hypot(np.maximum(np.maximum(forward - body["front"], body["back"] - forward), 0),
                                np.maximum(np.maximum(left - body["left"], body["right"] - left), 0))
                closest = min(closest, (float(gaps.min()), ids[gaps.argmin()]))
        return closest

    def pose(self):
        """(x, y, theta) in the frame the robot started in."""
        if self.localization is not None:
            return self.localization.position()
        o = self._odometry
        return o["x"], o["y"], wrap_angle(o["theta"])

    # DrivetrainIO, used by Drivetrain

    def set_velocity(self, left_vel, right_vel):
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
        self._thread.join(timeout=1)
        self.arduino.close()     # stops and brakes. The localization closes the cameras at exit

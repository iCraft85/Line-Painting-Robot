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

from localization import Localization
from localization.camera import ROOT, load_config
from localization.tags import wrap_angle
from subsystems.drivetrain.drivetrain_io import DrivetrainIO

LOOP_S = 0.02
GYRO_FRESH_S = 0.3         # gyro reading older than this: use the encoders' heading

# Mapping spin: turn in steps and hold still between them, because tags aren't mapped while turning
SPIN_RATE = math.radians(26)    # the slowest turn the motor drivers do reliably (wheels at 0.14 m/s)
SPIN_STEP = math.radians(25)    # about a third of a camera's view
SPIN_LEAD_S = 0.15         # the robot keeps turning about this long after the stop command
DWELL_S = 2.4              # hold still this long per step: settle, then enough sightings to map a tag
MAX_WAIT_S = 5.0           # ... and at most this long while an unmapped tag is in view
STALL_S = 2.0              # turned less than 1 degree in this long: the robot is stuck


class TagNavigator(DrivetrainIO):
    def __init__(self, port=None, sim=False, spray_enabled=True):
        """port: the Arduino's serial port (real robot). sim=True needs no hardware, and has no tags:
        the pose is the simulated odometry."""
        cfg = load_config("robot")
        radius, self._track = float(cfg["wheel_radius"]), float(cfg["wheel_base"])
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

    def check(self):
        """Raise if it is no longer safe to drive. Call every loop."""
        if self._error is not None:
            raise RuntimeError(f"serial thread stopped: {self._error!r}")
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
                yield from self._hold_still()
                turned = self._odometry["theta"] - start_heading
                print(f"Mapping: turned {math.degrees(turned):.0f} deg, {len(self.localization.tag_map)} tags mapped")
                if turned >= 2 * math.pi:
                    break
                yield from self._turn_step()
        finally:
            self.arduino.set_wheel_speeds(0.0, 0.0)
        print(f"Mapping: done in {time.monotonic() - start:.0f} s, tags {self.localization.tag_map.ids}")

    def _hold_still(self):
        """Stop for DWELL_S, and longer while an unmapped tag is in view."""
        self.arduino.set_wheel_speeds(0.0, 0.0)
        start = time.monotonic()
        while True:
            now = time.monotonic()
            if now - start >= (MAX_WAIT_S if self._unmapped_in_view(now) else DWELL_S):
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
            elif time.monotonic() - progress_t > STALL_S:
                raise RuntimeError("mapping failed, not drawing: the robot isn't turning")

    def _unmapped_in_view(self, now):
        return any(now - d.t < 0.5 and d.tag_id not in self.localization.tag_map
                   for d in list(self.localization.seen.values()))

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

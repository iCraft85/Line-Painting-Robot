"""Stand-in for ArduinoIO in simulation: moves a fake robot from the wheel commands."""

import math
import time

# What the firmware does with slow commands: below MIN_RUN it runs at MIN_RUN,
# below half of that the wheel gets no power.
MIN_RUN_RAD_S = 0.977


class SimArduino:
    def __init__(self, wheel_radius, track_width, start=(0.0, 0.0, 0.0)):
        self.wheel_radius, self.track_width = wheel_radius, track_width
        self.x, self.y, self.heading = start   # true pose, in the startup frame
        self.yaw, self.last_gyro_t = 0.0, None
        self.last_enc_t = None
        self.down_since = self.alarm = None
        self.sprays = []                       # true pose at each spray command
        self._cmd = (0.0, 0.0)
        self._positions = (0.0, 0.0)
        self._t = time.monotonic()

    def true_pose(self):
        return self.x, self.y, self.heading

    def set_wheel_speeds(self, left_mps, right_mps):
        self._cmd = (left_mps, right_mps)

    def _actual(self, v):
        slowest = MIN_RUN_RAD_S * self.wheel_radius
        if abs(v) < slowest / 2:
            return 0.0
        return math.copysign(max(abs(v), slowest), v)

    def update(self):
        now = time.monotonic()
        dt, self._t = min(now - self._t, 0.1), now
        left, right = (self._actual(v) * dt for v in self._cmd)
        d, turn = (left + right) / 2, (right - left) / self.track_width
        self.x += d * math.cos(self.heading + turn / 2)
        self.y += d * math.sin(self.heading + turn / 2)
        self.heading += turn
        self.yaw += turn
        self._positions = (self._positions[0] + left, self._positions[1] + right)
        self.last_gyro_t = self.last_enc_t = now

    def get_encoder_positions(self):
        return self._positions

    def spray(self, duration_s):
        self.sprays.append(self.true_pose())

    def close(self):
        self._cmd = (0.0, 0.0)

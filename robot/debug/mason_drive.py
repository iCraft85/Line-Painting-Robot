"""Run Mason's drive code (robot/subsystems/drivetrain/drivetrain.py, unchanged) on this robot,
next to the localization, so the map can show what the localization thinks his robot did.

His Drivetrain expects a DrivetrainIO (set_velocity, get_encoder_positions, update, yaw). MasonIO
provides that on top of ArduinoIO, which owns the serial port, in his units and his frame:
  - encoder distances use his wheel radius (Drivetrain.WHEEL_RADIUS), so his odometry is his own
  - velocity commands are converted back so the Arduino gets exactly the rad/s his code asks for
  - yaw starts at 0 when the run starts, like a fresh start of his main.py
  - his wheel speeds go to the Arduino unchanged, so they meet the same rule his sketch applies
    (both sketches use 5% minimum duty, 2800 rpm, 15:1): from half the minimum speed (~0.49 rad/s)
    up to the minimum (~0.98 rad/s) a wheel runs AT the minimum, below that it gets no power.
    His 0.05 m/s commands are 0.5 rad/s, so his robot crawls at the minimum and coasts into place.
  - a wheel he stops COASTS, as on his sketch (which only brakes on X). Our firmware brakes on
    V 0 0, so a stopped wheel is sent a tiny speed instead: below the minimum it gets no power and
    no brake. (Braking every time his speed fell under the minimum froze his turns.)
  - nudges: near the end of each turn his command drops into that no-power zone (under ~5.6 deg
    of error) before his "aligned" window (2.3 deg). On his robot it coasts the rest of the way;
    on carpet it stops dead and his code waits forever (reproduced in simulation). So if his
    command sits in the dead zone and the robot hasn't moved for NUDGE_AFTER_S, the wheels get a
    short pulse at the minimum speed in the direction he asks, standing in for the coast.
"""


import time

COAST_RAD_S = 1e-3      # "stopped" wheel speed sent for his zero: no power, and no brake
MIN_RUN_RAD_S = 0.977   # slowest wheel speed the firmware runs (5% duty)
DEAD_RAD_S = 0.489      # below this (half the minimum) the firmware gives the wheel no power
NUDGE_AFTER_S = 0.5     # robot stuck this long with his command in that dead zone: nudge
NUDGE_S = (0.12, 0.05)  # first nudge length: turning in place, driving straight
NUDGE_GROW_S = 0.05     # a nudge that didn't move the robot is this much longer next time
NUDGE_MAX_S = 0.4

import csv
from pathlib import Path


class MasonIO:
    def __init__(self, io, his_radius):
        self.io = io
        self.scale = his_radius / io.wheel_radius      # our metres -> his metres
        self._his_radius = his_radius
        self._l0, self._r0 = io.get_encoder_positions()
        self._yaw0 = io.yaw
        self.cmd = (0.0, 0.0)                         # his last set_velocity, m/s in his units
        self._sign = [1.0, 1.0]                       # direction each wheel last turned (coasting keeps it)
        self.nudges = 0
        self._moved_t = time.monotonic()              # last time either wheel moved 2 mm
        self._pos = io.get_encoder_positions()
        self._nudge_until = 0.0
        self._nudge_len = None
        self._nudge_from = None                       # encoder reading when the last nudge started

    # DrivetrainIO interface
    def set_velocity(self, left_vel, right_vel):
        self.cmd = (left_vel, right_vel)

    def get_encoder_positions(self):
        left, right = self.io.get_encoder_positions()
        return (left - self._l0) * self.scale, (right - self._r0) * self.scale

    def update(self):
        pass   # ArduinoIO is updated by the io thread

    @property
    def yaw(self):
        y = self.io.yaw
        if y is None or self._yaw0 is None:
            raise AttributeError("yaw")   # no gyro: his periodic() falls back to the encoders
        return y - self._yaw0

    def wheel_speeds(self, now=None):
        """His command as (left, right) m/s in our units: the same wheel rad/s his code sends his
        sketch. A zero becomes a tiny speed in the wheel's last direction, so it coasts; a command
        stuck in the no-power zone gets nudged (see the module notes)."""
        now = time.monotonic() if now is None else now
        pos = self.io.get_encoder_positions()
        if max(abs(pos[0] - self._pos[0]), abs(pos[1] - self._pos[1])) > 0.002:
            self._moved_t, self._pos = now, pos
        w = [v / self._his_radius for v in self.cmd]      # wheel rad/s he asks for
        for i in range(2):
            if w[i] != 0.0:
                self._sign[i] = 1.0 if w[i] > 0 else -1.0
        dead = any(w) and all(abs(x) < DEAD_RAD_S for x in w)
        if not dead:
            self._nudge_len, self._nudge_until = None, 0.0   # he is driving (or stopped): reset
        elif now >= self._nudge_until and now - max(self._moved_t, self._nudge_until) > NUDGE_AFTER_S:
            turning = w[0] * w[1] < 0
            if self._nudge_len is None:
                self._nudge_len = NUDGE_S[0] if turning else NUDGE_S[1]
            elif self._nudge_from is not None and max(abs(pos[0] - self._nudge_from[0]),
                                                      abs(pos[1] - self._nudge_from[1])) < 0.002:
                self._nudge_len = min(NUDGE_MAX_S, self._nudge_len + NUDGE_GROW_S)   # last one didn't move it
            self._nudge_until, self._nudge_from = now + self._nudge_len, pos
            self.nudges += 1
        nudging = dead and now < self._nudge_until
        out = []
        for i in range(2):
            x = w[i]
            if nudging and x != 0.0:
                x = MIN_RUN_RAD_S * (1.0 if x > 0 else -1.0)
            elif x == 0.0:
                x = COAST_RAD_S * self._sign[i]
            out.append(x * self.io.wheel_radius)          # back to m/s for ArduinoIO
        return tuple(out)


def load_waypoints(name="waypoints"):
    """(x, y) in his units from robot/<name>.csv, as his mission.py reads them."""
    path = Path(__file__).resolve().parents[1] / f"{name}.csv"
    with path.open() as f:
        return [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]


class MasonRun:
    """His mission: drive_to_point to each waypoint in turn (mission.get_csv_autonomous)."""

    def __init__(self, io, waypoints):
        from robot.subsystems.drivetrain.drivetrain import Drivetrain
        Drivetrain._instance = None   # his class is a singleton; start a fresh one for this run
        self.mio = MasonIO(io, Drivetrain.WHEEL_RADIUS)
        self.dt = Drivetrain(self.mio)
        self.waypoints = waypoints
        self.index = 0                # waypoint being driven to
        self.done = False
        self._gen = self._mission()

    def _mission(self):
        for k, (x, y) in enumerate(self.waypoints):
            self.index = k
            yield from self.dt.drive_to_point(x, y)
            self.index = k + 1

    def step(self):
        """One loop of his main.py: the mission, then drivetrain.periodic()."""
        if not self.done:
            try:
                next(self._gen)
            except StopIteration:
                self.done = True
                self.dt.arcade_drive(0.0, 0.0)
        self.dt.periodic()

    def stop(self):
        self.mio.set_velocity(0.0, 0.0)
        self._gen.close()   # lets his drive_to_point close its log file

    def pose(self):
        """His own odometry: (x, y, theta), his units, his start frame."""
        p = self.dt.get_pose()
        return p["x"], p["y"], p["theta"]

from .drivetrain_io import DrivetrainIO
from simple_pid import PID
import csv
import math
import os
import time


class Drivetrain:
    _instance = None
    AT_TARGET_TOL = 0.03       # meters: close enough to consider the target reached
    ENTER_DRIVE_TOL = 0.04      # rad (~2.3 deg): close enough to start driving forward
    EXIT_DRIVE_TOL = 0.10       # rad (~5.7 deg): safety net, re-turn if heading drifts this far
    ENTER_DRIVE_OMEGA = 0.03    # rad/s: max yaw rate allowed to start driving (tune from logs)
    SETTLE_TIME = 0.2           # s: angle and omega conditions must both hold this long
    OMEGA_FILTER_ALPHA = 0.3    # low-pass on yaw rate (0-1, lower = smoother)
    WHEEL_RADIUS = 0.1          # meters
    PATH_CORRECTION_GAIN = 1.0  # 1/s: how hard an offset point is pulled back to the path
    PATH_LOOKAHEAD = 0.20       # m: pure pursuit lookahead (center following only)
    PATH_SEARCH_WINDOW = 0.20   # m: how far ahead along the path progress can move per cycle
    PATH_END_GAIN = 1.0         # 1/s: slowdown near the end of the path
    PATH_MIN_SPEED = 0.10       # m/s: floor during the slowdown (slower and the drivers cut power)
    PATH_END_TOL = 0.005        # m: path is finished, or a trigger reached, within this
    LINE_SPEED = 0.17           # m/s: drive_line
    TURN_SPEED = 0.13           # m/s: wheel speed of turn_to. The motor drivers can't go below 0.122
    STOP_LEAD = 0.15            # s: the robot keeps moving about this long after a stop command
    TURN_TOL = 0.025            # rad (~1.4 deg): turn_to is close enough

    def __init__(self, io: DrivetrainIO):
        if Drivetrain._instance is not None:
            raise Exception("Drivetrain is a Singleton! Use Drivetrain.get_instance()")

        self.io = io

        # Robot geometry
        self.track_width = 0.610  # meters
        self.wheel_radius = type(self).WHEEL_RADIUS  # meters


        # Initialize PID controllers with clamped outputs
        self.forward_pid = PID(1.5, 0.0, 0.0, setpoint=0.0)
        self.forward_pid.output_limits = (0.0, 0.05)  # Clamp forward speed

        self.rotation_pid = PID(0.5, 0.0, 0.0, setpoint=0.0)  # Strong d because of motor accel limits
        self.rotation_pid.output_limits = (-0.05, 0.05)  # Clamp rotation speed

        # Odometry pose
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        # Keep track of previous encoder readings to calculate deltas
        self.last_left_pos, self.last_right_pos = self.io.get_encoder_positions()

        # Optional callable returning (x, y, theta), e.g. the AprilTag localization.
        # When set, it replaces wheel-only odometry in periodic().
        self.pose_source = None

        # Store the path of the most recent auto-drive log
        self.last_log_path = None

        Drivetrain._instance = self

    @classmethod
    def initialize(cls, io: DrivetrainIO):
        """Call this once at startup in your main file to inject the right IO layer."""
        if cls._instance is None:
            cls._instance = cls(io)
        return cls._instance

    @classmethod
    def get_instance(cls) -> "Drivetrain":
        if cls._instance is None:
            raise Exception("Drivetrain has not been initialized yet! Call Drivetrain.initialize(io) first.")
        return cls._instance

    def arcade_drive(self, forward: float, rotation: float):
        """Convert arcade-style joystick inputs to left and right wheel velocities."""
        max_velocity = 1.0
        left_speed = forward - rotation
        right_speed = forward + rotation

        self.io.set_velocity(left_speed * max_velocity, right_speed * max_velocity)

    def spray_dot(self, duration: float = 0.1):
        """Spray one dot lasting duration seconds."""
        self.io.spray_dot(duration)

    def _get_wheel_velocities(self):
        """Read measured left/right wheel velocities if exposed by DrivetrainIO."""
        if hasattr(self.io, "get_wheel_velocities"):
            return self.io.get_wheel_velocities()
        if hasattr(self.io, "left_vel") and hasattr(self.io, "right_vel"):
            return self.io.left_vel, self.io.right_vel
        return float("nan"), float("nan")

    def drive_to_point(self, x: float, y: float, log_dir: str = "logs"):
        """Generator method that turns in place to face (x, y), then drives straight to it."""
        self.forward_pid.reset()
        self.rotation_pid.reset()
        state = "TURN"

        # Angular velocity estimation / settle tracking
        omega = 0.0
        prev_theta = self.get_pose()["theta"]
        prev_t = time.monotonic()
        settle_start = None

        os.makedirs(log_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(log_dir, f"drive_log_{timestamp}.csv")
        self.last_log_path = log_path
        t_start = time.monotonic()

        log_file = open(log_path, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow([
            "t_sec",
            "state",
            "x",
            "y",
            "target_x",
            "target_y",
            "theta",
            "target_angle",
            "angle_error",
            "omega",
            "distance",
            "forward_cmd",
            "rotation_cmd",
            "left_cmd_rad_s",
            "right_cmd_rad_s",
            "left_meas_rad_s",
            "right_meas_rad_s",
        ])

        try:
            while True:
                t_mono = time.monotonic()
                t_now = t_mono - t_start
                pose = self.get_pose()
                dx = x - pose["x"]
                dy = y - pose["y"]
                distance = math.hypot(dx, dy)

                target_angle = math.atan2(dy, dx)
                angle_error = math.atan2(
                    math.sin(target_angle - pose["theta"]),
                    math.cos(target_angle - pose["theta"]),
                )

                # Angular velocity estimate (wrapped diff, low-pass filtered)
                dt = t_mono - prev_t
                if dt > 1e-3:
                    d_theta = math.atan2(
                        math.sin(pose["theta"] - prev_theta),
                        math.cos(pose["theta"] - prev_theta),
                    )
                    omega = (
                        self.OMEGA_FILTER_ALPHA * (d_theta / dt)
                        + (1.0 - self.OMEGA_FILTER_ALPHA) * omega
                    )
                    prev_theta = pose["theta"]
                    prev_t = t_mono

                # Check if we have reached the target point (within 3cm)
                if distance < self.AT_TARGET_TOL:
                    self.arcade_drive(0.0, 0.0)
                    left_meas, right_meas = self._get_wheel_velocities()
                    writer.writerow([
                        f"{t_now:.4f}", "DONE",
                        f"{pose['x']:.4f}", f"{pose['y']:.4f}", f"{x:.4f}", f"{y:.4f}",
                        f"{pose['theta']:.4f}", f"{target_angle:.4f}", f"{angle_error:.4f}",
                        f"{omega:.4f}",
                        f"{distance:.4f}", "0.0000", "0.0000", "0.0000", "0.0000",
                        f"{left_meas:.4f}", f"{right_meas:.4f}",
                    ])
                    print(f"Reached target point: ({x}, {y}) | Log saved to {log_path}")
                    break

                # State transitions
                if state == "TURN":
                    aligned = (
                        abs(angle_error) <= self.ENTER_DRIVE_TOL
                        # and abs(omega) <= self.ENTER_DRIVE_OMEGA
                    )
                    if aligned:
                        if settle_start is None:
                            settle_start = t_mono
                        elif t_mono - settle_start >= self.SETTLE_TIME:
                            state = "DRIVE"
                            settle_start = None
                            self.forward_pid.reset()
                    else:
                        settle_start = None
                elif state == "DRIVE":
                    if abs(angle_error) > self.EXIT_DRIVE_TOL and distance > 0.25:
                        state = "TURN"
                        self.rotation_pid.reset()
                        settle_start = None

                # Commands
                if state == "TURN":
                    forward = 0.0
                    self.rotation_pid.setpoint = 0.0
                    rotation = -self.rotation_pid(angle_error)
                else:
                    self.forward_pid.setpoint = 0.0
                    forward = self.forward_pid(-distance)
                    rotation = 0.0  # drive straight, no steering corrections

                self.arcade_drive(forward, rotation)

                # Compute commanded wheel velocities (matching arcade_drive scaling)
                max_velocity = 0.5
                left_cmd = (forward - rotation) * max_velocity
                right_cmd = (forward + rotation) * max_velocity
                left_meas, right_meas = self._get_wheel_velocities()

                writer.writerow([
                    f"{t_now:.4f}",
                    state,
                    f"{pose['x']:.4f}",
                    f"{pose['y']:.4f}",
                    f"{x:.4f}",
                    f"{y:.4f}",
                    f"{pose['theta']:.4f}",
                    f"{target_angle:.4f}",
                    f"{angle_error:.4f}",
                    f"{omega:.4f}",
                    f"{distance:.4f}",
                    f"{forward:.4f}",
                    f"{rotation:.4f}",
                    f"{left_cmd:.4f}",
                    f"{right_cmd:.4f}",
                    f"{left_meas:.4f}",
                    f"{right_meas:.4f}",
                ])
                yield
        finally:
            log_file.flush()
            log_file.close()

    def get_point_position(self, offset=None) -> tuple:
        """World position of a point fixed to the robot.

        offset is (forward, left) in meters from the axle midpoint, so a point to
        the right has a negative second value. None means the axle midpoint.
        """
        a, b = offset if offset is not None else (0.0, 0.0)
        c, s = math.cos(self.theta), math.sin(self.theta)
        return self.x + a * c - b * s, self.y + a * s + b * c

    def follow_path(self, waypoints, offset=None, speed=0.10, max_wheel_speed=0.20,
                    log_dir: str = "logs", on_trigger=None, trigger_spacing=None,
                    lead_in=False):
        """Generator that drives along a polyline of (x, y) waypoints in the odometry frame.

        offset=None      : the axle midpoint follows the path (pure pursuit).
        offset=(a, b)    : that point follows the path; a > 0 (ahead of the axle).

        speed is the speed of the followed point in m/s. Progress depends on where
        the point is, not on elapsed time. The path should start at or near
        get_point_position(offset).

        on_trigger      : called with no arguments at evenly spaced spots on each
                          segment, including the end of every segment.
        trigger_spacing : target distance in meters between those spots. It is
                          adjusted per segment so a whole number of steps fits.
        lead_in         : True if the first segment only drives to the start of
                          the shape, so it gets no triggers along it.
        """
        if offset is not None and offset[0] <= 0.0:
            raise ValueError("offset must be ahead of the axle (forward > 0)")

        points = [tuple(waypoints[0])]
        for p in waypoints[1:]:
            if math.dist(points[-1], p) > 1e-6:
                points.append(tuple(p))
        if len(points) < 2:
            raise ValueError("path needs at least two distinct waypoints")

        # Distance along the path at each waypoint
        dists = [0.0]
        for p, q in zip(points, points[1:]):
            dists.append(dists[-1] + math.dist(p, q))
        length = dists[-1]

        # Distances along the path at which to call on_trigger
        triggers = []
        if on_trigger is not None:
            if trigger_spacing is None or trigger_spacing <= 0.0:
                raise ValueError("trigger_spacing must be a positive distance")
            # A zero-length lead-in was already removed above, so don't skip a real segment
            first = 1 if lead_in and math.dist(waypoints[0], waypoints[1]) > 1e-6 else 0
            triggers.append(dists[first])  # start of the shape
            for start, end in zip(dists[first:], dists[first + 1:]):
                count = max(1, round((end - start) / trigger_spacing))
                step = (end - start) / count
                triggers += [start + k * step for k in range(1, count + 1)]
        next_trigger = 0

        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"path_log_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        self.last_log_path = log_path

        # The path it was asked to follow, for tools/plot_run.py. lead_in = 1 on the first point
        # when the first segment only drives to the start of the shape.
        with open(log_path[:-4] + "_waypoints.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x", "y", "lead_in"])
            for i, (px, py) in enumerate(points):
                w.writerow([f"{px:.4f}", f"{py:.4f}", int(lead_in and i == 0)])

        log_file = open(log_path, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow([
            "t_sec", "x", "y", "theta", "point_x", "point_y", "progress",
            "path_error", "v_cmd", "omega_cmd", "left_cmd", "right_cmd",
            "left_meas", "right_meas",
        ])

        progress = 0.0
        t_start = time.monotonic()
        try:
            while True:
                px, py = self.get_point_position(offset)
                progress = self._project_onto_path(points, dists, (px, py), progress)
                (near_x, near_y), (tx, ty) = self._path_at(points, dists, progress)
                error = math.hypot(near_x - px, near_y - py)

                # Must stay above the finishing check so the last point fires
                while (next_trigger < len(triggers)
                       and progress >= triggers[next_trigger] - self.PATH_END_TOL):
                    on_trigger()
                    next_trigger += 1

                if length - progress <= self.PATH_END_TOL:
                    print(f"Path complete, {error:.3f} m from path | Log saved to {log_path}")
                    break

                # Slow down near the end
                point_speed = min(speed, max(self.PATH_END_GAIN * (length - progress),
                                             self.PATH_MIN_SPEED))

                if offset is None:
                    v, omega = self._pursuit_command(points, dists, progress, point_speed)
                else:
                    # Velocity wanted at the point: along the path, plus a pull back onto it
                    vx = point_speed * tx + self.PATH_CORRECTION_GAIN * (near_x - px)
                    vy = point_speed * ty + self.PATH_CORRECTION_GAIN * (near_y - py)
                    # Rotate into the robot frame, then solve for the robot's motion
                    c, s = math.cos(self.theta), math.sin(self.theta)
                    ux = c * vx + s * vy
                    uy = -s * vx + c * vy
                    a, b = offset
                    omega = uy / a
                    v = ux + omega * b

                left = v - omega * self.track_width / 2.0
                right = v + omega * self.track_width / 2.0

                # Scale both wheels together so the direction of travel is preserved
                scale = min(1.0, max_wheel_speed / max(abs(left), abs(right), 1e-9))
                left, right, v, omega = (k * scale for k in (left, right, v, omega))
                self.io.set_velocity(left, right)

                left_meas, right_meas = self._get_wheel_velocities()
                writer.writerow([f"{value:.4f}" for value in (
                    time.monotonic() - t_start, self.x, self.y, self.theta, px, py,
                    progress, error, v, omega, left, right, left_meas, right_meas,
                )])
                yield
        finally:
            # Runs on completion, errors, and if the generator is closed early
            self.io.set_velocity(0.0, 0.0)
            log_file.close()

    def stop_for(self, seconds):
        """Generator that stands still."""
        self.io.set_velocity(0.0, 0.0)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            yield

    def turn_to(self, heading, turn=None):
        """Generator that turns in place to heading (rad). turn: about how far to turn (rad, positive = left), to
        go the long way round. The shortest way if it isn't given."""
        lead = 2 * self.TURN_SPEED / self.track_width * self.STOP_LEAD
        for _ in range(5):   # it may stop a little off: check, and correct
            left = self._heading_error(heading)   # still to turn. Not wrapped, so it can be more than half a turn
            if turn is not None:
                left += 2 * math.pi * round((turn - left) / (2 * math.pi))
                turn = None
            if abs(left) < self.TURN_TOL:
                return
            side = math.copysign(1.0, left)
            while True:
                self.io.set_velocity(-side * self.TURN_SPEED, side * self.TURN_SPEED)
                before = self.theta
                yield
                left -= math.atan2(math.sin(self.theta - before), math.cos(self.theta - before))
                if side * left < lead:
                    break
            yield from self.stop_for(0.5)

    def drive_line(self, start, end, on_step=None, run_up=0.0, run_out=0.0, step=0.05, reverse=False, turn=None):
        """Generator that turns in place, then drives the axle midpoint along the straight line from start to end.

        on_step, if given, is called about every step meters, without stopping, except in the first
        run_up and the last run_out meters. reverse: drive backwards. turn: see turn_to.
        """
        direction = math.atan2(end[1] - start[1], end[0] - start[0])
        c, s = math.cos(direction), math.sin(direction)
        heading = direction + math.pi if reverse else direction
        length = math.dist(start, end)
        steps = []
        if on_step is not None:
            active = length - run_up - run_out
            count = max(1, round(active / step))
            steps = [run_up + k * active / count for k in range(count)]

        yield from self.turn_to(heading, turn)
        while True:
            dx, dy = self.x - start[0], self.y - start[1]
            along = dx * c + dy * s
            if steps and along >= steps[0]:
                steps.pop(0)
                on_step()
            if along >= length - self.LINE_SPEED * self.STOP_LEAD:
                break
            # Steer back to the line by speeding up one wheel: the other can't go slower
            to_line = min(max(3.0 * (dx * s - dy * c), -0.3), 0.3)
            steer = min(max(1.2 * (self._heading_error(heading) + to_line), -0.06), 0.06)
            slow, fast = self.LINE_SPEED, self.LINE_SPEED + abs(steer)
            left, right = (slow, fast) if (steer > 0) != reverse else (fast, slow)
            self.io.set_velocity(*((-left, -right) if reverse else (left, right)))
            yield
        yield from self.stop_for(0.5)

    def _heading_error(self, heading):
        """How far to turn left to face heading (rad), in -pi to pi."""
        return math.atan2(math.sin(heading - self.theta), math.cos(heading - self.theta))

    def _project_onto_path(self, points, dists, pos, progress):
        """Distance along the path of the closest spot at or just ahead of progress.

        Only a short window is searched, so a path that crosses itself or ends
        where it started can't make progress jump.
        """
        window_end = progress + self.PATH_SEARCH_WINDOW
        best_s, best_d = progress, float("inf")
        for i in range(len(points) - 1):
            s0, s1 = dists[i], dists[i + 1]
            if s1 < progress or s0 > window_end:
                continue
            (x0, y0), (x1, y1) = points[i], points[i + 1]
            seg = s1 - s0
            along = ((pos[0] - x0) * (x1 - x0) + (pos[1] - y0) * (y1 - y0)) / seg
            s = min(max(s0 + along, progress, s0), s1, window_end)
            f = (s - s0) / seg
            d = math.hypot(x0 + f * (x1 - x0) - pos[0], y0 + f * (y1 - y0) - pos[1])
            if d < best_d:
                best_s, best_d = s, d
        return best_s

    @staticmethod
    def _path_at(points, dists, s):
        """Position and unit direction of the path at distance s along it."""
        i = 0
        while i < len(points) - 2 and s >= dists[i + 1]:
            i += 1
        (x0, y0), (x1, y1) = points[i], points[i + 1]
        seg = dists[i + 1] - dists[i]
        f = min(max((s - dists[i]) / seg, 0.0), 1.0)
        pos = (x0 + f * (x1 - x0), y0 + f * (y1 - y0))
        return pos, ((x1 - x0) / seg, (y1 - y0) / seg)

    def _pursuit_command(self, points, dists, progress, speed):
        """(v, omega) that steers the axle midpoint toward a spot further along the path."""
        (gx, gy), _ = self._path_at(points, dists, progress + self.PATH_LOOKAHEAD)
        heading = math.atan2(gy - self.y, gx - self.x) - self.theta
        alpha = math.atan2(math.sin(heading), math.cos(heading))
        if abs(alpha) > math.radians(60):   # facing well away: turn in place first
            return 0.0, alpha
        reach = max(math.hypot(gx - self.x, gy - self.y), 0.05)
        return speed, 2.0 * speed * math.sin(alpha) / reach

    def periodic(self):
        """Call this every control loop cycle."""
        self.io.update()

        if self.pose_source is not None:
            self.x, self.y, self.theta = self.pose_source()
            return

        left_pos, right_pos = self.io.get_encoder_positions()
        d_left = left_pos - self.last_left_pos
        d_right = right_pos - self.last_right_pos
        self.last_left_pos = left_pos
        self.last_right_pos = right_pos

        d_center = (d_left + d_right) / 2.0
        d_theta = (d_right - d_left) / self.track_width

        self.x += d_center * math.cos(self.theta + d_theta / 2.0)
        self.y += d_center * math.sin(self.theta + d_theta / 2.0)

        if hasattr(self.io, "yaw"):
            self.theta = self.io.yaw
        else:
            self.theta += d_theta

    def get_pose(self) -> dict:
        """Return the current odometry pose of the robot in the global frame."""
        return {"x": self.x, "y": self.y, "theta": self.theta}
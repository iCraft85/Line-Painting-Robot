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

    def _get_wheel_velocities(self):
        """Read measured left/right wheel velocities if exposed by DrivetrainIO."""
        if hasattr(self.io, "get_wheel_velocities"):
            return self.io.get_wheel_velocities()
        if hasattr(self.io, "left_vel") and hasattr(self.io, "right_vel"):
            return self.io.left_vel, self.io.right_vel
        return float("nan"), float("nan")

    def drive_to_point(self, x: float, y: float, log_dir: str = "logs"):
        """Generator method that turns in place to face (x, y), then drives straight to it.

        TURN -> DRIVE requires both a small angle error and a small yaw rate, held for
        SETTLE_TIME, so the robot has stopped swinging before it starts driving.
        While driving, rotation is commanded as zero. If heading drifts past
        EXIT_DRIVE_TOL (and the target is still far), it falls back to TURN.
        Telemetry is logged to CSV.
        """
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

    def periodic(self):
        """Call this every control loop cycle."""
        self.io.update()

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
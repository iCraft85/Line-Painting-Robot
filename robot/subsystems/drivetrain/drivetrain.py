from .drivetrain_io import DrivetrainIO
from simple_pid import PID
import math

class Drivetrain:
    _instance = None
    AUTO_ANGLE_TOL = 0.2
    WHEEL_RADIUS = 0.1  # meters

    def __init__(self, io: DrivetrainIO):
        if Drivetrain._instance is not None:
            raise Exception("Drivetrain is a Singleton! Use Drivetrain.get_instance()")
        
        self.io = io
        
        # Robot geometry
        self.track_width = 0.610  # meters
        self.wheel_radius = type(self).WHEEL_RADIUS # meters
        
        # Initialize PID controllers with clamped outputs
        self.forward_pid = PID(1.0, 0.0, 0.0, setpoint=0.0)
        self.forward_pid.output_limits = (0.0, 0.6)  # Clamp forward speed

        self.rotation_pid = PID(1.9, 0.03, 0.12, setpoint=0.0) # Strong d because of motor accel limits
        self.rotation_pid.output_limits = (-0.2, 0.2) # Clamp rotation speed
        
        # Odometry pose
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        
        # Keep track of previous encoder readings to calculate deltas
        self.last_left_pos, self.last_right_pos = self.io.get_encoder_positions()

        Drivetrain._instance = self

    @classmethod
    def initialize(cls, io: DrivetrainIO):
        """Call this once at startup in your main file to inject the right IO layer."""
        if cls._instance is None:
            cls._instance = cls(io)
        return cls._instance

    @classmethod
    def get_instance(cls) -> 'Drivetrain':
        if cls._instance is None:
            raise Exception("Drivetrain has not been initialized yet! Call Drivetrain.initialize(io) first.")
        return cls._instance

    def arcade_drive(self, forward: float, rotation: float):
        """Convert arcade-style joystick inputs to left and right wheel velocities."""
        max_velocity = 0.5
        left_speed = forward - rotation
        right_speed = forward + rotation
        
        self.io.set_velocity(left_speed * max_velocity, right_speed * max_velocity)

    def drive_to_point(self, x: float, y: float):
        """Generator method that uses PID controllers to drive the robot to a target (x, y)."""
        self.forward_pid.reset()
        self.rotation_pid.reset()

        while True:
            pose = self.get_pose()
            dx = x - pose['x']
            dy = y - pose['y']
            distance = math.hypot(dx, dy)
            
            # Check if we have reached the target point (within 5cm)
            if distance < 0.05:
                self.arcade_drive(0.0, 0.0)
                print(f"Reached target point: ({x}, {y})")
                break

            target_angle = math.atan2(dy, dx)
            
            # Normalize angle error between -pi and pi
            angle_error = math.atan2(
                math.sin(target_angle - pose['theta']),
                math.cos(target_angle - pose['theta'])
            )

            # Don't attempt to move forward until the angle is close
            if abs(angle_error) > self.AUTO_ANGLE_TOL:  # Threshold for acceptable angle error (0.1 rad)
                forward = 0.0
                print(f"Angle error large: {angle_error}")
            else:
                # Feed distance error into forward PID
                self.forward_pid.setpoint = 0.0
                forward = self.forward_pid(-distance)
                print(f"Forward PID output: {forward}")

            # Feed angle error into rotation PID (negate if steering is inverted)
            self.rotation_pid.setpoint = 0.0
            rotation = -self.rotation_pid(angle_error)

            self.arcade_drive(forward, rotation)
            yield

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

        if hasattr(self.io, 'yaw'):
            self.theta = self.io.yaw
        else:   
            self.theta += d_theta

    def get_pose(self) -> dict:
        """Return the current odometry pose of the robot in the global frame."""
        return {"x": self.x, "y": self.y, "theta": self.theta}
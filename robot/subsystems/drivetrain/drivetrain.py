from .drivetrain_io import DrivetrainIO

class Drivetrain:
    _instance = None
    WHEEL_RADIUS = 0.05  # meters

    def __init__(self, io: DrivetrainIO):
        if Drivetrain._instance is not None:
            raise Exception("Drivetrain is a Singleton! Use Drivetrain.get_instance()")
        
        self.io = io
        
        # Robot geometry
        self.track_width = 0.5  # meters
        self.wheel_radius = type(self).WHEEL_RADIUS
        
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
        """Convert arcade-style joystick inputs to left and right wheel velocities.
        
        Args:
            forward (float): The forward/backward component of the joystick input [-1, 1].
            rotation (float): The rotational component of the joystick input [-1, 1].

        Returns:
            None
        """
        max_velocity = 1.0
        left_speed = forward - rotation
        right_speed = forward + rotation
        
        self.io.set_velocity(left_speed * max_velocity, right_speed * max_velocity)

    def periodic(self):
        """Call this every control loop cycle."""
        # 1. Tell IO to step (read sensors or update sim physics)
        self.io.update()
        
        # 2. Update Odometry
        left_pos, right_pos = self.io.get_encoder_positions()
        d_left = left_pos - self.last_left_pos
        d_right = right_pos - self.last_right_pos
        self.last_left_pos = left_pos
        self.last_right_pos = right_pos
        
        # Differential drive odometry math
        d_center = (d_left + d_right) / 2.0
        d_theta = (d_right - d_left) / self.track_width
        
        self.x += d_center * __import__('math').cos(self.theta + d_theta / 2.0)
        self.y += d_center * __import__('math').sin(self.theta + d_theta / 2.0)
        self.theta += d_theta

    def get_pose(self) -> dict:
        """Return the current odometry pose of the robot in the global frame.

        Returns:
            dict: A dictionary containing the robot's pose with keys 'x', 'y', and 'theta'.
        """
        return {"x": self.x, "y": self.y, "theta": self.theta}
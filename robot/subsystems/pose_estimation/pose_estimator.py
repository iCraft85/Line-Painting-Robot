from subsystems.drivetrain import Drivetrain

class PoseEstimator:
    _instance = None
    WHEEL_RADIUS = 0.05  # meters

    def __init__(self):
        if PoseEstimator._instance is not None:
            raise Exception("PoseEstimator is a Singleton! Use PoseEstimator.get_instance()")

        PoseEstimator._instance = self
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

    @classmethod
    def initialize(cls):
        """Call this once at startup in your main file to inject the right IO layer."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def get_instance(cls) -> 'PoseEstimator':
        if cls._instance is None:
            raise Exception("PoseEstimator has not been initialized yet! Call PoseEstimator.initialize() first.")
        return cls._instance

    def periodic(self):
        odometry_estimate = Drivetrain.get_instance().get_pose()

        # Temporarily fuse odoemtry to estimate #TODO
        self.x = odometry_estimate['x']
        self.y = odometry_estimate['y']
        self.theta = odometry_estimate['theta']
        pass

    def get_pose(self) -> dict:
        """Return the current estimated pose based on vision and odometry data.

        Returns:
            dict: A dictionary containing the robot's pose with keys 'x', 'y', and 'theta'.
        """
        return {"x": self.x, "y": self.y, "theta": self.theta}
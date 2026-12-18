from debug.visualizer import RobotVisualizer
from subsystems.drivetrain import Drivetrain

class Sprayer:
    _instance = None
    SPRAY_TIME = 0.5 # seconds per mark

    def __init__(self):
        Sprayer._instance = self

    @classmethod
    def initialize(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def get_instance(cls) -> 'Sprayer':
        if cls._instance is None:
            raise Exception("Sprayer has not been initialized yet! Call Sprayer.initialize() first.")
        return cls._instance
        

    def mark_point(self):
        RobotVisualizer.get_instance().mark_point(self.SPRAY_TIME)
        Drivetrain.get_instance().spray_dot(self.SPRAY_TIME)

    def periodic(self):
        pass
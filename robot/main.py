import time

from debug.visualizer import RobotVisualizer
from estimation.pose_estimator import PoseEstimator
from mission import *
from subsystems.drivetrain import (
    Drivetrain,
    DrivetrainHardwareIO,
    DrivetrainSimIO,
)

<<<<<<< HEAD
# Configures if we should run in sim or real mode
IS_REAL_ROBOT = False
=======
IS_REAL_ROBOT = True # Set to False to run sim mode
IS_TELELOP = False # Set to False to run in auto
>>>>>>> 1bbe16b22e0323b8c1200a41db3daf24fbded6d1

def main():
    if IS_REAL_ROBOT:
        io = DrivetrainHardwareIO("COM3", Drivetrain.WHEEL_RADIUS)
        print("Running on REAL hardware.")
    else:
        io = DrivetrainSimIO(Drivetrain.WHEEL_RADIUS)
        print("Running in SIMULATION.")

    drivetrain = Drivetrain.initialize(io)
    pose_estimator = PoseEstimator.initialize()
    visualizer = RobotVisualizer()

    auto_generator = get_autonomous()

    while True:
        start_time = time.time()
        if IS_TELELOP:
            run_teleop()
        else:
            try:
                next(auto_generator)
            except StopIteration:
                drivetrain.arcade_drive(0.0, 0.0)

        drivetrain.periodic()
        pose_estimator.periodic()

        # Update visualizer
        pose = pose_estimator.get_pose()
        visualizer.update(pose)

        # Make the loops exactly 20 ms
        elapsed = time.time() - start_time
        time.sleep(max(0, 0.02 - elapsed))

if __name__ == "__main__":
    main()
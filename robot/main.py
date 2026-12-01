import time

from subsystems.drivetrain import (
    Drivetrain,
    DrivetrainHardwareIO,
    DrivetrainSimIO,
)
from subsystems.pose_estimation.pose_estimator import PoseEstimator
from mission import *
from debug.visualizer import RobotVisualizer

# Configures if we should run in sim or real mode
IS_REAL_ROBOT = False

def main():
    # 1. Choose the IO implementation
    if IS_REAL_ROBOT:
        io = DrivetrainHardwareIO("COM3", Drivetrain.WHEEL_RADIUS)
        print("Running on REAL hardware.")
    else:
        io = DrivetrainSimIO(Drivetrain.WHEEL_RADIUS)
        print("Running in SIMULATION.")

    drivetrain = Drivetrain.initialize(io)
    pose_estimator = PoseEstimator.initialize()
    visualizer = RobotVisualizer()

    # Main robot loop (replace with mission later)
    # auto_generator = get_autonomous()

    while True:
        start_time = time.time()

        run_teleop()
        # try:
        #     next(auto_generator)
        # except StopIteration:
        #     drivetrain.arcade_drive(0.0, 0.0)

        # Always update core subsystems and pose estimation
        drivetrain.periodic()
        pose_estimator.periodic()
        
        pose = pose_estimator.get_pose()

        # Update the visualizer with the current pose
        visualizer.update(pose)

        # Maintain strict 20ms loop timing
        elapsed = time.time() - start_time
        time.sleep(max(0, 0.02 - elapsed))

if __name__ == "__main__":
    main()
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1") # before numpy loads: small matrices are faster on one core

from debug.visualizer import RobotVisualizer
from estimation.pose_estimator import PoseEstimator
from mission import *
from subsystems.drivetrain import Drivetrain
from subsystems.sprayer.sprayer import Sprayer
from tag_navigator import TagNavigator

IS_REAL_ROBOT = True # Set to False to run sim mode
IS_TELELOP = False # Set to False to run in auto
SPRAY_ENABLED = True # Set to False for a dry run
ARDUINO_PORT = "COM3" if sys.platform == "win32" else "/dev/ttyACM0" # /dev/ttyACM0 on the pi

SPRAYER_POSITION = (0.18, -0.40) # meters from robot center

def main():
    # No screen (pi over SSH): let pygame run without a window
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    print("Running on REAL hardware." if IS_REAL_ROBOT else "Running in SIMULATION.")
    navigator = TagNavigator(ARDUINO_PORT, sim=not IS_REAL_ROBOT, spray_enabled=SPRAY_ENABLED)

    try:
        drivetrain = Drivetrain.initialize(navigator)
        drivetrain.pose_source = navigator.pose # tag-corrected pose instead of wheel-only odometry
        sprayer = Sprayer.initialize()
        pose_estimator = PoseEstimator.initialize()
        visualizer = RobotVisualizer(sprayer_offset=SPRAYER_POSITION)
        if IS_REAL_ROBOT:
            navigator.localization.visualizer = visualizer # shows the path and paint in the browser preview

        auto_generator = get_autonomous(navigator)

        while True:
            start_time = time.time()
            if not navigator.check():
                time.sleep(0.02)
                continue
            if IS_TELELOP:
                run_teleop()
            else:
                try:
                    next(auto_generator)
                except StopIteration:
                    drivetrain.arcade_drive(0.0, 0.0)

            drivetrain.periodic()
            pose_estimator.periodic()
            sprayer.periodic()

            # Update visualizer
            pose = pose_estimator.get_pose()
            visualizer.update(pose)

            # Make the loops exactly 20 ms
            elapsed = time.time() - start_time
            time.sleep(max(0, 0.02 - elapsed))
    finally:
        navigator.close() # stops the motors, also on Ctrl+C or an error

if __name__ == "__main__":
    main()
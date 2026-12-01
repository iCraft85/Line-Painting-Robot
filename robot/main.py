import time

from subsystems.drivetrain import (
    Drivetrain,
    DrivetrainHardwareIO,
    DrivetrainSimIO,
)

# Configures if we should run in sim or real mode
IS_REAL_ROBOT = False 

def main():
    # 1. Choose the IO implementation
    if IS_REAL_ROBOT:
        io = DrivetrainHardwareIO("/dev/ttyACM0", Drivetrain.WHEEL_RADIUS)
        print("Running on REAL hardware.")
    else:
        io = DrivetrainSimIO(Drivetrain.WHEEL_RADIUS)
        print("Running in SIMULATION.")

    # 2. Initialize the Singleton Drivetrain with the chosen IO
    drivetrain = Drivetrain.initialize(io)

    # Main robot loop (running at ~50Hz / every 0.02 seconds)
    while True:
        start_time = time.time()

        # Test
        drivetrain.arcade_drive(forward=0, rotation=0.0)

        # Run periodic updates (reads sensors, updates odometry)
        drivetrain.periodic()

        # Print odometry state for debugging
        pose = drivetrain.get_pose()
        print(f"Pose -> X: {pose['x']:.2f}m, Y: {pose['y']:.2f}m, Theta: {pose['theta']:.2f}rad")

        # Sleep to maintain 50Hz loop rate
        elapsed = time.time() - start_time
        time.sleep(max(0, 0.02 - elapsed))

if __name__ == "__main__":
    main()
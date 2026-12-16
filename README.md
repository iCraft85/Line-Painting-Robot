# Line Painting Robot

Autonomous robot that paints a road-style arrow in a 4 m x 4 m field. Localization fuses AprilTag detections from two front cameras with wheel encoder odometry. See `docs/SPEC.md` for requirements.

Single Python application on the Raspberry Pi. Run it from the `robot/` folder with `python main.py`; set `IS_REAL_ROBOT = False` to run against simulated cameras and drivetrain.

## Layout

```
robot/
    main.py            Main loop: drivetrain, pose estimator, mission
    mission.py         Teleop and autonomous routines
    geometry.py        Transform helpers (rotations, 4x4 poses)
    subsystems/
        drivetrain/        Drivetrain with real (serial) and sim IO
    vision/
        camera.py          Live capture (Camera) + intrinsics and mount pose (CameraModel)
        tag_detector.py    Background AprilTag detection on both cameras
        tag_map.py         Tag poses, built at startup by mapping what the robot sees
        tag_localizer.py   Tag detections -> absolute chassis pose
    estimation/
        pose_estimator.py  Odometry-only estimate used by main.py (Mason's)
        localization.py    Startup survey + EKF fusing odometry/gyro with tag fixes (not wired into main.py yet)
        arduino_io.py      Reads gyro and encoder lines from the Arduino, reconnects if unplugged
    sim/
        synthetic_camera.py  Robot pose -> simulated tag detections
        viewer.py            Interactive top-down + camera view (python -m robot.sim.viewer)
    debug/
config/
    robot.yaml         Wheel and camera mount geometry
    tags.yaml          Tag family and printed size
    camera_left.yaml   Left camera device, exposure, intrinsics
    camera_right.yaml  Right camera device, exposure, intrinsics
    localization.yaml  Survey length, mapping limits, EKF noise
    sim/               Fake tag layout and camera mounts for simulation
tests/
    test_localization.py
tools/
    calibrate.py       Checkerboard capture and intrinsics solve
    tag_test.py        Live tag detection with distance and yaw readout
    localization_test.py  Bench test: live pose, map and camera views (--preview), drive from the page (--drive), log (--log)
    imu_check.py       Gyro sign and drift check
```

## Localization

The world frame is wherever the robot starts. At startup it sits still for `survey_loops`
cycles and records every tag it sees relative to itself, then tracks with an EKF. Tags first
seen mid-run are added once the pose is well known. Tag positions are never measured, so the
tags can be moved between runs. Start the robot with a few tags in view, ideally within
about 2.5 m.

## Cameras

Two cameras at the front-left and front-right corners of the chassis, angled inward. Both are used for AprilTag localization. Each has its own intrinsics file and mount pose in `robot.yaml`.

## Conventions

- Units: meters, seconds, radians.
- Timestamps: one monotonic clock on the Pi. Image timestamps are capture time.
- World frame: right-handed, z up. Origin and axes are the chassis pose at startup.
- Chassis frame: origin at drive axle midpoint, +x forward, +y left, z up.
- Heading: chassis +x from world +x, CCW positive, wrapped to (-pi, pi].
- Nozzle pose: chassis pose plus `nozzle_offset`.

## Development Order

1. Calibrate both cameras.
2. Tag-only localization, shown in an OpenCV window or plot.
3. Encoder odometry.
4. EKF fusion.
5. Dry-run arrow path with spray disabled.
6. Spray control.
7. Operator UI.

## Setup

On the Pi, also install `v4l-utils` (camera exposure settings): `sudo apt install v4l-utils`.

```
python -m venv .venv
pip install -r requirements.txt
python -m pytest
```

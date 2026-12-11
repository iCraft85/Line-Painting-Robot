# Line Painting Robot

Autonomous robot that paints a road-style arrow in a 4 m x 4 m field. Localization fuses AprilTag detections from two front cameras with wheel encoder odometry. See `docs/SPEC.md` for requirements.

Single Python application on the Raspberry Pi. Every module also runs on a laptop against recorded data (replay mode).

## Layout

```
robot/
    interfaces.py      Shared message types
    geometry.py        Transform helpers (rotations, 4x4 poses)
    main.py            Wires modules together, live or replay
    odometry.py        Encoder counts -> relative motion
    subsystems/
        drivetrain/        Drivetrain with real (serial) and sim IO
    vision/
        camera.py          Images and capture timestamps (live or replay)
        camera_model.py    Intrinsics + mount pose; projects camera-frame points to pixels
        tag_map.py         Tag poses from YAML -> world corner coordinates
        tag_localizer.py   Images from both cameras -> absolute chassis pose
    estimation/
        localization.py    Planar EKF: encoder motion + tag pose -> estimated pose
    control/
        controller.py      Estimated nozzle pose + path -> commands
        mission.py         States: idle, positioning, painting, paused, fault
    replay/
        replay.py          Feeds recordings through the live interfaces
    sim/
        synthetic_camera.py  Robot pose -> simulated tag corner pixels
        viewer.py            Interactive top-down + camera view (python -m robot.sim.viewer)
        accuracy_map.py      Predicted tag-only error across the field (python -m robot.sim.accuracy_map)
config/
    robot.yaml         Wheel radius, wheel base, encoder CPR, nozzle offset, camera mounts
    tags.yaml          Tag family, size, world pose of each tag
    camera_left.yaml   Left camera intrinsics
    camera_right.yaml  Right camera intrinsics
    localization.yaml  EKF noise and tag rejection limits
    controller.yaml    Speed limits, path following and spray tolerances
    hardware.yaml      Serial port, baud rate, command timeout
    sim/
        tags_placeholder.yaml  Fake 16-tag layout for simulation
        camera_mounts.yaml     Placeholder camera mount poses for simulation
docs/
    SPEC.md
    serial_protocol.md
    coordinate_frames.md
recordings/            Logged runs; large files stay out of git
tests/
tools/                 Calibration, recording, plotting scripts
```

## Cameras

Two cameras at the front-left and front-right corners of the chassis, angled inward. Both are used for AprilTag localization. Each has its own intrinsics file and mount pose in `robot.yaml`.

## Conventions

- Units: meters, seconds, radians.
- Timestamps: one monotonic clock on the Pi. Image timestamps are capture time.
- World frame: right-handed, z up. Origin and axes defined in `tags.yaml`.
- Chassis frame: origin at drive axle midpoint, +x forward, +y left, z up.
- Heading: chassis +x from world +x, CCW positive, wrapped to (-pi, pi].
- Nozzle pose: chassis pose plus `nozzle_offset`.

## Interfaces

| Message        | Fields                                                                                      | Producer      | Consumer            |
| -------------- | ------------------------------------------------------------------------------------------- | ------------- | ------------------- |
| EncoderReading | t, left_count, right_count                                                                  | hardware      | localization        |
| CameraFrame    | t (capture), camera_id (left/right), image (raw grayscale uint8)                            | camera        | tag_localizer       |
| TagPose        | t (capture), x, y, heading, covariance 3x3, tag_ids, num_corners, reprojection_error (px)   | tag_localizer | localization        |
| RobotState     | t, x, y, heading, speed, turn_rate, covariance 5x5                                          | localization  | controller, mission |
| ControlCommand | t, left_wheel_target, right_wheel_target, spray_enabled                                     | controller    | hardware            |

Wheel targets are in rad/s. Messages validate their fields on construction and raise `ValueError` on bad input (see `robot/interfaces.py`).

## Development Order

1. Calibrate both cameras.
2. Tag-only localization, shown in an OpenCV window or plot.
3. Encoder odometry.
4. EKF fusion.
5. Dry-run arrow path with spray disabled.
6. Spray control.
7. Operator UI.

## Setup

```
python -m venv .venv
pip install -r requirements.txt
python -m pytest
```

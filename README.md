# Line Painting Robot

Mason's code drives the robot (`robot/`). `robot/localization/` tells it where it is: it takes the position from the
encoders and gyro, corrects it with AprilTags seen by the two front cameras, and gives it back.

## Use the localization

```python
from localization import Localization

localization = Localization(Drivetrain.WHEEL_RADIUS)              # once, at startup
pose = localization.get_position(drivetrain.get_pose())           # every loop
# {"x": 1.02, "y": -0.31, "theta": 0.52}
```

- In: the odometry `{"x", "y", "theta"}` that `Drivetrain.get_pose()` already returns. Out: the same, corrected.
- Metres and radians from where the robot started: x forward, y left, counter-clockwise positive.
- The first line waits a few seconds while it measures the tags. Keep the robot still with at least one tag in view,
  ideally several within 2.5 m. Tags can stand anywhere, but must not move while it runs.
- `get_position()` returns at once. The cameras and the math run in the background.

To watch it in a browser (map with tags and robot, left and right camera), open the address it prints:

```
cd robot
python -m localization.preview --drive     # drive with WASD in the browser, instead of main.py
python -m localization.preview             # cameras only, move the robot by hand
```

or inside the robot's program: `Localization(Drivetrain.WHEEL_RADIUS, preview=True)`. Only one program can use the cameras.

`robot/main.py` already does this, through `robot/tag_navigator.py`: at startup it measures the tags in view, turns the
robot once around to map the rest, then draws the arrow. `Drivetrain.get_pose()` is the corrected position there, so
`follow_path` and `drive_to_point` steer by it. With `IS_REAL_ROBOT = False` there are no tags, only simulated odometry.

**Distances are real metres.** `Drivetrain.WHEEL_RADIUS` is 0.1, but the wheels roll like 0.125 m. `main.py` uses the
0.125 from `config/robot.yaml`. If your own odometry uses another radius, pass that one to `Localization`, which corrects it.

## Files

| File | What it does |
| --- | --- |
| `robot/tag_navigator.py` | Connects the Arduino and the localization to `main.py`, and does the mapping spin |
| `robot/estimation/arduino_io.py` | Serial link to the Arduino: encoders, gyro, wheel speeds, sprayer |
| `robot/localization/localization.py` | `get_position()`, and the loop behind it |
| `robot/localization/smoother.py` | Fits the last 2 s of motion to the tags seen |
| `robot/localization/tags.py` | Works out where the tags are, and the robot from them |
| `robot/localization/camera.py` | Cameras, lens model, tag detection |
| `robot/localization/preview.py` | The browser preview |
| `config/` | Camera calibration and mounts, tag size, tuning |
| `tools/deploy.ps1` | Copy everything to the Pi (replaces what is there) |
| `tools/fetch_logs.ps1` | Copy the logs from the Pi. Do this before deploying, which deletes them there |
| `tools/calibrate.py left` | Lens calibration in a browser, if a lens was changed or refocused |
| `tools/calibrate_mounts.py --write` | If a camera was bumped: robot still, 2-4 tags in both views |

## Setup

```
python -m venv .venv                  # Python 3.12
pip install -r requirements.txt
sudo apt install v4l-utils            # on the Pi, for camera exposure
```

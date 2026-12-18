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

Blue is where the robot went, and while it draws the arrow, pink is the same from the encoders and IMU alone. Once `main.py` starts the arrow, the map shows its path in white and the paint in orange, from where the sprayer was while
it was on.

The sliders in the corner set each camera's exposure (1 to 90) until the program ends. You can also type the number.
About 7 suits daylight outside, and 60 indoors. To keep a value, put it in
`exposure_time_absolute` in `config/camera_<left|right>.yaml`.

`robot/main.py` already does this, through `robot/tag_navigator.py`: at startup it measures the tags in view, then turns
the robot once around in 15 degree steps, stopping only until each tag in view has been seen often enough. Then it corrects
all tag positions and the camera tilts together, which also adds most tags that are still yellow in the preview (circles on
the map). It drives up to any that are left, from one to the next, and leaves a tag out after two tries.

Then it draws the largest arrow (0.5 to 2 m) that fits between the tags (`robot/arrow_planner.py`), about in the middle of them. It paints
one straight side at a time without stopping, some of them driving backwards, because that needs less room. It keeps the robot
20 cm from the middle of every tag, and its wheels off the wet paint: check `body` and `caster` in `config/robot.yaml`.
If the encoders or the IMU stop working, the preview says so, and the robot pauses and restarts the
Arduino (`Z` in `firmware/robot/robot.ino`). If it sees no tags at startup, or can't see a tag up close, it tries other
camera exposures and keeps the one that finds the most tags. `Drivetrain.get_pose()` is the corrected position there, so
`follow_path` and `drive_to_point` steer by it. With `IS_REAL_ROBOT = False` there are no tags, only simulated odometry.

**Distances are real metres.** `Drivetrain.WHEEL_RADIUS` is 0.1, but the wheels roll like 0.125 m. `main.py` uses the
0.125 from `config/robot.yaml`. If your own odometry uses another radius, pass that one to `Localization`, which corrects it.

## Files

| File | What it does |
| --- | --- |
| `robot/tag_navigator.py` | Connects the Arduino and the localization to `main.py`, and does the mapping spin |
| `robot/arrow_planner.py` | Finds the largest arrow that fits, and the route to paint it |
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

# Line Painting Robot: Specification

## Objective

Autonomous ground robot that paints a road-style arrow on the floor of a 4 m x 4 m field, localizing with AprilTags and wheel encoders.

## Requirements

| Item                   | Value                                   |
| ---------------------- | --------------------------------------- |
| Field size             | 4 m x 4 m                               |
| Line position accuracy | ±2 cm (painted line vs. commanded path) |
| Painting speed         | Slow; not a requirement                 |
| Demo                   | Paint a road-style arrow (shaft + head) |
| Arrow dimensions       | TBD                                     |
| Line width             | TBD                                     |

## Robot

| Item                       | Value                                                               |
| -------------------------- | ------------------------------------------------------------------- |
| Drive                      | Differential drive, wheel encoders on both wheels                   |
| Main computer              | Raspberry Pi (Python application)                                   |
| Motor controller           | Microcontroller over USB serial; runs wheel speed loops             |
| Cameras                    | 2, mounted at the front-left and front-right corners, angled inward |
| Paint                      | Spray nozzle, on/off controlled by microcontroller                  |
| Wheel radius, wheel base   | TBD (measured, stored in `config/robot.yaml`)                       |
| Nozzle position on chassis | TBD                                                                 |
| Camera mount poses         | TBD                                                                 |

## Localization

| Item                 | Value                                                 |
| -------------------- | ----------------------------------------------------- |
| Absolute reference   | AprilTags, family `tag36h11`                          |
| Tag mounting         | 3D-printed mounts, tag elevated ~5 cm above the floor |
| Tag size             | TBD                                                   |
| Tag count and layout | TBD (stored in `config/tags.yaml`)                    |
| Relative reference   | Wheel encoder odometry                                |
| Fusion               | Planar EKF: encoder predict, tag pose update          |
| State                | x, y, heading, speed, turn rate                       |

## Software

| Item          | Choice                          |
| ------------- | ------------------------------- |
| Language      | Python                          |
| Vision        | OpenCV, pupil-apriltags         |
| Math          | NumPy                           |
| Hardware link | pyserial over USB               |
| Configuration | YAML                            |
| Testing       | pytest, replay of recorded data |

## Conventions

- Units: meters, seconds, radians.
- World frame: right-handed, z up, origin and axes defined in `config/tags.yaml`.
- Chassis frame: origin at drive axle midpoint, +x forward, +y left.
- Heading: CCW from world +x, wrapped to (-pi, pi].

## Safety

- Microcontroller stops motors and spray if no command arrives within the timeout (value TBD).
- Physical emergency stop.
- Spray is disabled outside the painting state.

## Acceptance Tests

1. Tag-only pose within ±2 cm at surveyed points on the field.
2. Fused pose within ±2 cm over a full lap of the field.
3. Dry run (spray off) follows the arrow path within ±2 cm.
4. Painted arrow within ±2 cm of the commanded path.

## Open Items

- Tag size, count and placement
- Camera model, resolution and mount angles
- Arrow dimensions and line width
- Wheel target units (m/s or rad/s)
- Serial message format, baud rate, command timeout

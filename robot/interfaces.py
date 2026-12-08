"""Message types passed between modules.

Conventions for every message:
    Units: meters, seconds, radians.
    t: seconds on the Pi's monotonic clock (time.monotonic()).
       For images and anything derived from them, t is capture time.
    Poses: chassis frame expressed in the world frame.
    Heading: CCW from world +x, wrapped to (-pi, pi].

This module holds data only. It imports nothing from the robot package.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

CameraId = Literal["left", "right"]


def _check_finite(value, name):
    """Raise ValueError unless value is a finite number."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


def _check_heading(value, name):
    """Raise ValueError unless value is a finite angle in (-pi, pi]."""
    _check_finite(value, name)
    if not -math.pi < value <= math.pi:
        raise ValueError(f"{name} must be in (-pi, pi], got {value}")


def _check_covariance(cov, n, name):
    """Raise ValueError unless cov is a finite, symmetric n x n matrix with non-negative variances."""
    if not isinstance(cov, np.ndarray):
        raise ValueError(f"{name} must be np.ndarray, got {type(cov).__name__}")
    if cov.shape != (n, n):
        raise ValueError(f"{name} must have shape {(n, n)}, got {cov.shape}")
    if not np.isfinite(cov).all():
        raise ValueError(f"{name} must contain only finite values")
    if not np.allclose(cov, cov.T):
        raise ValueError(f"{name} must be symmetric")
    if (np.diag(cov) < 0).any():
        raise ValueError(f"{name} has negative variance on the diagonal: {np.diag(cov)}")


@dataclass(frozen=True, slots=True, eq=False)
class CameraFrame:
    """One raw image from a front camera.

    Attributes:
        t: Capture time (s).
        camera_id: Which camera took the image.
        image: Raw (not undistorted) grayscale image, uint8, shape (480, 640).
    """

    t: float
    camera_id: CameraId
    image: np.ndarray

    def __post_init__(self):
        if not isinstance(self.image, np.ndarray):
            raise ValueError(f"image must be np.ndarray, got {type(self.image).__name__}")

        if self.image.ndim != 2:
            raise ValueError(f"image must be 2D grayscale, got shape {self.image.shape}")

        if self.image.dtype != np.uint8:
            raise ValueError(f"image must be uint8, got {self.image.dtype}")

        if self.camera_id not in ("left", "right"):
            raise ValueError(f"camera_id must be 'left' or 'right', got {self.camera_id!r}")


@dataclass(frozen=True, slots=True, eq=False)
class TagDetection:
    """One tag found in one camera image. Produced by the detector or the simulator.

    Attributes:
        t: Capture time of the image (s).
        camera_id: Which camera saw the tag.
        tag_id: Tag ID.
        corners: Raw (distorted) pixel coordinates, shape (4, 2), float.
            Counter-clockwise in the image starting at the tag's bottom-left
            (pupil-apriltags order).
    """

    t: float
    camera_id: CameraId
    tag_id: int
    corners: np.ndarray

    def __post_init__(self):
        if self.camera_id not in ("left", "right"):
            raise ValueError(f"camera_id must be 'left' or 'right', got {self.camera_id!r}")
        if not isinstance(self.corners, np.ndarray) or self.corners.shape != (4, 2):
            raise ValueError(f"TagDetection.corners must be a (4, 2) array, got {getattr(self.corners, 'shape', type(self.corners))}")
        if not np.isfinite(self.corners).all():
            raise ValueError("TagDetection.corners must be finite")


@dataclass(frozen=True, slots=True, eq=False)
class TagPose:
    """Absolute chassis pose computed from tag detections in one or both cameras.

    Attributes:
        t: Capture time of the image(s) the pose came from (s).
        x: Chassis x in world frame (m).
        y: Chassis y in world frame (m).
        heading: Chassis heading (rad), in (-pi, pi].
        covariance: 3x3 covariance of (x, y, heading).
        tag_ids: IDs of the tags used in the solve.
        num_corners: Number of tag corners used in the solve.
        reprojection_error: RMS reprojection error of the solve (px).
    """

    t: float
    x: float
    y: float
    heading: float
    covariance: np.ndarray
    tag_ids: tuple[int, ...]
    num_corners: int
    reprojection_error: float

    def __post_init__(self):
        _check_finite(self.x, "TagPose.x")
        _check_finite(self.y, "TagPose.y")
        _check_heading(self.heading, "TagPose.heading")
        _check_covariance(self.covariance, 3, "TagPose.covariance")
        if not self.tag_ids:
            raise ValueError("TagPose.tag_ids must not be empty")
        if self.num_corners < 4:
            raise ValueError(f"TagPose.num_corners must be >= 4, got {self.num_corners}")
        _check_finite(self.reprojection_error, "TagPose.reprojection_error")
        if self.reprojection_error < 0:
            raise ValueError(f"TagPose.reprojection_error must be >= 0, got {self.reprojection_error}")


@dataclass(frozen=True, slots=True)
class EncoderReading:
    """Cumulative wheel encoder counts. Owned by the hardware side.

    Attributes:
        t: Time of the reading on the Pi clock (s), converted from MCU time.
        left_count: Cumulative left wheel ticks.
        right_count: Cumulative right wheel ticks.
    """

    t: float
    left_count: int
    right_count: int


@dataclass(frozen=True, slots=True, eq=False)
class RobotState:
    """Fused pose and velocity estimate from the EKF.

    Attributes:
        t: Time the estimate is valid for (s).
        x: Chassis x in world frame (m).
        y: Chassis y in world frame (m).
        heading: Chassis heading (rad), in (-pi, pi].
        speed: Forward speed (m/s).
        turn_rate: Yaw rate, CCW positive (rad/s).
        covariance: 5x5 covariance of (x, y, heading, speed, turn_rate).
    """

    t: float
    x: float
    y: float
    heading: float
    speed: float
    turn_rate: float
    covariance: np.ndarray

    def __post_init__(self):
        _check_finite(self.x, "RobotState.x")
        _check_finite(self.y, "RobotState.y")
        _check_heading(self.heading, "RobotState.heading")
        _check_finite(self.speed, "RobotState.speed")
        _check_finite(self.turn_rate, "RobotState.turn_rate")
        _check_covariance(self.covariance, 5, "RobotState.covariance")


@dataclass(frozen=True, slots=True)
class ControlCommand:
    """Wheel and spray command sent to the microcontroller. Owned by the hardware side.

    Attributes:
        t: Time the command was issued (s).
        left_wheel_target: Left wheel speed target (rad/s).
        right_wheel_target: Right wheel speed target (rad/s).
        spray_enabled: Spray valve open.
    """

    t: float
    left_wheel_target: float
    right_wheel_target: float
    spray_enabled: bool

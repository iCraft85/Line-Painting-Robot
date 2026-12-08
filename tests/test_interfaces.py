"""Validation tests for robot/interfaces.py."""

import dataclasses
import math

import numpy as np
import pytest

from robot.interfaces import (
    CameraFrame, ControlCommand, EncoderReading, RobotState, TagDetection, TagPose,
)


def make_frame(**overrides):
    fields = dict(t=0.0, camera_id="left", image=np.zeros((480, 640), np.uint8))
    fields.update(overrides)
    return CameraFrame(**fields)


def make_tag_pose(**overrides):
    fields = dict(
        t=0.0, x=1.0, y=2.0, heading=0.5, covariance=np.eye(3) * 0.01,
        tag_ids=(0, 1), num_corners=8, reprojection_error=0.3,
    )
    fields.update(overrides)
    return TagPose(**fields)


def make_robot_state(**overrides):
    fields = dict(
        t=0.0, x=1.0, y=2.0, heading=0.5, speed=0.1, turn_rate=0.0,
        covariance=np.eye(5) * 0.01,
    )
    fields.update(overrides)
    return RobotState(**fields)


def asymmetric(n):
    cov = np.eye(n)
    cov[0, 1] = 0.5
    return cov


# CameraFrame

def test_frame_valid():
    make_frame()


@pytest.mark.parametrize("image", [
    np.zeros((480, 640, 3), np.uint8),   # BGR, not grayscale
    np.zeros((480, 640), np.float32),    # wrong dtype
    [[0, 0], [0, 0]],                    # not an array
])
def test_frame_rejects_bad_image(image):
    with pytest.raises(ValueError):
        make_frame(image=image)


def test_frame_rejects_bad_camera_id():
    with pytest.raises(ValueError):
        make_frame(camera_id="center")


def test_frame_is_frozen():
    frame = make_frame()
    with pytest.raises(dataclasses.FrozenInstanceError):
        frame.t = 5.0


# TagPose

def test_tag_pose_valid():
    make_tag_pose()


def test_tag_pose_accepts_pi():
    make_tag_pose(heading=math.pi)


@pytest.mark.parametrize("heading", [-math.pi, 3.5, -3.5, math.nan, math.inf])
def test_tag_pose_rejects_bad_heading(heading):
    with pytest.raises(ValueError):
        make_tag_pose(heading=heading)


@pytest.mark.parametrize("field", ["x", "y", "reprojection_error"])
def test_tag_pose_rejects_nan(field):
    with pytest.raises(ValueError):
        make_tag_pose(**{field: math.nan})


@pytest.mark.parametrize("cov", [
    np.eye(2),                       # wrong shape
    asymmetric(3),
    np.diag([-1.0, 1.0, 1.0]),       # negative variance
    np.diag([math.nan, 1.0, 1.0]),
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],  # not an array
])
def test_tag_pose_rejects_bad_covariance(cov):
    with pytest.raises(ValueError):
        make_tag_pose(covariance=cov)


def test_tag_pose_accepts_negative_off_diagonal():
    cov = np.eye(3)
    cov[0, 1] = cov[1, 0] = -0.2
    make_tag_pose(covariance=cov)


def test_tag_pose_rejects_empty_tag_ids():
    with pytest.raises(ValueError):
        make_tag_pose(tag_ids=())


def test_tag_pose_rejects_too_few_corners():
    with pytest.raises(ValueError):
        make_tag_pose(num_corners=3)


def test_tag_pose_rejects_negative_reprojection_error():
    with pytest.raises(ValueError):
        make_tag_pose(reprojection_error=-0.1)


def test_replace_revalidates():
    pose = make_tag_pose()
    with pytest.raises(ValueError):
        dataclasses.replace(pose, heading=4.0)


# RobotState

def test_robot_state_valid():
    make_robot_state()


def test_robot_state_rejects_3x3_covariance():
    with pytest.raises(ValueError):
        make_robot_state(covariance=np.eye(3))


@pytest.mark.parametrize("field", ["x", "y", "speed", "turn_rate"])
def test_robot_state_rejects_nan(field):
    with pytest.raises(ValueError):
        make_robot_state(**{field: math.nan})


def test_robot_state_rejects_bad_heading():
    with pytest.raises(ValueError):
        make_robot_state(heading=-math.pi)


# Plain messages

def test_encoder_reading_equality():
    assert EncoderReading(1.0, 10, 20) == EncoderReading(1.0, 10, 20)


def test_control_command_is_frozen():
    cmd = ControlCommand(0.0, 1.0, 1.0, False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cmd.spray_enabled = True


# TagDetection

def test_tag_detection_valid():
    TagDetection(0.0, "right", 3, np.zeros((4, 2)))


@pytest.mark.parametrize("corners", [np.zeros((3, 2)), np.full((4, 2), np.nan), [[0, 0]] * 4])
def test_tag_detection_rejects_bad_corners(corners):
    with pytest.raises(ValueError):
        TagDetection(0.0, "left", 0, corners)

"""Tests for robot/geometry.py."""

import math

import numpy as np
import pytest

from robot.geometry import (
    R_BODY_OPTICAL, camera_mount_transform, invert, make_transform,
    pose_to_transform, rot_x, rot_y, rot_z, to_planar, transform_points,
    wrap_angle,
)


@pytest.mark.parametrize("a, expected", [
    (0.0, 0.0),
    (-0.1, -0.1),
    (math.pi, math.pi),
    (-math.pi, math.pi),
    (3 * math.pi, math.pi),
    (-3 * math.pi, math.pi),
    (2 * math.pi + 0.5, 0.5),
])
def test_wrap_angle(a, expected):
    assert math.isclose(wrap_angle(a), expected, abs_tol=1e-12)


@pytest.mark.parametrize("rot, v_in, v_out", [
    (rot_z, [1, 0, 0], [0, 1, 0]),
    (rot_x, [0, 1, 0], [0, 0, 1]),
    (rot_y, [0, 0, 1], [1, 0, 0]),
])
def test_right_hand_rule(rot, v_in, v_out):
    assert np.allclose(rot(math.pi / 2) @ v_in, v_out)


@pytest.mark.parametrize("rot", [rot_x, rot_y, rot_z])
def test_rotation_is_orthonormal(rot):
    R = rot(0.7)
    assert np.allclose(R @ R.T, np.eye(3))
    assert math.isclose(np.linalg.det(R), 1.0)


def test_pose_moves_point_in_front_of_robot():
    # Robot at (1, 2) facing +y: a point 1 m ahead is at (1, 3).
    T = pose_to_transform(1, 2, 0, yaw=math.pi / 2)
    assert np.allclose(transform_points(T, [1, 0, 0]), [1, 3, 0])


@pytest.mark.parametrize("yaw", [0.0, 0.7, -2.0, math.pi - 1e-9, math.pi])
def test_planar_round_trip(yaw):
    x, y, a = to_planar(pose_to_transform(1.5, -0.5, 0, yaw=yaw))
    assert np.allclose([x, y], [1.5, -0.5])
    assert math.isclose(wrap_angle(a - yaw), 0.0, abs_tol=1e-9)


def test_invert_gives_identity():
    T = pose_to_transform(1, -2, 0.3, roll=0.2, pitch=-0.4, yaw=1.1)
    assert np.allclose(invert(T) @ T, np.eye(4))
    assert np.allclose(T @ invert(T), np.eye(4))


def test_chaining_order():
    # Robot at (1, 2) facing +y, camera 0.5 m forward on the chassis.
    T_world_chassis = pose_to_transform(1, 2, 0, yaw=math.pi / 2)
    T_chassis_cam = pose_to_transform(0.5, 0, 0)
    T_world_cam = T_world_chassis @ T_chassis_cam
    assert np.allclose(T_world_cam[:3, 3], [1, 2.5, 0])


def test_transform_points_matches_matrix():
    T = pose_to_transform(0.5, 1, 2, roll=0.1, pitch=0.2, yaw=0.3)
    pts = np.array([[1, 0, 0], [0, 1, 0], [2, -1, 3]], dtype=float)
    expected = np.array([(T @ np.append(p, 1))[:3] for p in pts])
    assert np.allclose(transform_points(T, pts), expected)


def test_transform_points_single_point_shape():
    assert transform_points(np.eye(4), [1, 2, 3]).shape == (3,)


def test_make_transform():
    T = make_transform(np.eye(3), [1, 2, 3])
    assert np.allclose(T[:3, 3], [1, 2, 3])
    assert np.allclose(T[3], [0, 0, 0, 1])


def test_invert_does_not_mutate():
    T = pose_to_transform(1, 2, 3, yaw=0.5)
    before = T.copy()
    invert(T)
    assert np.array_equal(T, before)


# Camera mount

def chassis_to_cam(mount, p):
    """Express chassis point p in the camera frame of a mount."""
    return transform_points(invert(mount), p)


def test_body_optical_is_rotation():
    assert np.allclose(R_BODY_OPTICAL @ R_BODY_OPTICAL.T, np.eye(3))
    assert math.isclose(np.linalg.det(R_BODY_OPTICAL), 1.0)


def test_straight_ahead_is_on_optical_axis():
    assert np.allclose(chassis_to_cam(camera_mount_transform(0, 0, 0), [1, 0, 0]), [0, 0, 1])


def test_left_appears_left_in_image():
    assert chassis_to_cam(camera_mount_transform(0, 0, 0), [1, 0.2, 0])[0] < 0


def test_up_appears_up_in_image():
    assert chassis_to_cam(camera_mount_transform(0, 0, 0), [1, 0, 0.2])[1] < 0


def test_yaw_negative_looks_right():
    a = math.radians(-30)
    mount = camera_mount_transform(0, 0, 0, yaw=a)
    assert np.allclose(chassis_to_cam(mount, [math.cos(a), math.sin(a), 0]), [0, 0, 1])


def test_pitch_positive_looks_down():
    a = math.radians(10)
    mount = camera_mount_transform(0, 0, 0, pitch=a)
    assert np.allclose(chassis_to_cam(mount, [math.cos(a), 0, -math.sin(a)]), [0, 0, 1])


def test_mount_translation():
    mount = camera_mount_transform(0.15, 0.15, 0.15)
    assert np.allclose(chassis_to_cam(mount, [1.15, 0.15, 0.15]), [0, 0, 1])

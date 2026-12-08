"""Tests for robot/sim/synthetic_camera.py using a simple distortion-free camera."""

import math
from pathlib import Path

import numpy as np
import pytest

from robot.geometry import camera_mount_transform
from robot.sim.synthetic_camera import SyntheticCamera, detect_all
from robot.vision.camera_model import CameraModel
from robot.vision.tag_map import Tag, TagMap

ROOT = Path(__file__).parents[1]
K = np.array([[450.0, 0, 320], [0, 450, 240], [0, 0, 1]])


def simple_camera(dist=np.zeros(5)):
    """Camera at the chassis origin, looking straight ahead, 640x480."""
    return CameraModel("left", K, dist, 640, 480, camera_mount_transform(0, 0, 0))


def one_tag(x=2.0, y=0.0, z=0.0, yaw=math.pi, size=0.16):
    return TagMap([Tag(0, x, y, z, yaw)], size)


def test_tag_straight_ahead_is_centered():
    cam = SyntheticCamera(simple_camera(), one_tag())
    (d,) = cam.detect(0, 0, 0)
    assert np.allclose(d.corners.mean(axis=0), [320, 240])


def test_corner_order_in_image():
    # Corner 0 bottom-left, 1 bottom-right, 2 top-right, 3 top-left (image y points down).
    (d,) = SyntheticCamera(simple_camera(), one_tag()).detect(0, 0, 0)
    c = d.corners
    assert c[0, 0] < c[1, 0] and c[3, 0] < c[2, 0]    # left before right
    assert c[0, 1] > c[3, 1] and c[1, 1] > c[2, 1]    # bottom has larger v


def test_tag_size_in_pixels():
    # 0.16 m at 2 m with fx = 450 -> 36 px edge.
    (d,) = SyntheticCamera(simple_camera(), one_tag()).detect(0, 0, 0)
    assert math.isclose(d.corners[1, 0] - d.corners[0, 0], 36.0, rel_tol=1e-6)


def test_tag_behind_not_seen():
    assert SyntheticCamera(simple_camera(), one_tag()).detect(0, 0, math.pi) == []


def test_tag_back_face_not_seen():
    assert SyntheticCamera(simple_camera(), one_tag(yaw=0.0)).detect(0, 0, 0) == []


def test_tag_outside_fov_not_seen():
    # 2 m ahead and 3 m to the side is far outside a ~70 deg field of view.
    assert SyntheticCamera(simple_camera(), one_tag(y=3.0)).detect(0, 0, 0) == []


def test_tiny_tag_not_seen():
    assert SyntheticCamera(simple_camera(), one_tag(x=100.0)).detect(0, 0, 0) == []


def test_turning_left_moves_tag_right_in_image():
    cam = SyntheticCamera(simple_camera(), one_tag())
    (d,) = cam.detect(0, 0, math.radians(10))
    assert d.corners[:, 0].mean() > 320


def test_noise_is_seeded_and_sized():
    clean = SyntheticCamera(simple_camera(), one_tag()).detect(0, 0, 0)[0].corners
    a = SyntheticCamera(simple_camera(), one_tag(), noise_px=1.0, seed=1).detect(0, 0, 0)[0].corners
    b = SyntheticCamera(simple_camera(), one_tag(), noise_px=1.0, seed=1).detect(0, 0, 0)[0].corners
    assert np.array_equal(a, b)
    assert 0 < np.abs(a - clean).max() < 5


def test_real_calibration_and_layout_see_tags():
    import yaml
    tag_map = TagMap.from_yaml(ROOT / "config/sim/tags_placeholder.yaml")
    mounts = yaml.safe_load((ROOT / "config/sim/camera_mounts.yaml").read_text())
    cams = [SyntheticCamera(CameraModel.from_yaml(c, ROOT / f"config/camera_{c}.yaml", mounts[c]), tag_map)
            for c in ("left", "right")]
    dets = detect_all(cams, 2.0, 2.0, 0.0)
    assert {d.camera_id for d in dets} == {"left", "right"}
    assert all(cams[0].model.in_image(d.corners) for d in dets)

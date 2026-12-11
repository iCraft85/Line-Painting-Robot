"""Tests for robot/vision/tag_localizer.py, using the simulator as ground truth."""

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from robot.geometry import wrap_angle
from robot.interfaces import TagPose
from robot.sim.synthetic_camera import SyntheticCamera, detect_all
from robot.vision.camera_model import CameraModel
from robot.vision.tag_localizer import TagLocalizer
from robot.vision.tag_map import TagMap

ROOT = Path(__file__).parents[1]
POSES = [(2.0, 2.0, 0.0), (1.0, 1.0, math.radians(45)), (3.0, 1.0, math.radians(135)),
         (1.0, 3.0, math.radians(-60)), (2.5, 3.0, math.radians(90)), (2.0, 2.0, math.pi)]


def make_rig(noise_px=0.0, seed=0):
    tag_map = TagMap.from_yaml(ROOT / "config/sim/tags_placeholder.yaml")
    mounts = yaml.safe_load((ROOT / "config/sim/camera_mounts.yaml").read_text())
    models = {c: CameraModel.from_yaml(c, ROOT / f"config/camera_{c}.yaml", mounts[c]) for c in ("left", "right")}
    cams = [SyntheticCamera(m, tag_map, noise_px=noise_px, seed=seed + i) for i, m in enumerate(models.values())]
    return cams, TagLocalizer(models, tag_map)


def pose_error(est, truth):
    x, y, h = truth
    return math.hypot(est[0] - x, est[1] - y), abs(wrap_angle(est[2] - h))


@pytest.mark.parametrize("truth", POSES)
def test_single_tag_exact_without_noise(truth):
    cams, loc = make_rig()
    dets = detect_all(cams, *truth)
    assert dets, "pose sees no tags; pick another test pose"
    # 0.1 mm: OpenCV's 6-DOF refine stops at float precision for distant tags.
    for d in dets:
        pos_err, head_err = pose_error(loc.solve_single(d), truth)
        assert pos_err < 1e-4 and head_err < 1e-4


@pytest.mark.parametrize("truth", POSES)
def test_localize_exact_without_noise(truth):
    cams, loc = make_rig()
    est = loc.localize(detect_all(cams, *truth))
    pos_err, head_err = pose_error((est.x, est.y, est.heading), truth)
    assert pos_err < 1e-6 and head_err < 1e-6


def test_localize_returns_valid_tag_pose():
    cams, loc = make_rig()
    est = loc.localize(detect_all(cams, 2.0, 2.0, 0.0, t=1.5))
    assert isinstance(est, TagPose)
    assert est.t == 1.5
    assert est.num_corners == 4 * len(detect_all(cams, 2.0, 2.0, 0.0))
    assert (np.diag(est.covariance) > 0).all()


def test_no_detections_gives_none():
    _, loc = make_rig()
    assert loc.localize([]) is None


def test_joint_fit_beats_single_tag_with_noise():
    single, joint = [], []
    for trial in range(10):
        cams, loc = make_rig(noise_px=0.5, seed=trial * 10)
        for truth in POSES:
            dets = detect_all(cams, *truth)
            est = loc.localize(dets)
            joint.append(pose_error((est.x, est.y, est.heading), truth)[0])
            single.extend(pose_error(loc.solve_single(d), truth)[0] for d in dets)
    assert np.median(joint) < np.median(single)


def test_covariance_matches_actual_scatter():
    # Predicted sigma should be within a factor of 2 of the measured spread.
    truth = (2.0, 2.0, 0.0)
    xs, sig = [], None
    for trial in range(100):
        cams, loc = make_rig(noise_px=0.5, seed=trial)
        est = loc.localize(detect_all(cams, *truth))
        xs.append([est.x, est.y])
        sig = np.sqrt(np.diag(est.covariance)[:2])
    measured = np.std(np.array(xs), axis=0)
    assert np.all(measured < 2 * sig) and np.all(measured > sig / 2)


def test_predicted_covariance_matches_fit():
    cams, loc = make_rig()
    dets = detect_all(cams, 2.0, 2.0, 0.0)
    est = loc.localize(dets)
    assert np.allclose(loc.predicted_covariance(dets, (2.0, 2.0, 0.0)), est.covariance, rtol=1e-3)

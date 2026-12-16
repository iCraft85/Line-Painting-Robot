"""Localization tests, all in simulation. Run from the repo root: python -m pytest"""

import math
import time

import numpy as np
import pytest

from robot.estimation.localization import Localization, PlanarEKF
from robot.geometry import invert, pose_to_transform, to_planar, wrap_angle
from robot.sim.synthetic_camera import SyntheticCamera, detect_all
from robot.vision.camera import CONFIG_DIR, load_models
from robot.vision.tag_localizer import TagLocalizer
from robot.vision.tag_map import TagMap

TRUTH = TagMap.from_yaml(CONFIG_DIR / "sim" / "tags_placeholder.yaml")
MODELS = load_models(CONFIG_DIR / "sim" / "camera_mounts.yaml")
TRACK_WIDTH = 0.61


def sim_cameras(noise_px, seed=0):
    return [SyntheticCamera(m, TRUTH, noise_px=noise_px, seed=seed + i) for i, m in enumerate(MODELS.values())]


def test_localizer_recovers_pose_on_known_map():
    dets = detect_all(sim_cameras(0.0), 2.0, 1.5, 0.7)
    fix = TagLocalizer(MODELS, TRUTH).localize(dets)
    assert fix is not None
    assert math.hypot(fix.x - 2.0, fix.y - 1.5) < 1e-4
    assert abs(wrap_angle(fix.heading - 0.7)) < 1e-5


def test_survey_maps_tags_relative_to_start():
    start = (1.5, 1.0, 0.3)
    T_start_field = invert(pose_to_transform(start[0], start[1], 0.0, yaw=start[2]))
    cams = sim_cameras(0.3)
    tag_map = TagMap(TRUTH.tag_size)
    for _ in range(30):
        for d in detect_all(cams, *start):
            tag_map.observe(d.tag_id, d.corners, MODELS[d.camera_id], np.eye(4), fit=False)
    assert tag_map.try_add_all()

    for i in tag_map.ids:
        x, y, yaw = to_planar(T_start_field @ TRUTH.transform(i))
        t = tag_map.tags[i]
        assert math.hypot(t.x - x, t.y - y) < 0.03, i
        n_true = (T_start_field @ TRUTH.transform(i))[:3, 2]
        assert abs(wrap_angle(t.yaw - math.atan2(n_true[1], n_true[0]))) < math.radians(3), i


def test_ekf_predict_update_and_gate():
    ekf = PlanarEKF([0, 0, 0], np.eye(3) * 1e-4)
    ekf.predict(1.0, 0.0, np.eye(3) * 1e-4)
    assert ekf.x == pytest.approx([1.0, 0.0, 0.0])
    assert ekf.update([1.01, 0.0, 0.0], np.eye(3) * 1e-4, gate=11.3)
    assert 1.0 < ekf.x[0] < 1.01
    assert not ekf.update([2.0, 0.0, 0.0], np.eye(3) * 1e-4, gate=11.3)   # 1 m jump is an outlier


def test_far_tags_standing_still_do_not_jump():
    """Tags ~3 m away, 1 px corner noise, gyro but no encoders, robot still.

    Far tags are small (~25 px), so each frame scatters by several cm; that is expected.
    What must not happen is a mirror-solution flip, which moves the pose by a meter.
    """
    dt = FakeDrivetrain()
    dt.io.yaw = 0.0   # gyro present, robot not turning
    source = TruthTagSource(start=(0.9, 2.0, -0.2))   # facing the east wall from ~3 m
    source.cams = sim_cameras(1.0, seed=5)
    est = Localization(dt.io, TRACK_WIDTH, source, MODELS, TRUTH.tag_size)
    est.cfg["map_min_edge_px"] = 20
    est.cfg["unsensed_xy_std"], est.cfg["unsensed_heading_std"] = 0.03, 0.002   # like the bench test without encoders
    errors = []
    for _ in range(est.cfg["survey_loops"] + 200):
        est.periodic()
        if est.is_ready():
            p = est.get_pose()
            errors.append(math.hypot(p["x"], p["y"]))
    assert errors
    assert np.mean(errors) < 0.06
    assert max(errors) < 0.20


class FakeIO:
    def __init__(self):
        self.left = self.right = 0.0

    def get_encoder_positions(self):
        return self.left, self.right


class FakeDrivetrain:
    def __init__(self):
        self.io = FakeIO()
        self.track_width = TRACK_WIDTH


class TruthTagSource:
    def __init__(self, start):
        self.cams = sim_cameras(0.3)
        self.T_field_start = pose_to_transform(start[0], start[1], 0.0, yaw=start[2])
        self.pose = (0.0, 0.0, 0.0)   # truth in the start frame

    def poll(self):
        T = self.T_field_start @ pose_to_transform(self.pose[0], self.pose[1], 0.0, yaw=self.pose[2])
        return detect_all(self.cams, *to_planar(T), t=time.monotonic())   # stamped like real frames


def test_drive_with_biased_encoders():
    """Drive a U through the whole field with a 3% right-wheel error and no gyro.

    First leg uses the tags mapped by the startup survey and must stay within 2 cm.
    Later legs use tags mapped mid-run, which inherit the pose error at the time they
    were mapped, so the bounds there are looser.
    """
    dt = FakeDrivetrain()
    source = TruthTagSource(start=(1.5, 1.0, 0.0))
    est = Localization(dt.io, TRACK_WIDTH, source, MODELS, TRUTH.tag_size)
    for _ in range(est.cfg["survey_loops"]):
        est.periodic()
    assert est.is_ready()

    step = 0.01
    legs = [("fwd", 1.5), ("turn", math.pi / 2), ("fwd", 2.0), ("turn", math.pi / 2), ("fwd", 1.5)]
    x = y = th = 0.0
    errors = []
    for kind, amount in legs:
        n = int(round(amount / step)) if kind == "fwd" else int(round(amount / 0.02))
        for _ in range(n):
            d_c, d_th = (step, 0.0) if kind == "fwd" else (0.0, 0.02)
            x += d_c * math.cos(th + d_th / 2)
            y += d_c * math.sin(th + d_th / 2)
            th = wrap_angle(th + d_th)
            dt.io.left += d_c - d_th * TRACK_WIDTH / 2
            dt.io.right += (d_c + d_th * TRACK_WIDTH / 2) * 1.03
            source.pose = (x, y, th)
            est.periodic()
            p = est.get_pose()
            errors.append(math.hypot(p["x"] - x, p["y"] - y))

    assert len(est.tag_map) > 4, "should map tags along the way"
    first_leg = errors[:150]
    assert max(first_leg) < 0.02
    assert np.mean(errors) < 0.03
    assert max(errors) < 0.10

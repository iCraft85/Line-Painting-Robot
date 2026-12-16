"""Measure the camera mounts from tags both cameras see: the left camera's tilt (roll, pitch)
and all six numbers of the right camera's mount (x, y, z, roll, pitch, yaw).

Why the tilt matters: the map assumes tags stand upright and the localizer works on the floor
plane. If a camera is pitched by a few degrees that the config doesn't know about, a tag's
height comes out wrong by (distance x pitch), so sightings from different distances disagree
(the "sightings disagree by N px" message while driving) and fixes jump when you get close.

How: with the robot still, it averages each tag's corners in each camera, then fits the left
camera's roll and pitch, the right camera's mount, and each tag's position and facing, with
every tag held upright, so the corners line up in BOTH images. The left camera's position and
yaw stay as configured (they only shift and turn the whole map, which is harmless).

Usage (robot still on a flat floor; 2-4 tags 0.6-2 m away, each visible in BOTH camera views,
spread out, standing upright; closer tags measure the tilt better):
    python tools/calibrate_mounts.py           # measure and print
    python tools/calibrate_mounts.py --write   # also update both mounts in config/robot.yaml
"""

import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `robot` importable
from robot.geometry import camera_mount_transform, invert, least_squares, transform_points
from robot.vision.camera import CONFIG_DIR, load_models
from robot.vision.tag_map import local_corners, tag_candidates, tag_params, tag_transform

SECONDS = 5.0
KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def median_corners(dets):
    """(tag_id, camera_id) -> median corners (4, 2) over all frames."""
    groups = {}
    for d in dets:
        groups.setdefault((d.tag_id, d.camera_id), []).append(d.corners)
    return {k: np.median(np.array(v), axis=0) for k, v in groups.items()}


def fit_mounts(dets, models, tag_size, left_mount, right_mount):
    """Fit the left camera's roll and pitch, the right camera's mount, and the poses of tags
    seen by both cameras (upright: position and facing only).

    Returns (left mount dict, right mount dict, {tag_id: (rms_left_px, rms_right_px)} before,
    same after), or None.
    """
    corners = median_corners(dets)
    tags = sorted(t for t, c in corners if c == "left" and (t, "right") in corners)
    if not tags:
        return None
    local = local_corners(tag_size)
    left_fixed = [float(left_mount[k]) for k in ("x", "y", "z")]
    left_yaw = float(left_mount["yaw"])

    def left_T(p):   # chassis <- left camera, from the fitted roll and pitch
        return camera_mount_transform(*left_fixed, p[0], p[1], left_yaw)

    def residuals(p, per_tag=False):
        T_cams = (("left", invert(left_T(p))), ("right", invert(camera_mount_transform(*p[2:8]))))
        out = {}
        for k, t in enumerate(tags):
            pts = transform_points(tag_transform(*p[8 + 4 * k: 12 + 4 * k]), local)
            res = []
            for cam, T in T_cams:
                pc = transform_points(T, pts)
                if (pc[:, 2] < 0.05).any():
                    return None
                res.append((models[cam].project(pc) - corners[(t, cam)]).ravel())
            out[t] = res
        if per_tag:
            return {t: tuple(float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, axis=1)))) for r in rs)
                    for t, rs in out.items()}
        return np.concatenate([np.concatenate(rs) for rs in out.values()])

    # Start: configured mounts; each tag from the left camera, picking the mirror solution
    # that best matches the right camera too.
    p0 = [float(left_mount["roll"]), float(left_mount["pitch"])] + [float(right_mount[k]) for k in KEYS]
    T_rc0 = invert(camera_mount_transform(*p0[2:8]))
    T_lc0 = left_T(p0)
    for t in tags:
        best = None
        for T in tag_candidates(corners[(t, "left")], models["left"], tag_size):
            params = tag_params(T_lc0 @ T)
            pc = transform_points(T_rc0 @ tag_transform(*params), local)
            cost = (math.inf if (pc[:, 2] < 0.05).any()
                    else float(np.sum((models["right"].project(pc) - corners[(t, "right")]) ** 2)))
            if best is None or cost < best[0]:
                best = (cost, list(params))
        if best is None:
            return None
        p0 += best[1]
    p0 = np.array(p0, dtype=float)
    before = residuals(p0, per_tag=True)
    p, r, J = least_squares(residuals, p0, max_iters=100)
    if r is None:
        return None
    after = residuals(p, per_tag=True)
    left = dict(left_mount, roll=float(p[0]), pitch=float(p[1]))
    return left, dict(zip(KEYS, (float(v) for v in p[2:8]))), before, after


def write_mount(path, section, mount, keys):
    """Replace the given values under `section`, keeping the rest of the file as is."""
    text = Path(path).read_text()
    head, sep, tail = text.partition(section + ":")
    for key in keys:
        value = mount[key]
        note = f"{math.degrees(value):+.2f} deg" if key in ("roll", "pitch", "yaw") else f"{value * 100:.1f} cm"
        tail = re.sub(rf"(\n\s+{key}:\s*)[^\n]*",
                      lambda m: f"{m.group(1)}{value:.4f}     # {note}, measured by calibrate_mounts.py",
                      tail, count=1)
    Path(path).write_text(head + sep + tail)


def main():
    from robot.vision.tag_detector import TagDetector

    models = load_models(CONFIG_DIR / "robot.yaml")
    cfg = yaml.safe_load((CONFIG_DIR / "robot.yaml").read_text())
    left_mount, mount = cfg["left_camera_mount"], cfg["right_camera_mount"]
    tag_size = float(yaml.safe_load((CONFIG_DIR / "tags.yaml").read_text())["tag_size"])
    print("opening cameras...", flush=True)
    detector = TagDetector()
    print(f"hold still: collecting for {SECONDS:.0f} s", flush=True)
    dets, end = [], time.monotonic() + SECONDS
    try:
        while time.monotonic() < end:
            dets += detector.poll()
            time.sleep(0.02)
    finally:
        detector.close()

    result = fit_mounts(dets, models, tag_size, left_mount, mount)
    if result is None:
        seen = sorted({(d.tag_id, d.camera_id) for d in dets})
        raise SystemExit(f"no tag was seen by both cameras (seen: {seen}). Move tags so both views show them.")
    new_left, new, before, after = result
    print("\ncorner error per tag (left camera / right camera), before -> after:")
    for t in before:
        print(f"  tag {t}: {before[t][0]:.1f} / {before[t][1]:.1f} px  ->  {after[t][0]:.1f} / {after[t][1]:.1f} px")
    print("\nleft camera tilt:")
    for k in ("roll", "pitch"):
        print(f"  {k:5s}  {math.degrees(left_mount[k]):+7.2f} -> {math.degrees(new_left[k]):+7.2f} deg")
    print("\nright camera mount:")
    for k in KEYS:
        if k in ("roll", "pitch", "yaw"):
            print(f"  {k:5s}  {math.degrees(mount[k]):+7.2f} -> {math.degrees(new[k]):+7.2f} deg")
        else:
            print(f"  {k:5s}  {mount[k] * 100:+7.1f} -> {new[k] * 100:+7.1f} cm")
    if len(before) == 1:
        print("warning: only one tag seen by both cameras; use 2-4 for a reliable result")
    if max(max(v) for v in after.values()) > 2.0:
        print("warning: corners still miss by over 2 px; check the tags stand upright and flat and the robot was still")
    if "--write" in sys.argv:
        write_mount(CONFIG_DIR / "robot.yaml", "left_camera_mount", new_left, ("roll", "pitch"))
        write_mount(CONFIG_DIR / "robot.yaml", "right_camera_mount", new, KEYS)
        print("\nwrote config/robot.yaml. Copy both camera mounts into config/robot.yaml on the laptop")
        print("too, or the next deploy will overwrite them.")
    else:
        print("\nrun with --write to save it")


if __name__ == "__main__":
    main()

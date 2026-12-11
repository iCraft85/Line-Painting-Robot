"""Interactive viewer: top-down field plus both simulated camera images, driven by sliders.

Run from the repo root:
    python -m robot.sim.viewer
    python -m robot.sim.viewer --save sim.png --x 1 --y 1 --heading 45
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Polygon
from matplotlib.widgets import Slider

from robot.geometry import pose_to_transform, transform_points, wrap_angle
from robot.sim.synthetic_camera import SyntheticCamera
from robot.vision.camera_model import CameraModel
from robot.vision.tag_localizer import TagLocalizer
from robot.vision.tag_map import TagMap

ROOT = Path(__file__).parents[2]
FIELD = 4.0                       # m
ROBOT_HALF = (0.20, 0.17)         # placeholder footprint half-length, half-width (m)
CONE_LENGTH = 1.5                 # drawn field-of-view length (m)
COLORS = {"left": "tab:blue", "right": "tab:orange", "both": "tab:green", None: "0.6"}


def load_cameras(noise_px=0.0):
    tag_map = TagMap.from_yaml(ROOT / "config/sim/tags_placeholder.yaml")
    mounts = yaml.safe_load((ROOT / "config/sim/camera_mounts.yaml").read_text())
    cams = {c: SyntheticCamera(CameraModel.from_yaml(c, ROOT / f"config/camera_{c}.yaml", mounts[c]),
                               tag_map, noise_px=noise_px)
            for c in ("left", "right")}
    return tag_map, cams


def fov_cone(cam, x, y, heading):
    """Triangle (3, 2) showing the camera's horizontal field of view from above."""
    T = cam.T_world_cam(x, y, heading)
    K, w = cam.model.K, cam.model.width
    origin = T[:3, 3]
    pts = [origin[:2]]
    for u in (0, w):
        ray_cam = np.array([(u - K[0, 2]) / K[0, 0], 0.0, 1.0])
        ray = T[:3, :3] @ ray_cam
        ray_xy = ray[:2] / np.linalg.norm(ray[:2])
        pts.append(origin[:2] + CONE_LENGTH * ray_xy)
    return np.array(pts)


def robot_outline(x, y, heading):
    hl, hw = ROBOT_HALF
    body = transform_points(pose_to_transform(x, y, 0, yaw=heading),
                            [[hl, hw, 0], [hl, -hw, 0], [-hl, -hw, 0], [-hl, hw, 0]])
    return body[:, :2]


def draw_estimate(ax, est, x, y, heading):
    """Dashed outline at the estimated pose plus an error readout."""
    if est is None:
        ax.text(0.02, 0.98, "no tags seen: no estimate", transform=ax.transAxes, va="top",
                fontsize=9, bbox=dict(fc="white", ec="0.7"))
        return
    ax.add_patch(Polygon(robot_outline(est.x, est.y, est.heading), fill=False, ec="tab:purple", lw=1.5, ls="--"))
    ax.arrow(est.x, est.y, 0.3 * math.cos(est.heading), 0.3 * math.sin(est.heading),
             width=0.008, color="tab:purple", length_includes_head=True)
    pos_err = math.hypot(est.x - x, est.y - y) * 100
    head_err = math.degrees(wrap_angle(est.heading - heading))
    sx, sy, sh = np.sqrt(np.diag(est.covariance))
    text = (f"estimate (dashed): error {pos_err:.2f} cm, {head_err:+.2f} deg\n"
            f"predicted 1-sigma: x {sx * 100:.2f} cm, y {sy * 100:.2f} cm, {math.degrees(sh):.2f} deg\n"
            f"{len(est.tag_ids)} tags, {est.num_corners} corners, reproj {est.reprojection_error:.2f} px")
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", fontsize=8, family="monospace",
            bbox=dict(fc="white", ec="0.7", alpha=0.9))


def draw_top(ax, tag_map, cams, dets, x, y, heading):
    ax.clear()
    ax.add_patch(Polygon([[0, 0], [FIELD, 0], [FIELD, FIELD], [0, FIELD]],
                         fill=False, ec="0.3", lw=1))

    seen = {}
    for d in dets:
        seen[d.tag_id] = "both" if seen.get(d.tag_id, d.camera_id) != d.camera_id else d.camera_id

    for i in tag_map.ids:
        c, n, r = tag_map.center(i), tag_map.normal(i), tag_map.right(i)
        half = r * tag_map.tag_size / 2
        color = COLORS[seen.get(i)]
        ax.plot([c[0] - half[0], c[0] + half[0]], [c[1] - half[1], c[1] + half[1]], color=color, lw=4)
        ax.plot([c[0], c[0] + 0.12 * n[0]], [c[1], c[1] + 0.12 * n[1]], color=color, lw=1)
        ax.text(c[0] - 0.22 * n[0], c[1] - 0.22 * n[1], str(i), ha="center", va="center", fontsize=8)

    for cam_id, cam in cams.items():
        ax.add_patch(Polygon(fov_cone(cam, x, y, heading), alpha=0.15, color=COLORS[cam_id], lw=0))

    ax.add_patch(Polygon(robot_outline(x, y, heading), fc="0.85", ec="0.2", lw=1))
    ax.arrow(x, y, 0.3 * math.cos(heading), 0.3 * math.sin(heading),
             width=0.015, color="tab:red", length_includes_head=True)
    for cam_id, cam in cams.items():
        o = cam.T_world_cam(x, y, heading)[:3, 3]
        ax.plot(o[0], o[1], "s", color=COLORS[cam_id], ms=5)

    ax.set_xlim(-0.5, FIELD + 0.5)
    ax.set_ylim(-0.5, FIELD + 1.1)         # headroom for the estimate readout
    ax.set_aspect("equal")
    ax.set_xlabel("world x (m)")
    ax.set_ylabel("world y (m)")
    ax.set_title("Top-down: blue = left cam, orange = right cam, green = both")
    ax.grid(alpha=0.3)


def draw_image(ax, cam, dets):
    ax.clear()
    w, h = cam.model.width, cam.model.height
    ax.add_patch(Polygon([[0, 0], [w, 0], [w, h], [0, h]], fill=False, ec="0.3"))
    color = COLORS[cam.model.camera_id]
    for d in dets:
        ax.add_patch(Polygon(d.corners, fc=color, ec="k", alpha=0.5, lw=1))
        ax.plot(*d.corners[0], "o", color="gold", ms=4, mec="k")
        cu, cv = d.corners.mean(axis=0)
        ax.text(cu, cv, str(d.tag_id), ha="center", va="center", fontsize=9)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)              # image y points down
    ax.set_aspect("equal")
    ax.set_title(f"{cam.model.camera_id} camera: {len(dets)} tags (dot = corner 0)", fontsize=10)
    ax.tick_params(labelsize=7)


def build(x=2.0, y=2.0, heading_deg=0.0, noise_px=0.0, interactive=True):
    tag_map, cams = load_cameras(noise_px)
    localizer = TagLocalizer({c: cam.model for c, cam in cams.items()}, tag_map,
                             pixel_sigma=max(noise_px, 0.1))

    fig = plt.figure(figsize=(13, 7))
    ax_top = fig.add_axes([0.05, 0.25, 0.48, 0.70])
    ax_cam = {"left": fig.add_axes([0.58, 0.58, 0.40, 0.36]),
              "right": fig.add_axes([0.58, 0.12, 0.40, 0.36])}

    sliders = {}
    if interactive:
        specs = [("x", "x (m)", 0.0, FIELD, x), ("y", "y (m)", 0.0, FIELD, y),
                 ("heading", "heading (deg)", -180, 180, heading_deg), ("noise", "noise (px)", 0.0, 3.0, noise_px)]
        for k, (key, label, lo, hi, v) in enumerate(specs):
            sax = fig.add_axes([0.10, 0.15 - 0.04 * k, 0.38, 0.025])
            sliders[key] = Slider(sax, label, lo, hi, valinit=v)

    def update(_=None):
        sx = sliders["x"].val if sliders else x
        sy = sliders["y"].val if sliders else y
        sh = math.radians(sliders["heading"].val if sliders else heading_deg)
        noise = sliders["noise"].val if sliders else noise_px
        for cam in cams.values():
            cam.noise_px = noise
        localizer.pixel_sigma = max(noise, 0.1)
        dets = {c: cam.detect(sx, sy, sh) for c, cam in cams.items()}
        all_dets = dets["left"] + dets["right"]
        draw_top(ax_top, tag_map, cams, all_dets, sx, sy, sh)
        draw_estimate(ax_top, localizer.localize(all_dets), sx, sy, sh)
        for c, cam in cams.items():
            draw_image(ax_cam[c], cam, dets[c])
        fig.canvas.draw_idle()

    for s in sliders.values():
        s.on_changed(update)
    update()
    fig._sliders = sliders        # keep widgets alive
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--x", type=float, default=2.0)
    p.add_argument("--y", type=float, default=2.0)
    p.add_argument("--heading", type=float, default=0.0, help="degrees")
    p.add_argument("--noise", type=float, default=0.0, help="pixel noise sigma")
    p.add_argument("--save", help="write a PNG instead of opening a window")
    a = p.parse_args()

    if a.save:
        fig = build(a.x, a.y, a.heading, a.noise, interactive=False)
        fig.savefig(a.save, dpi=110)
    else:
        build(a.x, a.y, a.heading, a.noise)
        plt.show()


if __name__ == "__main__":
    main()

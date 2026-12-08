"""Accuracy map: predicted tag-only localization error across the field.

For each grid point and heading, simulates noise-free detections and computes
the covariance the joint fit would report for a given pixel noise. The plotted
value is the 95% position error radius: 2.45 x sqrt(largest xy eigenvalue).
The white contour marks the 2 cm spec.

Run from the repo root:
    python -m robot.sim.accuracy_map
    python -m robot.sim.accuracy_map --noise 0.3 --step 0.1 --save accuracy.png
"""

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np

from robot.sim.synthetic_camera import detect_all
from robot.sim.viewer import FIELD, load_cameras
from robot.vision.tag_localizer import TagLocalizer

R95 = 2.45            # 95% radius multiplier for a 2D Gaussian
SPEC_CM = 2.0


def error_radius_cm(localizer, cams, x, y, heading):
    """95% position error radius (cm) at a pose, or NaN if no tags are seen."""
    dets = detect_all(cams, x, y, heading)
    cov = localizer.predicted_covariance(dets, (x, y, heading))
    if cov is None:
        return math.nan
    return R95 * math.sqrt(np.linalg.eigvalsh(cov[:2, :2]).max()) * 100


def compute(noise_px, step, headings_deg):
    tag_map, cams = load_cameras(0.0)
    localizer = TagLocalizer({c: cam.model for c, cam in cams.items()}, tag_map, pixel_sigma=noise_px)
    xs = np.arange(step / 2, FIELD, step)
    grids = {}
    for h in headings_deg:
        grid = np.array([[error_radius_cm(localizer, list(cams.values()), x, y, math.radians(h))
                          for x in xs] for y in xs])
        grids[h] = grid
    return xs, grids, tag_map


def plot(xs, grids, tag_map, noise_px):
    worst = np.fmax.reduce(list(grids.values()))
    any_blind = np.any([np.isnan(g) for g in grids.values()], axis=0)
    worst[any_blind] = np.nan
    panels = [(f"heading {h} deg", g) for h, g in list(grids.items())[:2]] + [("worst over all headings", worst)]

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5), constrained_layout=True)
    vmax = max(3 * SPEC_CM, np.nanpercentile(worst, 95))
    extent = [xs[0] - (xs[1] - xs[0]) / 2, xs[-1] + (xs[1] - xs[0]) / 2] * 2
    for ax, (title, g) in zip(axes, panels):
        im = ax.imshow(g, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=vmax)
        ax.contour(xs, xs, g, levels=[SPEC_CM], colors="white", linewidths=1.5)
        for i in tag_map.ids:
            c = tag_map.center(i)
            ax.plot(c[0], c[1], "s", color="tab:red", ms=4)
        within = np.nanmean(g <= SPEC_CM) * 100 if np.isfinite(g).any() else 0
        blind = np.isnan(g).mean() * 100
        ax.set_title(f"{title}\n{within:.0f}% within {SPEC_CM:.0f} cm, {blind:.0f}% sees no tags", fontsize=10)
        ax.set_xlim(-0.2, FIELD + 0.2)
        ax.set_ylim(-0.2, FIELD + 0.2)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    fig.colorbar(im, ax=axes, shrink=0.8,
                 label=f"95% position error radius (cm), {noise_px} px noise; white = {SPEC_CM:.0f} cm")
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--noise", type=float, default=0.5, help="corner noise sigma (px)")
    p.add_argument("--step", type=float, default=0.2, help="grid spacing (m)")
    p.add_argument("--save", help="write a PNG instead of opening a window")
    a = p.parse_args()

    headings = [0, 45, 90, 135, 180, -135, -90, -45]
    xs, grids, tag_map = compute(a.noise, a.step, headings)
    fig = plot(xs, grids, tag_map, a.noise)
    if a.save:
        fig.savefig(a.save, dpi=110)
    else:
        plt.show()


if __name__ == "__main__":
    main()

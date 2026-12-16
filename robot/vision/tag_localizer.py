"""Tag localizer: tag corner detections -> absolute chassis pose.

Two solvers:
    solve_single: one tag in one camera via IPPE. Returns both mirror solutions,
        since a small or far tag fits two poses almost equally well.
    localize: every corner of every tag in both cameras, fit jointly over the
        planar pose (x, y, heading) by minimizing pixel reprojection error.
        Starts from the single-tag solutions. If the two best fits are about as
        good (one far tag), picks the one closer to the prior (the EKF prediction).

Frame chain (see robot/geometry.py for naming):
    T_world_chassis = T_world_cam @ T_cam_chassis
"""

import math
from dataclasses import dataclass

import numpy as np

from robot.geometry import invert, least_squares, pose_to_transform, to_planar, transform_points, wrap_angle
from robot.vision.tag_map import tag_candidates

MIN_DEPTH = 1e-3     # m; candidate poses that put a tag behind a camera are rejected
AMBIGUITY = 2.0      # second-best fit within this factor of the best cost counts as ambiguous


@dataclass(frozen=True, eq=False)
class TagDetection:
    """One tag in one camera image.

    corners: raw (distorted) pixels, shape (4, 2), pupil-apriltags order.
    t: capture time on time.monotonic().
    """

    t: float
    camera_id: str
    tag_id: int
    corners: np.ndarray


@dataclass(frozen=True, eq=False)
class TagPose:
    """Chassis pose (world frame) from the tags seen, with its 3x3 covariance over (x, y, heading)."""

    t: float
    x: float
    y: float
    heading: float
    covariance: np.ndarray
    tag_ids: tuple
    num_corners: int
    reprojection_error: float   # RMS, px


class TagLocalizer:
    """Computes the chassis pose from tag detections in one or both cameras."""

    def __init__(self, cameras, tag_map, pixel_sigma=0.5, max_iters=30):
        """
        Args:
            cameras: dict of camera_id -> CameraModel.
            tag_map: TagMap with world tag poses.
            pixel_sigma: Expected corner noise (px), used to scale the covariance.
            max_iters: Iteration limit for the joint fit.
        """
        self.cameras = cameras
        self.tag_map = tag_map
        self.pixel_sigma = pixel_sigma
        self.max_iters = max_iters
        self._T_cam_chassis = {c: invert(m.T_chassis_cam) for c, m in cameras.items()}

    # Stage A: single tag

    def solve_single(self, det):
        """Candidate (x, y, heading) arrays from one detection of a mapped tag, best fit first."""
        T_cam_chassis = self._T_cam_chassis[det.camera_id]
        return [np.array(to_planar(self.tag_map.transform(det.tag_id) @ invert(T) @ T_cam_chassis))
                for T in tag_candidates(det.corners, self.cameras[det.camera_id], self.tag_map.tag_size)]

    # Stage B: all tags, both cameras

    def localize(self, detections, t=None, prior=None):
        """TagPose from all detections of mapped tags, or None if nothing usable was seen.

        prior: expected (x, y, heading), used only to choose between two equally good fits.
        """
        detections = [d for d in detections if d.tag_id in self.tag_map]
        if not detections:
            return None
        groups = self._group(detections)
        fun = lambda pose: self._residuals(pose, groups)

        # Rank every single-tag solution by how well it explains all corners.
        starts = []
        if prior is not None:   # the current estimate is usually the closest start
            r = fun(np.asarray(prior, dtype=float))
            if r is not None:
                starts.append((r @ r, np.asarray(prior, dtype=float)))
        for det in detections:
            for guess in self.solve_single(det):
                r = fun(guess)
                if r is not None:
                    starts.append((r @ r, guess))
        starts.sort(key=lambda s: s[0])

        # Refine starts until two different poses are found (the mirror pair, if there is one).
        # A mirror pose only fits one flat tag seen by one camera; with more than that, the best
        # start's fit is enough (and saves most of the time on the Pi).
        wanted = 2 if len(detections) == 1 else 1
        fits = []
        for _, guess in starts[:6]:
            if len(fits) == wanted:
                break
            if any(_same_pose(guess, f[1]) for f in fits):
                continue
            pose, r, J = least_squares(fun, guess, self.max_iters)
            if J is None or not (np.isfinite(r).all() and np.isfinite(J).all()):
                continue
            if any(_same_pose(pose, f[1]) for f in fits):
                continue
            fits.append((r @ r, pose, r, J))
        if not fits:
            return None
        fits.sort(key=lambda f: f[0])
        cost, pose, r, J = fits[0]
        if prior is not None and len(fits) == 2 and fits[1][0] < AMBIGUITY * fits[0][0]:
            cost, pose, r, J = min(fits, key=lambda f: _pose_distance(f[1], prior))

        cov = self.pixel_sigma ** 2 * np.linalg.pinv(J.T @ J)
        cov = (cov + cov.T) / 2
        per_corner = np.linalg.norm(r.reshape(-1, 2), axis=1)
        return TagPose(
            t=detections[0].t if t is None else t,
            x=float(pose[0]),
            y=float(pose[1]),
            heading=wrap_angle(float(pose[2])),
            covariance=cov,
            tag_ids=tuple(sorted({d.tag_id for d in detections})),
            num_corners=4 * len(detections),
            reprojection_error=float(np.sqrt(np.mean(per_corner ** 2))),
        )

    def _group(self, detections):
        """camera_id -> (world corners (N, 3), pixels (N, 2)) stacked over that camera's tags."""
        groups = {}
        for cam_id in self.cameras:
            dets = [d for d in detections if d.camera_id == cam_id]
            if dets:
                obj = np.vstack([self.tag_map.corners(d.tag_id) for d in dets])
                img = np.vstack([d.corners for d in dets])
                groups[cam_id] = (obj, img)
        return groups

    def _residuals(self, pose, groups):
        """Predicted minus measured pixels for a candidate pose, flattened. None if invalid."""
        T_chassis_world = invert(pose_to_transform(pose[0], pose[1], 0.0, yaw=pose[2]))
        res = []
        for cam_id, (obj, img) in groups.items():
            pts_cam = transform_points(self._T_cam_chassis[cam_id] @ T_chassis_world, obj)
            if (pts_cam[:, 2] < MIN_DEPTH).any():
                return None
            res.append((self.cameras[cam_id].project(pts_cam) - img).ravel())
        return np.concatenate(res)


def _pose_distance(a, b):
    """Planar pose difference, with 1 rad of heading counted as 1 m."""
    return math.hypot(a[0] - b[0], a[1] - b[1]) + abs(wrap_angle(a[2] - b[2]))


def _same_pose(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1]) < 0.05 and abs(wrap_angle(a[2] - b[2])) < math.radians(2)

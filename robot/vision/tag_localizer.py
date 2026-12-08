"""Tag localizer: tag corner detections -> absolute chassis pose.

Two solvers:
    solve_single: one tag in one camera via cv2.solvePnP. Fast but noisy,
        mainly in heading and range.
    localize: every corner of every tag in both cameras, fit jointly over the
        planar pose (x, y, heading) by minimizing pixel reprojection error.
        Uses the best single-tag solution as the starting guess.

Frame chain (see robot/geometry.py for naming):
    T_world_chassis = T_world_cam @ T_cam_chassis
"""

import math

import cv2
import numpy as np

from robot.geometry import invert, make_transform, pose_to_transform, to_planar, transform_points, wrap_angle
from robot.interfaces import TagPose

MIN_DEPTH = 1e-3     # m; candidate poses that put a tag behind a camera are rejected
REFINE_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-12)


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
        """(x, y, heading) array from one detection, or None if solvePnP fails."""
        model = self.cameras[det.camera_id]
        obj = self.tag_map.corners(det.tag_id)
        img = det.corners.astype(np.float64)
        # IPPE is the closed-form solver for a flat square; it works on undistorted
        # points, which OpenCV only approximates, so polish with an LM step on raw pixels.
        ok, rvec, tvec = cv2.solvePnP(obj, img, model.K, model.dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, model.K, model.dist, rvec, tvec, REFINE_CRITERIA)
        R, _ = cv2.Rodrigues(rvec)
        T_cam_world = make_transform(R, tvec.ravel())
        T_world_chassis = invert(T_cam_world) @ self._T_cam_chassis[det.camera_id]
        return np.array(to_planar(T_world_chassis))

    # Stage B: all tags, both cameras

    def localize(self, detections, t=None):
        """TagPose from all detections, or None if nothing usable was seen."""
        if not detections:
            return None
        groups = self._group(detections)

        # Start from whichever single-tag solution best explains every corner.
        start, start_cost = None, math.inf
        for det in detections:
            guess = self.solve_single(det)
            if guess is None:
                continue
            r = self._residuals(guess, groups)
            if r is not None and r @ r < start_cost:
                start, start_cost = guess, r @ r
        if start is None:
            return None

        pose, r, J = self._refine(start, groups)
        if J is None:
            return None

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

    def predicted_covariance(self, detections, pose):
        """3x3 covariance the joint fit would report at a known pose. None if unusable.

        Used by the accuracy map: it needs only noise-free detections and the true pose.
        """
        if not detections:
            return None
        groups = self._group(detections)
        pose = np.asarray(pose, dtype=float)
        r = self._residuals(pose, groups)
        J = None if r is None else self._jacobian(pose, groups, r)
        if J is None:
            return None
        cov = self.pixel_sigma ** 2 * np.linalg.pinv(J.T @ J)
        return (cov + cov.T) / 2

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

    def _jacobian(self, pose, groups, r0, eps=1e-6):
        """d(residuals)/d(x, y, heading) by forward differences."""
        J = np.empty((r0.size, 3))
        for k in range(3):
            step = np.zeros(3)
            step[k] = eps
            rk = self._residuals(pose + step, groups)
            if rk is None:
                return None
            J[:, k] = (rk - r0) / eps
        return J

    def _refine(self, pose, groups):
        """Levenberg-Marquardt over (x, y, heading). Returns pose, residuals, Jacobian."""
        pose = np.asarray(pose, dtype=float)
        r = self._residuals(pose, groups)
        cost = r @ r
        lam = 1e-3
        for _ in range(self.max_iters):
            J = self._jacobian(pose, groups, r)
            if J is None:
                return pose, r, None
            A, g = J.T @ J, J.T @ r
            improved = False
            while lam < 1e8:
                step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
                cand = pose + step
                rc = self._residuals(cand, groups)
                if rc is not None and rc @ rc < cost:
                    pose, r, cost = cand, rc, rc @ rc
                    lam = max(lam / 10, 1e-12)
                    improved = True
                    break
                lam *= 10
            if not improved or np.abs(step).max() < 1e-10:
                break
        return pose, r, self._jacobian(pose, groups, r)

"""Synthetic cameras: robot pose in, noisy tag corner pixels out.

For each camera and tag the pipeline is:
    1. World corners -> camera frame (T_cam_world).
    2. Drop tags behind the camera or seen from the back.
    3. Drop tags outside the image, checked without distortion first because
       the distortion polynomial folds far off-image points back inside.
    4. Project with distortion (raw pixels, like the real camera).
    5. Drop tags too small for the detector, then add pixel noise.
"""

import time

import numpy as np

from robot.geometry import invert, pose_to_transform, to_planar, transform_points
from robot.vision.tag_localizer import TagDetection


class SyntheticCamera:
    """Simulates what one camera's tag detector would report."""

    def __init__(self, model, tag_map, noise_px=0.0, min_edge_px=10.0, min_depth=0.05, seed=0):
        self.model = model
        self.tag_map = tag_map
        self.noise_px = noise_px
        self.min_edge_px = min_edge_px
        self.min_depth = min_depth
        self.rng = np.random.default_rng(seed)

    def T_world_cam(self, x, y, heading):
        """Camera optical frame in world frame for a robot pose."""
        return pose_to_transform(x, y, 0.0, yaw=heading) @ self.model.T_chassis_cam

    def detect(self, x, y, heading, t=0.0):
        """Tag detections this camera would report with the robot at (x, y, heading)."""
        T_cam_world = invert(self.T_world_cam(x, y, heading))
        R_cam_world = T_cam_world[:3, :3]
        detections = []

        for tag_id in self.tag_map.ids:
            corners_cam = transform_points(T_cam_world, self.tag_map.corners(tag_id))

            if (corners_cam[:, 2] < self.min_depth).any():
                continue                                    # behind or too close

            center_cam = corners_cam.mean(axis=0)
            normal_cam = R_cam_world @ self.tag_map.normal(tag_id)
            if normal_cam @ center_cam >= 0:
                continue                                    # seen from the back

            if not self.model.in_image(self.model.project_pinhole(corners_cam)):
                continue                                    # outside field of view

            px = self.model.project(corners_cam)
            if not self.model.in_image(px):
                continue

            edges = np.linalg.norm(px - np.roll(px, -1, axis=0), axis=1)
            if edges.min() < self.min_edge_px:
                continue                                    # too small to detect

            if self.noise_px > 0:
                px = px + self.rng.normal(0.0, self.noise_px, px.shape)

            detections.append(TagDetection(t, self.model.camera_id, tag_id, px))

        return detections


def detect_all(cameras, x, y, heading, t=0.0):
    """Detections from every camera, concatenated."""
    return [d for cam in cameras for d in cam.detect(x, y, heading, t)]


class SimTagSource:
    """Stands in for TagDetector in simulation.

    pose() returns the true (x, y, heading) in the frame where the robot started.
    start = (x, y, heading) places that frame in the sim field.
    """

    def __init__(self, cameras, pose, start=(1.0, 1.0, 0.8)):
        self.cameras = cameras
        self.pose = pose
        self.T_field_start = pose_to_transform(start[0], start[1], 0.0, yaw=start[2])

    def poll(self):
        x, y, heading = self.pose()
        T = self.T_field_start @ pose_to_transform(x, y, 0.0, yaw=heading)
        return detect_all(self.cameras, *to_planar(T), t=time.monotonic())

    def close(self):
        pass

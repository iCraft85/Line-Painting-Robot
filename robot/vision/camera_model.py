"""Camera model: intrinsics, distortion, image size and mount pose for one camera."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from robot.geometry import camera_mount_transform

MOUNT_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


@dataclass(frozen=True, eq=False)
class CameraModel:
    """Everything needed to project points for one camera.

    Attributes:
        camera_id: "left" or "right".
        K: 3x3 camera matrix (px).
        dist: Distortion coefficients (k1, k2, p1, p2, k3).
        width, height: Image size (px).
        T_chassis_cam: Camera optical frame in chassis frame, 4x4.
    """

    camera_id: str
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    T_chassis_cam: np.ndarray

    @classmethod
    def from_yaml(cls, camera_id, intrinsics_path, mount):
        """Build from a calibrated camera YAML and a mount dict (x, y, z, roll, pitch, yaw)."""
        calib = yaml.safe_load(Path(intrinsics_path).read_text())
        width, height = calib["resolution"]
        T = camera_mount_transform(*(float(mount[k]) for k in MOUNT_KEYS))
        return cls(camera_id, np.array(calib["camera_matrix"], dtype=float),
                   np.array(calib["distortion"], dtype=float), int(width), int(height), T)

    def project_pinhole(self, pts_cam):
        """Project camera-frame points (N, 3) to pixels (N, 2), ignoring distortion."""
        uv = pts_cam[:, :2] / pts_cam[:, 2:3]
        return uv @ self.K[:2, :2].T + self.K[:2, 2]

    def project(self, pts_cam):
        """Project camera-frame points (N, 3) to raw (distorted) pixels (N, 2)."""
        zero = np.zeros(3)
        px, _ = cv2.projectPoints(pts_cam.astype(np.float64), zero, zero, self.K, self.dist)
        return px.reshape(-1, 2)

    def in_image(self, px):
        """True if every pixel (N, 2) lies inside the image."""
        u, v = px[:, 0], px[:, 1]
        return bool(((u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)).all())

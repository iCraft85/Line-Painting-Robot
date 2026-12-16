"""Front cameras: live capture (Camera) and the calibration + mount model (CameraModel).

Camera opens one camera, reads frames in a background thread, and hands out
the newest frame as a CameraFrame.

Settings come from config/camera_<id>.yaml:
    device.linux    USB port path on the Pi (stays the same across reboots)
    device.windows  DirectShow index on the laptop
    fps, fourcc     Stream format; must match the resolution used for calibration
    controls        v4l2 controls applied on Linux (manual exposure, gain)
    dshow_exposure  Exposure used on Windows
"""

import platform
import subprocess
import threading
import time
from pathlib import Path

from dataclasses import dataclass

import cv2
import numpy as np
import yaml

from robot.geometry import camera_mount_transform

ON_WINDOWS = platform.system() == "Windows"
CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
MOUNT_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


@dataclass(frozen=True, eq=False)
class CameraFrame:
    """One raw (not undistorted) grayscale image. t is capture time on time.monotonic()."""

    t: float
    camera_id: str
    image: np.ndarray


@dataclass(frozen=True, eq=False)
class CameraModel:
    """Intrinsics, distortion, image size and mount pose for one camera.

    T_chassis_cam is the camera optical frame (OpenCV: x right, y down, z out of the lens)
    in the chassis frame.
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
        missing = [k for k in MOUNT_KEYS if mount.get(k) is None]
        if missing:
            raise ValueError(f"{camera_id} camera mount is missing {missing}")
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


def load_models(mounts_path):
    """{"left": CameraModel, "right": CameraModel} from config/camera_*.yaml plus a mounts file.

    The mounts file is config/robot.yaml (keys left_camera_mount, right_camera_mount)
    or config/sim/camera_mounts.yaml (keys left, right).
    """
    mounts = yaml.safe_load(Path(mounts_path).read_text())
    return {c: CameraModel.from_yaml(c, CONFIG_DIR / f"camera_{c}.yaml",
                                     mounts.get(f"{c}_camera_mount") or mounts[c])
            for c in ("left", "right")}


class Camera:
    """One live camera.

    Usage:
        cam = Camera("left")
        frame = cam.wait_new()   # CameraFrame, or None on timeout
        cam.close()
    """

    def __init__(self, camera_id, config_path=None):
        self.camera_id = camera_id
        path = Path(config_path) if config_path else CONFIG_DIR / f"camera_{camera_id}.yaml"
        self.config = yaml.safe_load(path.read_text())
        self.cap = _open(self.config)

        self._lock = threading.Lock()
        self._frame = None
        self._count = 0
        self._last_returned = 0
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        # Runs forever in the background. Keeping only the newest frame means
        # callers never process a stale image that sat in a queue.
        while self._running:
            ok, img = self.cap.read()
            t = time.monotonic()  # read() returns as soon as the frame arrives
            if not ok:
                time.sleep(0.01)
                continue
            gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            with self._lock:
                self._frame = CameraFrame(t, self.camera_id, gray)
                self._count += 1

    def set_exposure(self, value):
        """Change exposure while running (Pi only): v4l2 units of 100 us. Returns an error message,
        or None. Not saved: put it in the camera YAML to keep it."""
        if ON_WINDOWS:   # DirectShow uses a different scale (log2 seconds), and isn't thread safe
            return "the exposure sliders only work on the Pi; on Windows set dshow_exposure in the camera YAML"
        return _apply_v4l2_controls(self.config["device"]["linux"], {"exposure_time_absolute": int(value)})

    def latest(self):
        """Newest frame, or None if nothing has arrived yet."""
        with self._lock:
            return self._frame

    def wait_new(self, timeout=1.0):
        """Block until a frame newer than the last one returned arrives."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if self._count != self._last_returned:
                    self._last_returned = self._count
                    return self._frame
            time.sleep(0.002)
        return None

    @property
    def frame_count(self):
        with self._lock:
            return self._count

    def close(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _open(config):
    device = config["device"]["windows" if ON_WINDOWS else "linux"]
    backend = cv2.CAP_DSHOW if ON_WINDOWS else cv2.CAP_V4L2
    cap = cv2.VideoCapture(device, backend)
    if not cap.isOpened():
        msg = f"could not open camera {device}"
        if isinstance(device, str) and not Path(device).exists():
            by_path = Path("/dev/v4l/by-path")
            plugged = sorted(p.name for p in by_path.glob("*video-index0")) if by_path.exists() else []
            msg += ("\n  that USB port has no camera: is the cable loose, or moved to another port?"
                    "\n  cameras plugged in now:" + "".join(f"\n    /dev/v4l/by-path/{n}" for n in plugged)
                    + ("" if plugged else " none")
                    + "\n  plug it back into its old port, or put the right path under device: linux:"
                    " in config/camera_<left|right>.yaml")
        else:
            msg += " (another program using it? check with: fuser /dev/video*)"
        raise RuntimeError(msg)

    width, height = config["resolution"]
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config["fourcc"]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, config["fps"])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Start the stream first: the camera resets exposure and gain when streaming
    # begins, so anything set before the first frames is lost.
    for _ in range(5):
        cap.read()

    if ON_WINDOWS:
        _apply_dshow_exposure(cap, config["dshow_exposure"])
    else:
        _apply_v4l2_controls(device, config.get("controls") or {})
    return cap


def _apply_v4l2_controls(device, controls):
    """Set controls with v4l2-ctl while the camera is streaming."""
    if not controls:
        return
    arg = ",".join(f"{k}={v}" for k, v in controls.items())
    try:
        result = subprocess.run(["v4l2-ctl", "-d", device, "-c", arg], capture_output=True, text=True)
    except FileNotFoundError:
        msg = "v4l2-ctl not found, exposure not set: sudo apt install v4l-utils"
        print(msg)
        return msg
    if result.returncode:
        msg = f"v4l2-ctl failed on {device}: {result.stderr.strip()}"
        print(msg)
        return msg
    return None


def _apply_dshow_exposure(cap, exposure):
    """Force manual exposure on Windows.

    The DirectShow driver ignores exposure set before the first frames and only
    applies a value when it changes, so toggle auto exposure and step the value.
    """
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    cap.read()
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure + 1)
    cap.read()
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)

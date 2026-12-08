"""Live front cameras: opens one camera, reads frames in a background thread, and hands out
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

import cv2
import yaml

from robot.interfaces import CameraFrame

ON_WINDOWS = platform.system() == "Windows"
CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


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
        raise RuntimeError(f"could not open camera {device}")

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
    result = subprocess.run(["v4l2-ctl", "-d", device, "-c", arg], capture_output=True, text=True)
    if result.returncode:
        print(f"v4l2-ctl failed on {device}: {result.stderr.strip()}")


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

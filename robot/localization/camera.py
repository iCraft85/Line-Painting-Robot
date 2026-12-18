"""The two front cameras: live frames, lens and mount model, and AprilTag detection.

Settings are in config/camera_<left|right>.yaml: device.linux is the USB port path on the Pi,
device.windows the DirectShow index, controls are v4l2 settings (exposure in units of 100 us).
"""

import math
import platform
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from .tags import TagDetection, camera_mount_transform

ON_WINDOWS = platform.system() == "Windows"
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"


def load_config(name):
    """config/<name>.yaml as a dict."""
    return yaml.safe_load((CONFIG / f"{name}.yaml").read_text())


@dataclass(frozen=True, eq=False)
class CameraModel:
    """Lens model and mount. T_chassis_cam: camera (OpenCV axes) in the chassis frame."""
    camera_id: str
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    T_chassis_cam: np.ndarray

    def project(self, pts_cam):
        """Camera-frame points (N, 3) to raw, distorted pixels (N, 2)."""
        px, _ = cv2.projectPoints(pts_cam.astype(np.float64), np.zeros(3), np.zeros(3), self.K, self.dist)
        return px.reshape(-1, 2)


def load_models():
    """{"left": CameraModel, "right": CameraModel} from the config files."""
    robot, models = load_config("robot"), {}
    for c in ("left", "right"):
        lens, mount = load_config(f"camera_{c}"), robot[f"{c}_camera_mount"]
        T = camera_mount_transform(*(float(mount[k]) for k in ("x", "y", "z", "roll", "pitch", "yaw")))
        models[c] = CameraModel(c, np.array(lens["camera_matrix"], dtype=float),
                                np.array(lens["distortion"], dtype=float), *map(int, lens["resolution"]), T)
    return models


@dataclass(frozen=True, eq=False)
class CameraFrame:
    """Raw grayscale image. t: capture time on time.monotonic()."""
    t: float
    camera_id: str
    image: np.ndarray


class Camera:
    """Reads one camera in a background thread and keeps only the newest frame."""

    def __init__(self, camera_id):
        self.camera_id = camera_id
        self.config = load_config(f"camera_{camera_id}")
        self.exposure = self.config["controls"]["exposure_time_absolute"]
        self.cap = _open(self.config)
        self._lock = threading.Lock()
        self._frame = self._returned = None
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self):
        while self._running:
            ok, img = self.cap.read()
            t = time.monotonic()
            if not ok:
                time.sleep(0.01)
                continue
            gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            with self._lock:
                self._frame = CameraFrame(t, self.camera_id, gray)

    def latest(self):
        with self._lock:
            return self._frame

    def wait_new(self, timeout=1.0):
        """The next frame not returned before, or None."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            frame = self.latest()
            if frame is not self._returned:
                self._returned = frame
                return frame
            time.sleep(0.002)
        return None

    def set_exposure(self, value):
        """value in units of 100 us. Lasts until the program ends; the config file keeps its own."""
        self.exposure = value
        if ON_WINDOWS:   # DirectShow counts in powers of two of a second
            self.cap.set(cv2.CAP_PROP_EXPOSURE, round(math.log2(value / 10000)))
        else:
            _set_v4l2(self.config["device"]["linux"], {"exposure_time_absolute": value})

    def close(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


def _open(config):
    device = config["device"]["windows" if ON_WINDOWS else "linux"]
    cap = cv2.VideoCapture(device, cv2.CAP_DSHOW if ON_WINDOWS else cv2.CAP_V4L2)
    if not cap.isOpened():
        if isinstance(device, str) and not Path(device).exists():
            plugged = [str(p) for p in Path("/dev/v4l/by-path").glob("*video-index0")]
            raise RuntimeError(f"no camera on USB port {device}\n  plugged in now: {plugged or 'none'}\n  move it "
                               "back, or put the right path under device: linux: in config/camera_<left|right>.yaml")
        raise RuntimeError(f"could not open camera {device}: is another program using it? (fuser /dev/video*)")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config["fourcc"]))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["resolution"][0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["resolution"][1])
    cap.set(cv2.CAP_PROP_FPS, config["fps"])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(5):   # the camera resets exposure when streaming starts, so start it first
        cap.read()
    if ON_WINDOWS:   # DirectShow only applies a value that changes, so toggle auto and step it
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cap.read()
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
        cap.set(cv2.CAP_PROP_EXPOSURE, config["dshow_exposure"] + 1)
        cap.read()
        cap.set(cv2.CAP_PROP_EXPOSURE, config["dshow_exposure"])
    else:
        _set_v4l2(device, config.get("controls") or {})
    return cap


def _set_v4l2(device, controls):
    if not controls:
        return
    arg = ",".join(f"{k}={v}" for k, v in controls.items())
    try:
        result = subprocess.run(["v4l2-ctl", "-d", device, "-c", arg], capture_output=True, text=True)
        if result.returncode:
            print(f"v4l2-ctl failed on {device}: {result.stderr.strip()}")
    except FileNotFoundError:
        print("v4l2-ctl not found, exposure not set: sudo apt install v4l-utils")


class TagDetector:
    """Detects tags on both cameras, one thread each. Corners are raw pixels: the lens model is
    applied later, so frames must not be undistorted here."""

    def __init__(self):
        from pupil_apriltags import Detector   # here, so the calibration tools run without it
        self.cameras, self._threads, self._queue, self._running = [], [], queue.Queue(), True
        self._found = {"left": [], "right": []}   # number of tags in each recent frame, for tune_exposure()
        # quad_decimate=1: full resolution, slower, but far tags are only ~17 px wide.
        # nthreads=1: more corrupted memory in testing, and each camera has its own thread anyway.
        new_detector = lambda: Detector(families=load_config("tags")["family"], quad_decimate=1.0, nthreads=1)
        try:
            for c in ("left", "right"):
                self.cameras.append(Camera(c))
        except Exception:
            self.close()   # don't leave the first camera open
            raise
        self._threads = [threading.Thread(target=self._loop, args=(cam, new_detector()), daemon=True) for cam in self.cameras]
        for t in self._threads:
            t.start()

    def _loop(self, cam, detector):
        while self._running:
            frame = cam.wait_new()
            if frame is None:
                continue
            tags = [d for d in detector.detect(frame.image) if d.hamming <= 1]   # one wrong bit is safe to fix in tag36h11
            self._found[cam.camera_id].append(len(tags))
            del self._found[cam.camera_id][:-100]
            for d in tags:
                self._queue.put(TagDetection(frame.t, cam.camera_id, d.tag_id, d.corners.astype(float)))

    def poll(self):
        """Detections since the last call, only the newest per camera and tag."""
        newest = {}
        while not self._queue.empty():
            d = self._queue.get()
            newest[(d.camera_id, d.tag_id)] = d
        return list(newest.values())

    def tune_exposure(self):
        """Generator, robot standing still (7 s): tries other exposures. Each camera keeps the one that finds
        the most tags, or the one it had if none is better."""
        before = [cam.exposure for cam in self.cameras]
        scores = [[] for _ in self.cameras]   # (tags per frame, exposure) per camera
        for factor in (1, 1/3, 2/3, 3/2, 8/3):   # times the one it has, so it works in daylight and indoors
            for cam, old in zip(self.cameras, before):
                cam.set_exposure(max(1, round(factor * old)))
            for seconds in (0.4, 1.0):   # let it settle, then count
                for found in self._found.values():
                    found.clear()
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    yield
            for cam, score in zip(self.cameras, scores):
                found = list(self._found[cam.camera_id])
                score.append((round(sum(found) / max(len(found), 1), 1), cam.exposure))
        for cam, old, score in zip(self.cameras, before, scores):
            cam.set_exposure(max(score, key=lambda s: s[0])[1])
            print(f"Exposure {cam.camera_id}: " + (f"not the problem, stays at {old}" if cam.exposure == old
                                                   else f"changed from {old} to {cam.exposure}"))

    def close(self):
        self._running = False
        for t in self._threads:
            t.join(timeout=1)
        for cam in self.cameras:
            cam.close()

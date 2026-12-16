"""Live tag detection: one background thread per camera runs pupil-apriltags on raw frames.

Frames are not undistorted first: TagLocalizer and solve_tag apply the lens model
themselves, so undistorting here would correct distortion twice.

Usage:
    tags = TagDetector()
    dets = tags.poll()      # every TagDetection since the last poll
    tags.close()
"""

import queue
import threading

from pupil_apriltags import Detector

from robot.vision.camera import Camera
from robot.vision.tag_localizer import TagDetection


class TagDetector:
    def __init__(self, camera_ids=("left", "right"), family="tag36h11"):
        self.cameras = []
        try:
            for c in camera_ids:
                self.cameras.append(Camera(c))
        except Exception:
            for cam in self.cameras:   # don't leave the first camera's thread running
                cam.close()
            raise
        self._queue = queue.Queue()
        self._running = True
        self._threads = [threading.Thread(target=self._loop, args=(cam, family), daemon=True)
                         for cam in self.cameras]
        for t in self._threads:
            t.start()

    def _loop(self, cam, family):
        # quad_decimate=1 searches the full-resolution image: slower, but far tags
        # (about 17 px wide at 4 m) keep enough pixels for accurate corners.
        detector = Detector(families=family, quad_decimate=1.0, nthreads=1)   # >1 corrupted memory in testing; each camera already has its own thread
        while self._running:
            frame = cam.wait_new()
            if frame is None:
                continue
            for d in detector.detect(frame.image):
                if d.hamming <= 1:   # tag36h11 codes differ in 11+ bits, so fixing 1 is safe; helps small or glary tags
                    self._queue.put(TagDetection(frame.t, cam.camera_id, d.tag_id, d.corners.astype(float)))

    def poll(self):
        """Detections since the last call, keeping only the newest per (camera, tag)."""
        newest = {}
        while True:
            try:
                d = self._queue.get_nowait()
            except queue.Empty:
                break
            newest[(d.camera_id, d.tag_id)] = d
        return list(newest.values())

    def close(self):
        self._running = False
        for t in self._threads:
            t.join(timeout=1)
        for cam in self.cameras:
            cam.close()

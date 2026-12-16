"""Detect AprilTags live and show each tag's ID, distance and yaw.

Usage:
    python tools/tag_test.py                            # both cameras, windows (laptop)
    python tools/tag_test.py --preview                  # both cameras, browser view (Pi over SSH)
    python tools/tag_test.py --camera left --preview    # one camera

Uses the robot's own pose math (solve_tag on raw pixels), so what you see here is
what the localizer gets. Press 'q' in the window or Ctrl+C to quit.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from pupil_apriltags import Detector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make `robot` importable
from robot.debug.web_preview import WebPreview
from robot.vision.camera import CONFIG_DIR, Camera, CameraModel
from robot.vision.tag_localizer import TagDetection
from robot.vision.tag_map import solve_tag

p = argparse.ArgumentParser()
p.add_argument("--camera", nargs="+", default=["left", "right"], choices=["left", "right"])
p.add_argument("--preview", action="store_true", help="show in a browser instead of a window")
args = p.parse_args()

tag_size = float(yaml.safe_load((CONFIG_DIR / "tags.yaml").read_text())["tag_size"])
zero_mount = dict.fromkeys(("x", "y", "z", "roll", "pitch", "yaw"), 0.0)
cams = [(Camera(c), CameraModel.from_yaml(c, CONFIG_DIR / f"camera_{c}.yaml", zero_mount))
        for c in args.camera]
detector = Detector(families="tag36h11", quad_decimate=1.0, nthreads=1)   # >1 corrupted memory in testing; each camera already has its own thread
preview = WebPreview() if args.preview else None


def label(img, lines, x, y):
    """Text on a dark box so it stays readable on any background."""
    for i, t in enumerate(lines):
        (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        yy = y + 20 * (i + 1)
        cv2.rectangle(img, (x, yy - h - 4), (x + w + 6, yy + 4), (0, 0, 0), -1)
        cv2.putText(img, t, (x + 3, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)


try:
    while True:
        for cam, model in cams:
            frame = cam.wait_new()
            if frame is None:
                print(f"no frame from {cam.camera_id}")
                continue
            t0 = time.perf_counter()
            found = detector.detect(frame.image)
            display = cv2.cvtColor(frame.image, cv2.COLOR_GRAY2BGR)
            label(display, [f"detect {(time.perf_counter() - t0) * 1000:.0f} ms"], 0, 0)
            for d in found:
                corners = d.corners.astype(int).reshape(-1, 1, 2)
                cv2.polylines(display, [corners], True, (0, 255, 0), 2)
                T = solve_tag(TagDetection(frame.t, cam.camera_id, d.tag_id, d.corners), model, tag_size)
                if T is None:
                    continue
                dist = np.linalg.norm(T[:3, 3])
                yaw = math.degrees(math.atan2(-T[0, 2], -T[2, 2]))   # 0 = tag faces the camera
                label(display, [f"id {d.tag_id}", f"{dist:.2f} m", f"{yaw:+.1f} deg"],
                      int(d.corners[:, 0].min()), int(d.corners[:, 1].max()))
            if preview:
                preview.show(cam.camera_id, display)
            else:
                cv2.imshow(cam.camera_id, display)
        if not preview and cv2.waitKey(1) & 0xFF == ord("q"):
            break
except KeyboardInterrupt:
    pass
finally:
    for cam, _ in cams:
        cam.close()
    if not preview:
        cv2.destroyAllWindows()

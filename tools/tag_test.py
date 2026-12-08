"""Detect AprilTags from a camera and show each tag's ID, distance and yaw.

Usage:
    python tools/tag_test.py                            # both cameras, windows (laptop)
    python tools/tag_test.py --preview                  # both cameras, browser view (Pi over SSH)
    python tools/tag_test.py --camera left --preview    # one camera

Press 'q' in the window or Ctrl+C in the terminal to quit.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pupil_apriltags import Detector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `robot` importable
from robot.debug.web_preview import WebPreview
from robot.vision.camera import Camera

TAG_SIZE = 0.1575  # Black square edge, meters.

p = argparse.ArgumentParser()
p.add_argument("--camera", nargs="+", default=["left", "right"], choices=["left", "right"])
p.add_argument("--preview", action="store_true", help="show in a browser instead of a window")
args = p.parse_args()


def draw_label(img, lines, top_left):
    """Draw lines of text on a dark box so they stay readable on any background."""
    font, scale, thick, pad = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1, 4
    sizes = [cv2.getTextSize(t, font, scale, thick)[0] for t in lines]
    line_h = max(h for _, h in sizes) + 6
    w = max(w for w, _ in sizes) + 2 * pad
    h = line_h * len(lines) + pad
    x, y = top_left
    x = min(max(x, 0), img.shape[1] - w)  # keep the box inside the image
    y = min(max(y, 0), img.shape[0] - h)
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x + pad, y + pad + line_h * (i + 1) - 6), font, scale,
                    (0, 255, 255), thick, cv2.LINE_AA)


class TagCamera:
    """One camera plus what's needed to undistort its images and estimate tag poses."""

    def __init__(self, camera_id):
        self.cam = Camera(camera_id)
        calib = self.cam.config

        # Load calibration: camera matrix K and lens distortion coefficients
        K = np.array(calib["camera_matrix"])
        dist_coeffs = np.array(calib["distortion"])
        width, height = calib["resolution"]

        # Intrinsics from K (used by the pose solver)
        self.params = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        print(f"{camera_id}: fx={K[0, 0]:.1f}  fy={K[1, 1]:.1f}  cx={K[0, 2]:.1f}  cy={K[1, 2]:.1f}")

        # Undistortion lookup maps, built once: for each output pixel, where to sample the raw image
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            K, dist_coeffs, None, K, (width, height), cv2.CV_16SC2)


cams = [TagCamera(c) for c in args.camera]

# Tag detector. quad_decimate=1 searches the full-resolution image: slower, but far tags
# (about 17 px wide at 4 m) keep enough pixels for accurate corners.
detector = Detector(families="tag36h11", quad_decimate=1.0, nthreads=4)

preview = WebPreview() if args.preview else None

try:
    running = True
    while running:
        for tc in cams:  # one frame from each camera per pass
            frame = tc.cam.wait_new()
            if frame is None:
                print(f"no frame from {tc.cam.camera_id}")
                continue

            # Remove lens distortion so the pinhole model (fx, fy, cx, cy) holds across the whole image
            gray = cv2.remap(frame.image, tc.map1, tc.map2, cv2.INTER_LINEAR)

            # Find tags and estimate each one's pose relative to the camera
            t0 = time.perf_counter()
            detections = detector.detect(
                gray,
                estimate_tag_pose=True,
                camera_params=tc.params,
                tag_size=TAG_SIZE,
            )

            detect_ms = (time.perf_counter() - t0) * 1000

            display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  # color, so the overlay stands out
            draw_label(display, [f"detect {detect_ms:.0f} ms"], (0, 0))
            for d in detections:
                # Outline the tag in green
                pts = d.corners.astype(int).reshape(-1, 1, 2)
                cv2.polylines(display, [pts], True, (0, 255, 0), 2)

                # Distance to the tag and its rotation around the vertical axis
                dist = np.linalg.norm(d.pose_t)
                yaw = math.degrees(math.atan2(d.pose_R[0, 2], d.pose_R[2, 2]))

                # Label below the tag so it doesn't cover the pattern
                x_left = int(d.corners[:, 0].min())
                y_bottom = int(d.corners[:, 1].max())
                draw_label(display, [f"id {d.tag_id}", f"{dist:.2f} m", f"{yaw:+.1f} deg"],
                           (x_left, y_bottom + 6))

            if preview:
                preview.show(frame.camera_id, display)
            else:
                cv2.imshow(frame.camera_id, display)
        if not preview and cv2.waitKey(1) & 0xFF == ord("q"):
            running = False
except KeyboardInterrupt:
    pass
finally:
    for tc in cams:
        tc.cam.close()
    if not preview:
        cv2.destroyAllWindows()

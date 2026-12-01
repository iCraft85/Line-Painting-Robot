"""Detect AprilTags from the camera and show each tag's ID, distance and yaw.

Usage:
    python tools/tag_test.py --camera 1 --config config/camera_left.yaml

Press 'c' to open camera settings, 'q' to quit.
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
from pupil_apriltags import Detector

TAG_SIZE = 0.1575  # Black square edge, meters.

EXPOSURE = -8  # ~1/256 s; higher is brighter


def apply_exposure(cap, exposure):
    """Force manual exposure after streaming starts.

    The DirectShow driver ignores exposure set before the first frames and only
    applies a value when it changes, so toggle auto exposure and step the value.
    """
    for _ in range(5):                         # start the stream
        cap.read()
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)     # auto on
    cap.read()
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)     # auto off (manual)
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure + 1)
    cap.read()
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    print("auto exposure:", cap.get(cv2.CAP_PROP_AUTO_EXPOSURE))
    print("exposure:", cap.get(cv2.CAP_PROP_EXPOSURE))


p = argparse.ArgumentParser()
p.add_argument("--camera", type=int, default=1, help="camera index")
p.add_argument("--config", default="config/camera_left.yaml", help="calibrated camera YAML")
args = p.parse_args()

# Load calibration: camera matrix K and lens distortion coefficients
calib = yaml.safe_load(Path(args.config).read_text())
K = np.array(calib["camera_matrix"])
dist_coeffs = np.array(calib["distortion"])
width, height = calib["resolution"]

# Intrinsics from K (used by the pose solver)
fx, fy = K[0, 0], K[1, 1]
cx, cy = K[0, 2], K[1, 2]
print(f"fx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}")

# Undistortion lookup maps, built once: for each output pixel, where to sample the raw image
map1, map2 = cv2.initUndistortRectifyMap(K, dist_coeffs, None, K, (width, height), cv2.CV_16SC2)

# Tag detector (quad_decimate=2 runs on a half-size image for speed)
detector = Detector(families="tag36h11", quad_decimate=2.0)

# Open the camera with the same settings used for calibration
cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
cap.set(cv2.CAP_PROP_FPS, 30)  # Max FPS at 640x480 MJPG is 200
apply_exposure(cap, EXPOSURE)
print("press c to open camera settings, q to quit")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Remove lens distortion so the pinhole model (fx, fy, cx, cy) holds across the whole image
    frame = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)

    # The detector works on grayscale images
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Find tags and estimate each one's pose relative to the camera
    detections = detector.detect(
        gray,
        estimate_tag_pose=True,
        camera_params=(fx, fy, cx, cy),
        tag_size=TAG_SIZE,
    )

    for d in detections:
        # Outline the tag in green
        pts = d.corners.astype(int).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], True, (0, 255, 0), 2)

        tag_u, tag_v = d.center.astype(int)
        x0, y0 = d.corners[0].astype(int)

        # Distance to the tag and its rotation around the vertical axis
        dist = np.linalg.norm(d.pose_t)
        yaw = math.degrees(math.atan2(d.pose_R[0, 2], d.pose_R[2, 2]))

        # Draw the tag ID at its center, and distance and yaw next to its first corner
        cv2.putText(frame, str(d.tag_id), (tag_u, tag_v), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.circle(frame, (x0, y0), 5, (0, 255, 255), -1)
        cv2.putText(frame, f"{dist:.2f} m", (x0 + 8, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"{yaw:+.1f} deg", (x0 + 8, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("tag_test", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c"):
        cap.set(cv2.CAP_PROP_SETTINGS, 1)  # driver settings window (DirectShow)

cap.release()
cv2.destroyAllWindows()

"""Detect AprilTags from the camera and show each tag's ID, distance and yaw. Press 'q' to quit."""

import cv2
import math
import numpy as np
from pupil_apriltags import Detector

TAG_SIZE = 0.157  # Black square edge, meters.
HFOV_DEG = 69      # Arducam ezBOX GS horizontal field of view (datasheet)

# Tag detector (quad_decimate=2 runs on a half-size image for speed)
detector = Detector(families="tag36h11", quad_decimate=2.0)

# Open the external camera and set capture settings
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)  # Max FPS at 640x480 MJPG is 200
cap.set(cv2.CAP_PROP_EXPOSURE, -1)

# Read back the resolution the camera actually uses
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

# Approximate camera intrinsics from the field of view (no calibration yet)
fx = (width / 2) / math.tan(math.radians(HFOV_DEG / 2))  # focal length in pixels
fy = fx                                                   # square pixels
cx = width / 2                                            # assume lens axis at image center
cy = height / 2

while True:
    ok, frame = cap.read()
    if not ok:
        break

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
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

"""Compute camera intrinsics and distortion from checkerboard images.

Usage:
    python tools/calibrate_camera.py --images calibration/left --config config/camera_left.yaml

Reads every .png/.jpg in --images, finds the checkerboard, solves for the
camera matrix and distortion, prints the result, and writes camera_matrix,
distortion, resolution and rms into the --config YAML file.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

INNER_COLS = 9         # inner corners across (10 squares)
INNER_ROWS = 6         # inner corners down (7 squares)
SQUARE_X = 0.02388    # square width along the 10-square side, meters (9.4 in / 10)
SQUARE_Y = 0.02431    # square height along the 7-square side, meters (6.7 in / 7)


def board_points():
    """3D corner positions of the flat board, z = 0, in meters."""
    objp = np.zeros((INNER_COLS * INNER_ROWS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:INNER_COLS, 0:INNER_ROWS].T.reshape(-1, 2) * (SQUARE_X, SQUARE_Y)
    return objp


def find_corners(paths):
    """Detect and refine checkerboard corners in each image."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    objp = board_points()
    objpoints, imgpoints, used, size = [], [], [], None

    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if size is None:
            size = gray.shape[::-1]          # (width, height)
        elif gray.shape[::-1] != size:
            print(f"skip {path.name}: resolution differs")
            continue

        found, corners = cv2.findChessboardCorners(gray, (INNER_COLS, INNER_ROWS))
        if not found:
            print(f"skip {path.name}: board not found")
            continue

        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        objpoints.append(objp)
        imgpoints.append(corners)
        used.append(path)

    return objpoints, imgpoints, used, size


def per_image_error(objpoints, imgpoints, rvecs, tvecs, K, dist):
    """RMS reprojection error in pixels for each image."""
    errors = []
    for obj, img, r, t in zip(objpoints, imgpoints, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, r, t, K, dist)
        diff = img.reshape(-1, 2) - projected.reshape(-1, 2)  # shapes differ by OpenCV version
        errors.append(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
    return errors


def save(config_path, K, dist, size, rms):
    """Update calibration fields in the camera YAML, keeping other keys."""
    path = Path(config_path)
    data = yaml.safe_load(path.read_text()) if path.exists() else None
    data = data or {}
    data["resolution"] = [int(size[0]), int(size[1])]
    data["camera_matrix"] = K.tolist()
    data["distortion"] = dist.ravel().tolist()
    data["rms"] = float(rms)
    path.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True, help="folder of checkerboard images")
    p.add_argument("--config", required=True, help="camera YAML to update")
    a = p.parse_args()

    paths = sorted(q for q in Path(a.images).iterdir() if q.suffix.lower() in (".png", ".jpg"))
    objpoints, imgpoints, used, size = find_corners(paths)
    print(f"\nboard found in {len(used)} of {len(paths)} images")
    if len(used) < 10:
        raise SystemExit("need at least 10 usable images")

    # k3 is fixed at 0: for a normal-FOV lens it mostly overfits noise
    flags = cv2.CALIB_FIX_K3
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, size, None, None, flags=flags)

    print("\nper-image error (px):")
    for path, err in zip(used, per_image_error(objpoints, imgpoints, rvecs, tvecs, K, dist)):
        flag = "  <- check" if err > 2 * rms else ""
        print(f"  {path.name:20s} {err:.3f}{flag}")

    print(f"\nRMS reprojection error: {rms:.3f} px")
    print(f"fx={K[0, 0]:.1f}  fy={K[1, 1]:.1f}  cx={K[0, 2]:.1f}  cy={K[1, 2]:.1f}")
    print("distortion:", np.round(dist.ravel(), 4).tolist())

    save(a.config, K, dist, size, rms)
    print(f"\nwrote {a.config}")


if __name__ == "__main__":
    main()

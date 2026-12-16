"""Camera calibration from checkerboard images.

Usage:
    python tools/calibrate.py capture left     # live view; space saves a frame to calibration/left
    python tools/calibrate.py solve left       # solve intrinsics, write config/camera_left.yaml
    python tools/calibrate_web.py left         # on the Pi: guided capture and solve in a browser

Capture uses the same Camera class (and exposure settings) as the robot, so the
calibration matches what the localizer sees. It opens a window, so it needs a screen.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make `robot` importable

INNER = (9, 6)                    # inner corners across, down (10 x 7 squares)
SQUARE = (0.02388, 0.02431)       # square width, height (m): 9.4 in / 10, 6.7 in / 7


def capture(camera_id):
    import os
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        raise SystemExit("capture needs a screen: run it on the laptop, or on the Pi with a monitor attached")
    from robot.vision.camera import Camera

    out = ROOT / "calibration" / camera_id
    out.mkdir(parents=True, exist_ok=True)
    count = len(list(out.glob("img_*.png")))   # continue numbering
    saved_corners = []
    for p in sorted(out.glob("img_*.png")):    # show coverage of images already saved
        found, c = cv2.findChessboardCorners(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), INNER)
        if found:
            saved_corners += c.reshape(-1, 2).tolist()
    print("space saves (board must be found), q quits. Blue dots: corners already saved.")
    print("Put the board in every corner and along every edge of the image, some tilted:")
    print("that is where the lens bends most and where tags often appear.")
    with Camera(camera_id) as cam:
        while True:
            frame = cam.wait_new()
            if frame is None:
                continue
            found, corners = cv2.findChessboardCorners(frame.image, INNER)
            display = cv2.cvtColor(frame.image, cv2.COLOR_GRAY2BGR)
            for x, y in saved_corners:   # where saved images already put corners: fill the gaps
                cv2.circle(display, (int(x), int(y)), 2, (255, 160, 0), -1)
            if found:
                cv2.drawChessboardCorners(display, INNER, corners, found)
            cv2.putText(display, f"saved {count}  {'board found' if found else 'no board'}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if found else (0, 0, 255), 2)
            cv2.imshow("calibrate", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and found:
                cv2.imwrite(str(out / f"img_{count:02d}.png"), frame.image)
                saved_corners += corners.reshape(-1, 2).tolist()
                count += 1
    cv2.destroyAllWindows()


def find_board(gray, fast=False):
    """Refined checkerboard corners (N, 1, 2), or None. fast: quick check for live previews."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | (cv2.CALIB_CB_FAST_CHECK if fast else 0)
    found, corners = cv2.findChessboardCorners(gray, INNER, flags=flags)
    if not found:
        return None
    if fast:
        return corners
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def calibrate(camera_id):
    """Solve the lens model from calibration/<camera_id>/img_*.png.

    Returns (result dict or None, report lines). result: resolution, camera_matrix, distortion, rms.
    """
    paths = sorted((ROOT / "calibration" / camera_id).glob("img_*.png"))
    objp = np.zeros((INNER[0] * INNER[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:INNER[0], 0:INNER[1]].T.reshape(-1, 2) * SQUARE
    lines = []

    obj_pts, img_pts, used, size = [], [], [], None
    for p in paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        size = size or gray.shape[::-1]
        corners = find_board(gray) if gray.shape[::-1] == size else None
        if corners is None:
            lines.append(f"skip {p.name}: board not found")
            continue
        obj_pts.append(objp)
        img_pts.append(corners)
        used.append(p)
    lines.append(f"board found in {len(used)} of {len(paths)} images")
    if len(used) < 10:
        lines.append("need at least 10 usable images")
        return None, lines

    # k3 free: this lens bends strongly toward the edges, and fixing k3 at 0 left 1-2 px of error there.
    # Also try OpenCV's rational model (8 coefficients), made for wide lenses; keep it only if it
    # fits clearly better, since more coefficients can also just fit noise.
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    fit = cv2.calibrateCamera(obj_pts, img_pts, size, None, None, flags=cv2.CALIB_RATIONAL_MODEL)
    text = f"lens model: standard {rms:.3f} px, rational {fit[0]:.3f} px"
    if fit[0] < 0.85 * rms:
        rms, K, dist, rvecs, tvecs = fit
        text += " (using rational)"
    # Also let the board's own corner positions adjust (cv2.calibrateCameraRO): absorbs a board
    # that is printed slightly off-scale or not perfectly flat, the usual cause of ~1 px errors
    # concentrated in close, tilted shots. One far corner stays fixed to keep the scale.
    if hasattr(cv2, "calibrateCameraRO"):
        try:
            ro = cv2.calibrateCameraRO(obj_pts, img_pts, size, INNER[0] - 1, K.copy(), dist.copy(), None, None,
                                       flags=cv2.CALIB_USE_INTRINSIC_GUESS)
            text += f", with board shape refined {ro[0]:.3f} px"
            if ro[0] < 0.85 * rms:
                rms, K, dist, rvecs, tvecs = ro[:5]
                obj_pts = [ro[5].reshape(-1, 3).astype(np.float32)] * len(obj_pts)   # the refined board
                text += " (using refined board)"
        except cv2.error:
            pass   # not supported by this OpenCV version (5.x): the standard fit is used
    lines.append(text)
    errors, per_image = [], []
    for p, o, i, r, t in zip(used, obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        e = np.linalg.norm(i.reshape(-1, 2) - proj.reshape(-1, 2), axis=1)
        errors.append(e)
        per_image.append((float(np.sqrt(np.mean(e ** 2))), p.name))
    for err, name in sorted(per_image, reverse=True)[:5]:
        flag = "  <- much worse than the rest: delete it and solve again" if err > 2 * rms else ""
        lines.append(f"  worst: {name} {err:.2f} px{flag}")
    lines.append(f"RMS {rms:.3f} px  fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}")

    # Error from the image center outward. The overall RMS is mostly the center; check the edges.
    pts = np.vstack([i.reshape(-1, 2) for i in img_pts])
    e = np.concatenate(errors)
    radius = np.hypot(pts[:, 0] - size[0] / 2, pts[:, 1] - size[1] / 2) / np.hypot(size[0] / 2, size[1] / 2)
    lines.append("error by distance from the image center (0 = center, 1 = corner):")
    for lo, hi in ((0.0, 0.4), (0.4, 0.7), (0.7, 1.01)):
        band = (radius >= lo) & (radius < hi)
        rms_band = np.sqrt(np.mean(e[band] ** 2)) if band.any() else float("nan")
        lines.append(f"  {lo:.1f}-{min(hi, 1):.1f}: {rms_band:.2f} px from {band.sum()} corners")
    if (radius > 0.7).sum() < 100:
        lines.append(f"warning: only {(radius > 0.7).sum()} corners in the outer part of the image (want 100+): "
                     "capture more with the board in the corners and along the edges")
    result = dict(resolution=list(size), camera_matrix=K.tolist(), distortion=dist.ravel().tolist(), rms=float(rms))
    return result, lines


def write_calibration(camera_id, result):
    """Store a calibrate() result in config/camera_<id>.yaml, keeping its other settings."""
    path = ROOT / "config" / f"camera_{camera_id}.yaml"
    data = yaml.safe_load(path.read_text()) or {}
    data.update(result)
    path.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))
    return path


def solve(camera_id):
    result, lines = calibrate(camera_id)
    print("\n".join(lines))
    if result is None:
        raise SystemExit(1)
    print(f"wrote {write_calibration(camera_id, result)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["capture", "solve"])
    p.add_argument("camera", choices=["left", "right"])
    a = p.parse_args()
    capture(a.camera) if a.mode == "capture" else solve(a.camera)

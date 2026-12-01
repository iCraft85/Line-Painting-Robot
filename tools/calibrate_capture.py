"""Capture checkerboard images for camera calibration.

Usage:
    python tools/calibrate_capture.py --out calibration/left --camera 1

Shows the live feed with detected corners drawn. Press space to save the
current frame (only when the board is detected), q to quit. Saved frames
are unmarked so calibrate_camera.py can detect corners in them.
"""
import argparse
from pathlib import Path

import cv2

INNER_COLS = 9  # inner corners across (10 squares)
INNER_ROWS = 6  # inner corners down (7 squares)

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



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="folder to save images in")
    p.add_argument("--camera", type=int, default=1, help="camera index")
    a = p.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    count = len(list(out_dir.glob("img_*.png")))  # continue numbering if images exist

    # Same settings as tag_test.py: calibration only holds for this resolution
    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    apply_exposure(cap, EXPOSURE)
    print("press space to save, c to open camera settings, q to quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (INNER_COLS, INNER_ROWS))

        display = frame.copy()
        if found:
            cv2.drawChessboardCorners(display, (INNER_COLS, INNER_ROWS), corners, found)
        status = "board found - space to save" if found else "no board"
        cv2.putText(display, f"saved {count}   {status}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if found else (0, 0, 255), 2)
        cv2.imshow("calibrate_capture", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            cap.set(cv2.CAP_PROP_SETTINGS, 1)  # driver settings window (DirectShow)
        if key == ord(" ") and found:
            path = out_dir / f"img_{count:02d}.png"
            cv2.imwrite(str(path), frame)
            print(f"saved {path}")
            count += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

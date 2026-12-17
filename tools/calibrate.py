"""Calibrate a camera's lens, guided in a browser. Stop the robot program first.

    python tools/calibrate.py left          # then open the printed address
    python tools/calibrate.py right
    python tools/calibrate.py left --solve  # only solve the saved shots and write the result

The page shows where to hold the checkerboard for each of 33 shots. Space saves one to calibration/<camera>/.
Solve fits the lens and reports the error near the edges, where tags often are and the lens bends most;
Save writes it to config/camera_<camera>.yaml.
"""

import argparse
import json
import math
import re
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "robot"))
from localization.camera import CONFIG, ROOT, Camera

INNER = (9, 6)                  # inner corners across, down
SQUARE = (0.02388, 0.02431)     # printed square width, height (m)


def _guide():
    """[(box to fill, as (x0, y0, x1, y1) fractions of the image, instruction)]"""
    cells = {f"{v} {h}".strip() or "middle": (c, r) for r, v in enumerate(("top", "", "bottom"))
             for c, h in enumerate(("left", "", "right"))}
    corners = [n for n in cells if " " in n]

    def box(name, grow):
        c, r = cells[name]
        return max(0, c / 3 - grow), max(0, r / 3 - grow), min(1, (c + 1) / 3 + grow), min(1, (r + 1) / 3 + grow)

    shots = [(box(n, 0.05), f"{n}: flat, facing the camera, about 50 cm away") for n in cells]
    shots += [(box(n, 0.12), f"{n} corner: 30 cm away, touching both edges, tilted 30 deg {tilt}")
              for tilt in ("left/right", "up/down") for n in corners]
    shots += [(b, f"{n} edge: touching the {n} edge of the image, tilted 30 deg") for n, b in (
        ("left", (0, .15, .45, .85)), ("right", (.55, .15, 1, .85)), ("top", (.15, 0, .85, .45)), ("bottom", (.15, .55, .85, 1)))]
    shots += [((.05, .05, .95, .95), f"close up, 25 cm, filling the image, tilted 40 deg {d}") for d in ("left", "right", "up", "down")]
    shots += [(box(n, 0), f"{n}: far away, about 1 m, flat") for n in ["middle", *corners]]
    shots += [((.2, .05, .8, .95), "portrait (turned 90 deg), middle, 40 cm"), ((0, .05, .45, .95), "portrait, against the left edge"),
              ((.55, .05, 1, .95), "portrait, against the right edge")]
    return shots


GUIDE = _guide()


def find_board(gray, fast=False):
    """Checkerboard corners (N, 1, 2), or None. fast: no refinement, for the live picture."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | (cv2.CALIB_CB_FAST_CHECK if fast else 0)
    found, corners = cv2.findChessboardCorners(gray, INNER, flags=flags)
    if not found or fast:
        return corners if found else None
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))


def solve(folder):
    """Fit the lens to the saved shots. Returns (values for the camera YAML or None, report lines)."""
    shots = {p.name: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in sorted(folder.glob("img_*.png"))}
    found = {name: c for name, image in shots.items() if (c := find_board(image)) is not None}
    report = [f"board found in {len(found)} of {len(shots)} shots"]
    if len(found) < 10:
        return None, report + ["need at least 10"]
    size, px = next(iter(shots.values())).shape[::-1], list(found.values())
    board = np.zeros((INNER[0] * INNER[1], 3), np.float32)
    board[:, :2] = np.mgrid[0:INNER[0], 0:INNER[1]].T.reshape(-1, 2) * SQUARE
    boards = [board] * len(px)

    # A richer model is kept only if it fits clearly better, since it can also just fit noise.
    fit = cv2.calibrateCamera(boards, px, size, None, None)
    rational = cv2.calibrateCamera(boards, px, size, None, None, flags=cv2.CALIB_RATIONAL_MODEL)
    report.append(f"error: standard model {fit[0]:.3f} px, rational {rational[0]:.3f} px")
    if rational[0] < 0.85 * fit[0]:
        fit = rational
    if hasattr(cv2, "calibrateCameraRO"):   # let the board be slightly off-scale or bent too
        try:
            ro = cv2.calibrateCameraRO(boards, px, size, INNER[0] - 1, fit[1].copy(), fit[2].copy(), None, None,
                                       flags=cv2.CALIB_USE_INTRINSIC_GUESS)
            report.append(f"with the board's shape refined {ro[0]:.3f} px")
            if ro[0] < 0.85 * fit[0]:
                fit, boards = ro[:5], [ro[5].reshape(-1, 3).astype(np.float32)] * len(px)
        except cv2.error:
            pass   # not supported by OpenCV 5
    rms, K, dist, rvecs, tvecs = fit

    errors = np.array([np.linalg.norm(p.reshape(-1, 2) - cv2.projectPoints(b, r, t, K, dist)[0].reshape(-1, 2), axis=1)
                       for b, p, r, t in zip(boards, px, rvecs, tvecs)])
    per_shot = sorted(zip(np.sqrt(np.mean(errors ** 2, axis=1)), found), reverse=True)
    report += [f"  worst: {name} {e:.2f} px" + ("  <- delete it and solve again" if e > 2 * rms else "") for e, name in per_shot[:5]]
    report.append(f"RMS {rms:.3f} px. By distance from the image centre (0) to the corner (1):")
    radius = _radius(np.array(px).reshape(len(px), -1, 2), size)
    for low, high in ((0.0, 0.4), (0.4, 0.7), (0.7, 1.01)):
        band = errors[(radius >= low) & (radius < high)]
        report.append(f"  {low:.1f}-{min(high, 1):.1f}: {np.sqrt(np.mean(band ** 2)) if len(band) else math.nan:.2f} px from {len(band)} corners")
    if (radius > 0.7).sum() < 100:
        report.append("warning: fewer than 100 corners near the edges: take more shots there")
    return dict(resolution=list(size), camera_matrix=K.tolist(), distortion=dist.ravel().tolist(), rms=float(rms)), report


def _radius(px, size):
    half = np.array(size) / 2
    return np.linalg.norm(px - half, axis=-1) / np.linalg.norm(half)


def save(camera_id, result):
    """Write solve()'s values into the camera's YAML, keeping its other settings."""
    path = CONFIG / f"camera_{camera_id}.yaml"
    path.write_text(yaml.safe_dump({**yaml.safe_load(path.read_text()), **result}, sort_keys=False, default_flow_style=None))
    return f"wrote {path.name}. Restart the robot program to use it. Copy it to the laptop too, or the next deploy overwrites it"


class App:
    def __init__(self, camera_id):
        self.camera_id, self.folder = camera_id, ROOT / "calibration" / camera_id
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.saved = {p.name: find_board(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)) for p in sorted(self.folder.glob("img_*.png"))}
        self.saved = {name: c for name, c in self.saved.items() if c is not None}
        self.step, self.image, self.jpg = self._next_step(), None, (0, b"")
        self.result, self.report = None, []
        self.camera = Camera(camera_id)
        threading.Thread(target=self._watch, daemon=True).start()

    def _done(self):
        return {int(m[1]) for name in self.saved if (m := re.fullmatch(r"img_\d+_s(\d+)\.png", name))}

    def _next_step(self):
        return next((k for k in range(len(GUIDE)) if k not in self._done()), len(GUIDE) - 1)

    def _watch(self):
        """Draw the live picture: blue dots where corners were saved, the box to fill, the board found."""
        while True:
            frame = self.camera.wait_new()
            if frame is None:
                continue
            corners, img = find_board(frame.image, fast=True), cv2.cvtColor(frame.image, cv2.COLOR_GRAY2BGR)
            with self.lock:
                saved, box = list(self.saved.values()), GUIDE[self.step][0]
            for u, v in np.array(saved).reshape(-1, 2).astype(int).tolist():
                cv2.circle(img, (u, v), 2, (255, 150, 0), -1)
            x0, y0, x1, y1 = (np.array(box) * np.tile(img.shape[1::-1], 2)).astype(int).tolist()
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 255), 2)
            if corners is not None:
                cv2.drawChessboardCorners(img, INNER, corners, True)
            jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
            with self.lock:
                self.image, self.jpg = frame.image, (self.jpg[0] + 1, jpg)

    # Buttons

    def capture(self, _):
        image = self.image
        corners = None if image is None else find_board(image)
        if corners is None:
            return "board not found: hold it still, the whole board in view"
        with self.lock:
            number = max([int(name.split("_")[1].split(".")[0]) for name in self.saved], default=-1) + 1
            name = f"img_{number:03d}_s{self.step:02d}.png"
            cv2.imwrite(str(self.folder / name), image)
            self.saved[name] = corners
            self.step, self.result = self._next_step(), None
        return f"saved {name}"

    def delete(self, data):
        with self.lock:
            if data.get("name") not in self.saved:
                return "no such shot"
            (self.folder / data["name"]).unlink(missing_ok=True)
            del self.saved[data["name"]]
            self.step, self.result = self._next_step(), None
        return f"deleted {data['name']}"

    def move(self, data):
        with self.lock:
            self.step = (self.step + int(data["by"])) % len(GUIDE)
        return ""

    def solve(self, _):
        self.result, self.report = solve(self.folder)
        return "solved: check the report, then save" if self.result else "not solved: see the report"

    def save(self, _):
        return save(self.camera_id, self.result) if self.result else "solve first"

    def state(self):
        with self.lock:
            corners = np.array(list(self.saved.values())).reshape(-1, 2)
            size = (640, 480) if self.image is None else self.image.shape[::-1]
            return dict(title=f"{self.camera_id} camera, shot {self.step + 1} of {len(GUIDE)} ({len(self._done())} done)",
                        text=GUIDE[self.step][1], images=sorted(self.saved, reverse=True), report="\n".join(self.report),
                        outer=int((_radius(corners, size) > 0.7).sum()))


class Handler(BaseHTTPRequestHandler):
    """JSON, files and live pictures over one kept-alive connection."""
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True   # else every small reply waits ~40 ms

    def log_message(self, *args):
        pass

    def body(self):
        """The JSON object that was sent. Raises ValueError."""
        data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    def reply(self, content, kind="application/json", status=200):
        if kind == "application/json":
            content = json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def stream(self, latest):
        """MJPEG. latest() returns (version, JPEG); only new versions are sent, or a slow link falls behind."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        sent = None
        try:
            while True:
                version, jpg = latest()
                if version != sent:
                    sent = version
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(jpg), jpg))
                time.sleep(0.02)
        except OSError:
            pass   # the viewer left


def serve(handler, port=8000):
    """Run a server in the background and print its address."""
    server = ThreadingHTTPServer(("0.0.0.0", port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:   # finds our address; sends nothing
        try:
            s.connect(("10.255.255.255", 1))
            host = s.getsockname()[0]
        except OSError:
            host = "localhost"
    print(f"open http://{host}:{server.server_port}/")
    return server


def handler(app):
    class CalibrationHandler(Handler):
        def do_GET(self):
            name = self.path.strip("/")
            if name == "":
                self.reply(PAGE.encode(), "text/html; charset=utf-8")
            elif name == "state":
                self.reply(app.state())
            elif name == "live":
                self.stream(lambda: app.jpg)
            elif name in app.saved:
                self.reply((app.folder / name).read_bytes(), "image/png")
            else:
                self.reply({"error": "not found"}, status=404)

        def do_POST(self):
            data, action = self.body(), self.path.strip("/")
            if action in ("capture", "delete", "move", "solve", "save"):
                self.reply({"status": getattr(app, action)(data)})
            else:
                self.reply({"error": "not found"}, status=404)
    return CalibrationHandler


PAGE = """<!DOCTYPE html><html><head><title>Lens calibration</title><style>
body { margin: 0; padding: 12px; display: grid; grid-template-columns: 3fr 2fr; gap: 12px; background: #222; color: #eee; font-family: sans-serif; }
img { width: 100%; }
#guide { font-size: 22px; background: #333; border-left: 4px solid #fc0; padding: 10px; margin: 8px 0; }
button { font-size: 15px; padding: 8px 14px; border-radius: 6px; border: 1px solid #666; background: #3a3a3a; color: #eee; }
#shots { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; align-content: start; font-size: 12px; }
</style></head><body>
<div>
  <img src="/live"><div id="guide"></div>
  <button onclick="act('capture')">Capture (space)</button>
  <button onclick="act('move', {by: -1})">previous shot</button> <button onclick="act('move', {by: 1})">skip shot</button>
  <button onclick="act('solve')">Solve</button> <button onclick="act('save')">Save to config</button>
  <p id="status"></p><p id="cover"></p><pre id="report"></pre>
</div>
<div id="shots"></div>
<script>
const $ = id => document.getElementById(id);
let shown = "";
async function act(action, data) {
  $("status").textContent = action == "solve" ? "solving, takes a few seconds..." : "...";
  $("status").textContent = (await (await fetch("/" + action, {method: "POST", body: JSON.stringify(data || {})})).json()).status;
  refresh();
}
async function refresh() {
  const s = await (await fetch("/state")).json();
  $("guide").innerHTML = `<b>${s.title}</b><br>${s.text}<br><small>Fill the yellow box with the board, hold still, then Capture.</small>`;
  $("cover").textContent = `corners near the image edges: ${s.outer} (want 100+). Blue dots: covered so far.`;
  $("report").textContent = s.report;
  if (s.images.join() != shown) {
    shown = s.images.join();
    $("shots").innerHTML = s.images.map(n => `<div><img src="/${n}">${n} <button onclick="act('delete', {name: '${n}'})">delete</button></div>`).join("");
  }
}
document.addEventListener("keydown", e => { if (e.code == "Space") { act("capture"); e.preventDefault(); } });
setInterval(refresh, 1000); refresh();
</script></body></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("camera", choices=["left", "right"])
    p.add_argument("--solve", action="store_true", help="solve the saved shots, without the page")
    args = p.parse_args()
    if args.solve:
        result, report = solve(ROOT / "calibration" / args.camera)
        print("\n".join(report))
        if result is None:
            raise SystemExit(1)
        print(save(args.camera, result))
        return
    app = App(args.camera)
    serve(handler(app))
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        app.camera.close()


if __name__ == "__main__":
    main()

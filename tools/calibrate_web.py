"""Guided lens calibration in a browser, for running on the Pi without a screen.

    python tools/calibrate_web.py left      # then open the printed address on the laptop
    python tools/calibrate_web.py right

Stop localization_test.py first (one program per camera). The page shows the live camera with
the checkerboard detected, a box where the next shot should go, and instructions for it. Space
or "Capture" saves the frame (only if the whole board is found) to calibration/<camera>/. Below
are the saved shots with delete buttons. "Solve" fits the lens model and reports the error near
the edges; "Save" writes it to config/camera_<camera>.yaml.

The guide asks for 33 shots: the board flat-on in every part of the image, then pushed into
corners and along edges, close and tilted, then far. Edges and corners matter most: that is
where the lens bends the image and where the old calibration was weakest.
"""

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import INNER, ROOT, calibrate, find_board, write_calibration  # noqa: E402

# (where in the image as [x0, y0, x1, y1] fractions, what to do)
_CELLS = {"top left": (0, 0), "top": (1, 0), "top right": (2, 0), "left": (0, 1), "middle": (1, 1),
          "right": (2, 1), "bottom left": (0, 2), "bottom": (1, 2), "bottom right": (2, 2)}


def _cell(name, grow=0.0):
    c, r = _CELLS[name]
    x0, y0, x1, y1 = c / 3, r / 3, (c + 1) / 3, (r + 1) / 3
    return [max(0, x0 - grow), max(0, y0 - grow), min(1, x1 + grow), min(1, y1 + grow)]


GUIDE = (
    [(_cell(n, 0.05), f"{n}: board flat, facing the camera, about 50 cm away (fills about this box)")
     for n in ("top left", "top", "top right", "left", "middle", "right", "bottom left", "bottom", "bottom right")]
    + [(_cell(n, 0.12), f"{n} corner: about 30 cm away, board pushed right into the corner (touching both edges), "
        f"tilted about 30 deg left/right")
       for n in ("top left", "top right", "bottom left", "bottom right")]
    + [(_cell(n, 0.12), f"{n} corner: about 30 cm away, touching both edges, tilted about 30 deg up/down")
       for n in ("top left", "top right", "bottom left", "bottom right")]
    + [([0, 0.15, 0.45, 0.85], "left edge: board touching the left edge of the image, tilted 30 deg"),
       ([0.55, 0.15, 1, 0.85], "right edge: board touching the right edge, tilted 30 deg"),
       ([0.15, 0, 0.85, 0.45], "top edge: board touching the top edge, tilted 30 deg"),
       ([0.15, 0.55, 0.85, 1], "bottom edge: board touching the bottom edge, tilted 30 deg")]
    + [([0.05, 0.05, 0.95, 0.95], f"close up (about 25 cm), filling most of the image, tilted 40 deg {d}")
       for d in ("left", "right", "up", "down")]
    + [(_cell(n, 0.0), f"{n}: far away (about 1 m, small), flat") for n in
       ("middle", "top left", "top right", "bottom left", "bottom right")]
    + [([0.2, 0.05, 0.8, 0.95], "board turned 90 deg (portrait), middle, about 40 cm"),
       ([0, 0.05, 0.45, 0.95], "board turned 90 deg, against the left edge"),
       ([0.55, 0.05, 1, 0.95], "board turned 90 deg, against the right edge")]
)


class App:
    def __init__(self, camera_id):
        from robot.vision.camera import Camera
        self.camera_id = camera_id
        self.dir = ROOT / "calibration" / camera_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cam = Camera(camera_id)
        self.lock = threading.Lock()
        self.live = None            # (frame image, corners or None) of the newest checked frame
        self.jpg = None
        self.saved = {}             # name -> corners (N, 2) of saved images, for the coverage dots
        self.report, self.result = [], None
        self.step = 0
        for p in sorted(self.dir.glob("img_*.png")):   # earlier shots, so you can carry on
            c = find_board(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
            self.saved[p.name] = None if c is None else c.reshape(-1, 2)
        self.step = self._next_step()
        threading.Thread(target=self._detect_loop, daemon=True).start()

    def _steps_done(self):
        return {int(m.group(1)) for n in self.saved if (m := re.match(r"img_\d+_s(\d+)\.png", n))}

    def _next_step(self):
        done = self._steps_done()
        return next((k for k in range(len(GUIDE)) if k not in done), len(GUIDE) - 1)

    def _detect_loop(self):
        while True:
            frame = self.cam.wait_new()
            if frame is None:
                continue
            corners = find_board(frame.image, fast=True)
            img = self._draw(frame.image, corners)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
            with self.lock:
                self.live = (frame.image, corners)
                if ok:
                    self.jpg = buf.tobytes()

    def _draw(self, gray, corners):
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        h, w = gray.shape
        with self.lock:
            saved = [c for c in self.saved.values() if c is not None]
            step = self.step
        for c in saved:   # coverage so far
            for u, v in c:
                cv2.circle(img, (int(u), int(v)), 2, (255, 150, 0), -1)
        x0, y0, x1, y1 = GUIDE[step][0]
        cv2.rectangle(img, (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1), (0, 220, 255), 2)
        if corners is not None:
            cv2.drawChessboardCorners(img, INNER, corners, True)
        cv2.putText(img, "board found" if corners is not None else "no board", (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 80) if corners is not None else (60, 60, 230), 2)
        return img

    # actions

    def capture(self):
        with self.lock:
            live = self.live
        if live is None:
            return "no camera image yet"
        gray = live[0].copy()
        corners = find_board(gray)   # full check on exactly this frame
        if corners is None:
            return "board not found in this frame: hold it still, the whole board in view"
        with self.lock:
            n = max([int(re.match(r"img_(\d+)", k).group(1)) for k in self.saved] + [-1]) + 1
            name = f"img_{n:03d}_s{self.step:02d}.png"
            cv2.imwrite(str(self.dir / name), gray)
            self.saved[name] = corners.reshape(-1, 2)
            self.step = self._next_step()
            self.result = None
        return f"saved {name}"

    def delete(self, name):
        if not re.fullmatch(r"img_\d+_s\d+\.png|img_\d+\.png", name):
            return "bad name"
        with self.lock:
            (self.dir / name).unlink(missing_ok=True)
            self.saved.pop(name, None)
            self.step = self._next_step()
            self.result = None
        return f"deleted {name}"

    def move_step(self, delta):
        with self.lock:
            self.step = (self.step + delta) % len(GUIDE)
        return f"shot {self.step + 1}"

    def solve(self):
        result, lines = calibrate(self.camera_id)
        with self.lock:
            self.result, self.report = result, lines
        return "solved" if result else "not solved: see the report"

    def save(self):
        with self.lock:
            result = self.result
        if result is None:
            return "solve first"
        return f"wrote {write_calibration(self.camera_id, result).name}. Restart the robot program to use it."

    def state(self):
        with self.lock:
            corners = [c for c in self.saved.values() if c is not None]
            h, w = (self.live[0].shape if self.live else (480, 640))
            outer = 0
            for c in corners:
                r = np.hypot(c[:, 0] - w / 2, c[:, 1] - h / 2) / np.hypot(w / 2, h / 2)
                outer += int((r > 0.7).sum())
            return dict(camera=self.camera_id, step=self.step, total=len(GUIDE), text=GUIDE[self.step][1],
                        done=sorted(self._steps_done()), images=sorted(self.saved, reverse=True),
                        found={k: v is not None for k, v in self.saved.items()},
                        outer=outer, report=self.report, solved=self.result is not None)


PAGE = """<html><head><style>
body{margin:0;background:#222;color:#eee;font-family:sans-serif;display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:12px;padding:12px;box-sizing:border-box}
img.live{width:100%;border:1px solid #444}
.guide{font-size:22px;line-height:1.35;background:#333;border-left:4px solid #fc0;padding:10px 12px;margin:8px 0}
button{font-size:15px;padding:8px 14px;margin:2px;border-radius:6px;border:1px solid #666;background:#3a3a3a;color:#eee}
button.big{background:#2a6;border-color:#4c8;font-size:18px}
#status{color:#aaa;margin:6px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.grid div{background:#2c2c2c;padding:4px;font-size:12px}
.grid img{width:100%}
pre{white-space:pre-wrap;background:#2c2c2c;padding:8px;font-size:13px}
</style></head><body>
<div>
  <img class="live" src="/stream">
  <div class="guide" id="guide"></div>
  <button class="big" onclick="act('capture')">Capture (space)</button>
  <button onclick="act('prev')">&#8592; previous shot</button>
  <button onclick="act('next')">skip shot &#8594;</button>
  <button onclick="act('solve')">Solve</button>
  <button onclick="act('save')">Save to config</button>
  <div id="status"></div>
  <div id="cover"></div>
  <pre id="report"></pre>
</div>
<div><h3>Saved shots (newest first)</h3><div class="grid" id="gallery"></div></div>
<script>
function act(a, extra) {
  document.getElementById("status").textContent = a === "solve" ? "solving (takes a few seconds)..." : "...";
  fetch("/" + a, {method: "POST", body: JSON.stringify(extra || {})}).then(r => r.json())
    .then(j => { document.getElementById("status").textContent = j.status; refresh(); });
}
document.addEventListener("keydown", e => { if (e.code === "Space") { act("capture"); e.preventDefault(); } });
let shown = "";
function refresh() {
  fetch("/state").then(r => r.json()).then(s => {
    document.getElementById("guide").innerHTML = `<b>${s.camera} camera &middot; shot ${s.step + 1} of ${s.total}</b> ` +
      `(${s.done.length} done)<br>${s.text}<br><small>Put the board inside the yellow box. Hold still, then Capture.</small>`;
    document.getElementById("cover").textContent = `corners near the image edges: ${s.outer} (want 100+). Blue dots on the image = coverage so far.`;
    document.getElementById("report").textContent = s.report.join("\\n");
    const key = s.images.join(",");
    if (key !== shown) {
      shown = key;
      document.getElementById("gallery").innerHTML = s.images.map(n =>
        `<div><img src="/thumb/${n}?${Date.now()}"><br>${n}${s.found[n] ? "" : " (no board!)"}<br>` +
        `<button onclick="act('delete', {name: '${n}'})">delete</button></div>`).join("");
    }
  });
}
setInterval(refresh, 1000); refresh();
</script></body></html>"""


def make_handler(app):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(PAGE.encode(), "text/html")
            elif self.path == "/state":
                self._send(json.dumps(app.state()).encode(), "application/json")
            elif self.path.startswith("/thumb/"):
                name = self.path[7:].split("?")[0]
                img = cv2.imread(str(app.dir / name)) if re.fullmatch(r"img_[\w]+\.png", name) else None
                if img is None:
                    self.send_error(404)
                    return
                ok, buf = cv2.imencode(".jpg", cv2.resize(img, (240, 180)), [cv2.IMWRITE_JPEG_QUALITY, 70])
                self._send(buf.tobytes(), "image/jpeg")
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                last = None
                try:
                    while True:
                        with app.lock:
                            jpg = app.jpg
                        if jpg is not None and jpg is not last:
                            last = jpg
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.05)
                except OSError:
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                args = json.loads(body or b"{}")
            except ValueError:
                args = {}
            route = {"/capture": app.capture, "/solve": app.solve, "/save": app.save,
                     "/next": lambda: app.move_step(1), "/prev": lambda: app.move_step(-1),
                     "/delete": lambda: app.delete(str(args.get("name", "")))}.get(self.path)
            if route is None:
                self.send_error(404)
                return
            self._send(json.dumps({"status": route()}).encode(), "application/json")

    return H


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("left", "right"):
        raise SystemExit("usage: python tools/calibrate_web.py left|right")
    from robot.debug.web_preview import _local_ip
    app = App(sys.argv[1])
    server = ThreadingHTTPServer(("0.0.0.0", 8000), make_handler(app))
    server.daemon_threads = True
    print(f"calibration page: http://{_local_ip()}:8000/   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.cam.close()


if __name__ == "__main__":
    main()

"""Live preview in a browser: the robot and the tags on a map, next to the left and right camera.

From the robot/ folder:
    python -m localization.preview --drive     drive with WASD in the browser (instead of main.py)
    python -m localization.preview             cameras only, no Arduino; move the robot by hand
Inside another program: Localization(wheel_radius, preview=True). WASD does nothing there.
"""

import argparse
import math
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

FORWARD, TURN = 0.2, math.radians(35)   # WASD speeds: m/s, rad/s. Wheels can't run slower than about 0.12 m/s
KEYS_EXPIRE_S = 0.4   # the page repeats held keys every 0.1 s; if that stops, so does the robot

SIZE = 960   # map width and height (px), as tall as both camera pictures together
GREEN, YELLOW, GRAY, WHITE, BLUE, ORANGE, PINK, RED = (80, 220, 80), (0, 220, 255), (140, 140, 140), (235, 235, 235), (255, 170, 60), (0, 120, 255), (220, 90, 255), (70, 70, 255)   # BGR


PAGE = b"""<!DOCTYPE html><title>Robot preview</title>
<body style="margin:0; background:#222">
<img src="/live" style="width:100%; height:100vh; object-fit:contain">
<div style="position:fixed; left:8px; bottom:6px; font:12px sans-serif; color:#aaa; opacity:.6">exposure SLIDERS</div>
<script>
const held = new Set();
let busy = false, again = false;
async function send() {
  if (busy) { again = true; return; }       // one at a time, so a stop can't be overtaken
  busy = true;
  try { await fetch("/keys", {method: "POST", body: [...held].join("")}); } catch {}
  busy = false;
  if (again) { again = false; send(); }
}
function release() { if (held.size) { held.clear(); send(); } }
const key = e => ({KeyW: "w", KeyA: "a", KeyS: "s", KeyD: "d"})[e.code];
onkeydown = e => {
  if (e.ctrlKey || e.metaKey || e.code == "Space") return release();
  if (key(e) && !e.repeat) { held.add(key(e)); send(); }
};
onkeyup = e => { if (held.delete(key(e))) send(); };
onblur = release;                           // key releases in another window are never seen
setInterval(() => held.size && send(), 100);
function expose(input) {                    // the slider was let go, or a number typed (Enter)
  const [slider, number] = input.parentElement.children;
  slider.value = number.value = Math.min(90, Math.max(1, Math.round(input.value || slider.value)));
  fetch("/exposure", {method: "POST", body: slider.name + " " + slider.value});
}
</script>"""
SLIDER = """<span>&nbsp; {0} <input type=range name={0} min=1 max=90 value={1} style="width:90px; height:10px"
oninput="this.nextElementSibling.value = this.value" onchange="expose(this)">
<input type=number min=1 max=90 value={1} style="width:40px; font:inherit; color:inherit; background:#333; border:0"
onchange="expose(this)"></span>"""


def start_preview(localization, port=8000):
    """Serve the preview in the background and print its address."""
    class Page(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, content, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self):
            """/keys: the keys held right now, like "wa". drive() reads them. /exposure: like "left 60"."""
            body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode(errors="replace")
            if self.path == "/exposure":
                camera, value = body.split()
                next(c for c in localization.tags.cameras if c.camera_id == camera).set_exposure(int(value))
            else:
                localization.keys = (body, time.monotonic())
            self.reply(b"", "text/plain")

        def do_GET(self):
            if self.path == "/":
                sliders = "".join(SLIDER.format(c.camera_id, c.exposure) for c in localization.tags.cameras)
                return self.reply(PAGE.replace(b"SLIDERS", sliders.encode()), "text/html")
            if self.path != "/live":
                return self.send_error(404)
            self.send_response(200)   # an endless picture: each JPEG replaces the one before
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpg = cv2.imencode(".jpg", draw(localization), [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(jpg), jpg))
                    time.sleep(0.1)
            except OSError:
                pass   # the browser was closed

    server = ThreadingHTTPServer(("0.0.0.0", port), Page)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:   # finds our address; sends nothing
        try:
            s.connect(("10.255.255.255", 1))
            host = s.getsockname()[0]
        except OSError:
            host = "localhost"
    print(f"Preview: http://{host}:{port}/")


def draw(loc):
    seen = [d for d in list(loc.seen.values()) if time.monotonic() - d.t < 0.5]
    cameras = [draw_camera(cam, seen, loc.tag_map) for cam in loc.tags.cameras]
    return np.hstack([draw_map(loc, {d.tag_id for d in seen}), np.vstack(cameras)])


def draw_camera(cam, seen, tag_map):
    """The picture with its tags outlined: green if on the map, yellow if not yet."""
    frame = cam.latest()
    img = np.zeros((480, 640, 3), np.uint8) if frame is None else cv2.cvtColor(frame.image, cv2.COLOR_GRAY2BGR)
    for d in seen:
        if d.camera_id == cam.camera_id:
            color = GREEN if d.tag_id in tag_map else YELLOW
            cv2.polylines(img, [d.corners.astype(np.int32)], True, color, 2)
            text(img, str(d.tag_id), d.corners.max(axis=0), color)
    text(img, cam.camera_id, (10, 28), WHITE)
    return cv2.resize(img, (640, SIZE // 2))


def draw_map(loc, in_view):
    """From above, forward from the start is up. Green tags are in view, gray ones aren't.
    Yellow circles: roughly where each camera saw a tag that isn't on the map yet.
    Blue: where the robot went. Pink, while drawing the arrow: the same from the encoders and IMU alone.
    White line: the path to paint. Orange: the paint so far, and a ring at the sprayer."""
    x, y, th = loc.position()
    tags, rough = list(loc.tag_map.tags.values()), loc.rough_tags()
    path = loc.visualizer.path if loc.visualizer else []
    trail = list(loc.trail)[::10]
    points = np.array([(0, 0), (x, y), *path, *(p[2:] for p in trail if path), *((t.x, t.y) for t in tags), *rough.values()])
    low, high = points.min(axis=0), points.max(axis=0)
    center, scale = (low + high) / 2, SIZE / (max(3.0, *(high - low)) + 1.0)   # px per m
    px = lambda p: (int(SIZE / 2 - (p[1] - center[1]) * scale), int(SIZE / 2 - (p[0] - center[0]) * scale))

    img = np.full((SIZE, SIZE, 3), 30, np.uint8)
    reach = int(SIZE / scale) + 2
    for k in range(-reach, reach + 1):   # 1 m grid
        gx, gy = round(center[0]) + k, round(center[1]) + k
        cv2.line(img, px((gx, center[1] - reach)), px((gx, center[1] + reach)), (55, 55, 55))
        cv2.line(img, px((center[0] - reach, gy)), px((center[0] + reach, gy)), (55, 55, 55))
    cv2.drawMarker(img, px((0, 0)), GRAY, cv2.MARKER_CROSS, 20, 2)

    for t in tags:
        color = GREEN if t.id in in_view else GRAY
        c, s, half = math.cos(t.yaw), math.sin(t.yaw), loc.tag_map.tag_size / 2
        cv2.line(img, px((t.x - half * s, t.y + half * c)), px((t.x + half * s, t.y - half * c)), color, 5)
        cv2.line(img, px((t.x, t.y)), px((t.x + 0.12 * c, t.y + 0.12 * s)), color, 2)   # the way it faces
        text(img, str(t.id), px((t.x - 0.15 * c, t.y - 0.15 * s)), color)

    for (tag_id, camera), p in rough.items():
        cv2.circle(img, px(p), 8, YELLOW, 2)
        text(img, f"{tag_id} {camera}", (px(p)[0] + 12, px(p)[1] + (-6 if camera == "left" else 18)), YELLOW)

    if path:
        cv2.polylines(img, [np.array([px(p) for p in path], np.int32)], False, WHITE, 1, cv2.LINE_AA)
    if loc.visualizer and loc.visualizer.sprayer_position:
        for p in list(loc.visualizer.paint):
            cv2.circle(img, px(p), 3, ORANGE, -1)
        cv2.circle(img, px(loc.visualizer.sprayer_position), 7, ORANGE, 2)

    for k, color in ((2, PINK), (0, BLUE)) if path else ((0, BLUE),):
        cv2.polylines(img, [np.array([px(p[k:]) for p in trail], np.int32).reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)
    c, s, b = math.cos(th), math.sin(th), loc.body
    body = [px((x + c * f - s * l, y + s * f + c * l)) for f, l in (
        (b["front"], b["left"]), (b["front"], b["right"]), (b["back"], b["right"]), (b["back"], b["left"]))]
    cv2.polylines(img, [np.array(body, np.int32)], True, BLUE, 2, cv2.LINE_AA)
    cv2.arrowedLine(img, px((x, y)), px((x + 0.4 * c, y + 0.4 * s)), BLUE, 2, cv2.LINE_AA, tipLength=0.25)

    status = f"x {x:+.2f} m   y {y:+.2f} m   heading {math.degrees(th):+.1f} deg" if tags else "hold still, measuring the tags"
    text(img, status, (12, 30), WHITE)
    for k, (name, ok) in enumerate(loc.sensors.items()):
        text(img, f"{name}: {'OK' if ok else 'FAILED'}", (SIZE - 220, 30 + 28 * k), GREEN if ok else RED)
    if trail and path:
        text(img, f"encoders + IMU alone: {100 * math.dist(trail[-1][:2], trail[-1][2:]):.0f} cm away", (12, 58), PINK)
    return img


def text(img, string, at, color):
    cv2.putText(img, string, (int(at[0]), int(at[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def drive(port):
    """WASD driving through TagNavigator, which has the Arduino and the localization."""
    from tag_navigator import TagNavigator

    nav = TagNavigator(port, spray_enabled=False)
    loc, half_track = nav.localization, nav._track / 2
    if not loc.preview:
        start_preview(loc)
    try:
        while True:
            keys, t = loc.keys
            if not nav.check() or time.monotonic() - t > KEYS_EXPIRE_S:   # raises if the Arduino or a motor driver has a problem
                keys = ""
            forward = FORWARD * (("w" in keys) - ("s" in keys))
            turn = TURN * (("a" in keys) - ("d" in keys))
            nav.set_velocity(forward - turn * half_track, forward + turn * half_track)
            time.sleep(0.02)
    finally:
        nav.close()   # stops the motors


def watch():
    from .localization import Localization

    loc = Localization(wheel_radius=1.0, preview=True)   # no odometry here, so the radius doesn't matter
    loc.cfg.update(unsensed_xy_std=0.03, unsensed_heading_std=0.05)   # it may be moved by hand: lean on the tags
    while True:
        time.sleep(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="python -m localization.preview")
    p.add_argument("--drive", action="store_true", help="drive with WASD in the browser")
    p.add_argument("--port", default="COM3" if sys.platform == "win32" else "/dev/ttyACM0", help="the Arduino's serial port")
    args = p.parse_args()
    try:
        drive(args.port) if args.drive else watch()
    except KeyboardInterrupt:
        pass

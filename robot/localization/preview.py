"""Live preview in a browser: the robot and the tags on a map, next to the left and right camera.

On its own, from the robot/ folder:      python -m localization.preview
Inside the robot's program, which then keeps the cameras: Localization(wheel_radius, preview=True)
"""

import math
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

SIZE = 960   # map width and height (px), as tall as both camera pictures together
GREEN, YELLOW, GRAY, WHITE, BLUE = (80, 220, 80), (0, 220, 255), (140, 140, 140), (235, 235, 235), (255, 170, 60)   # BGR


def start_preview(localization, port=8000):
    """Serve the preview in the background and print its address."""
    trail = deque(maxlen=2000)

    class Page(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            """An endless picture: each JPEG replaces the one before."""
            if self.path != "/":
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpg = cv2.imencode(".jpg", draw(localization, trail), [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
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


def draw(loc, trail):
    seen = [d for d in list(loc.seen.values()) if time.monotonic() - d.t < 0.5]
    cameras = [draw_camera(cam, seen, loc.tag_map) for cam in loc.tags.cameras]
    return np.hstack([draw_map(loc, {d.tag_id for d in seen}, trail), np.vstack(cameras)])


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


def draw_map(loc, in_view, trail):
    """From above, forward from the start is up. Green tags are in view, gray ones aren't."""
    x, y, th = loc.position()
    trail.append((x, y))
    tags = list(loc.tag_map.tags.values())
    points = np.array([(0, 0), (x, y), *((t.x, t.y) for t in tags)])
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

    cv2.polylines(img, [np.array([px(p) for p in trail], np.int32)], False, BLUE, 1, cv2.LINE_AA)
    c, s = math.cos(th), math.sin(th)
    body = [px((x + c * f - s * l, y + s * f + c * l)) for f, l in ((.25, .3), (.25, -.3), (-.15, -.3), (-.15, .3))]
    cv2.polylines(img, [np.array(body, np.int32)], True, BLUE, 2, cv2.LINE_AA)
    cv2.arrowedLine(img, px((x, y)), px((x + 0.4 * c, y + 0.4 * s)), BLUE, 2, cv2.LINE_AA, tipLength=0.25)

    status = f"x {x:+.2f} m   y {y:+.2f} m   heading {math.degrees(th):+.1f} deg" if tags else "hold still, measuring the tags"
    text(img, status, (12, 30), WHITE)
    return img


def text(img, string, at, color):
    cv2.putText(img, string, (int(at[0]), int(at[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


if __name__ == "__main__":
    from .localization import Localization

    loc = Localization(wheel_radius=1.0, preview=True)   # no odometry here, so the radius doesn't matter
    loc.cfg.update(unsensed_xy_std=0.03, unsensed_heading_std=0.05)   # it may be moved by hand: lean on the tags
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass

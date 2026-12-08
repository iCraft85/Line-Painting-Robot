"""Live view of images in a browser, for when the Pi has no screen (running over SSH).

    preview = WebPreview(8000)
    preview.show("left", image)   # call every frame
    # then open http://<pi-ip>:8000/ on the laptop
"""

import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


class WebPreview:
    def __init__(self, port=8000):
        self._jpegs = {}  # stream name -> latest JPEG bytes
        self._lock = threading.Lock()
        server = ThreadingHTTPServer(("0.0.0.0", port), _make_handler(self))
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"preview: http://{_local_ip()}:{port}/")

    def show(self, name, image):
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self._lock:
                self._jpegs[name] = jpg.tobytes()

    def _get(self, name):
        with self._lock:
            return self._jpegs.get(name)

    def _names(self):
        with self._lock:
            return sorted(self._jpegs)


def _make_handler(preview):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            name = self.path.strip("/")
            if not name:
                self._send_index()
            elif preview._get(name) is None:
                self.send_error(404)
            else:
                self._send_stream(name)

        def _send_index(self):
            imgs = "".join(f'<div><h3>{n}</h3><img src="/{n}"></div>' for n in preview._names())
            body = ("<html><body style='background:#222;color:#eee;font-family:sans-serif;"
                    f"display:flex;gap:16px;flex-wrap:wrap'>{imgs}</body></html>").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_stream(self, name):
            # MJPEG: one long response where each part replaces the previous image
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpg = preview._get(name)
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def _local_ip():
    """IP address of this machine on the local network (no traffic is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "localhost"

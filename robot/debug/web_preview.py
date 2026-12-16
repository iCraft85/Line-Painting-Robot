"""Live view of images in a browser, for when the Pi has no screen (running over SSH).

    preview = WebPreview(8000)
    preview.show("left", image)   # call every frame
    # then open http://<pi-ip>:8000/ on the laptop

With on_command, the page also gets driving controls (WASD / arrows / buttons). While a
control is pressed or released the page POSTs {"forward": m/s, "turn": rad/s} to /cmd at once,
and repeats it ten times a second while held; on_command receives that dict and returns a short
status string shown on the page.

With on_test, the page also gets a tests panel: each button POSTs {"action": name} to /test
and on_test(name) returns a status string (see robot/debug/bench_tests.py).

With on_exposure, the page also gets an exposure slider per camera: on release it POSTs
{"camera": id, "value": n} to /exposure (v4l2 units of 100 us), and on_exposure(id, n) returns
a status string. exposure: {camera id: starting value}.

Images are JPEG-encoded in the server threads, only when a viewer needs a new one, and each
stream sends a frame only when it changed: resending old frames over Wi-Fi backs up the
connection, so the video (and the drive commands sharing the link) fall behind.
"""

import json
import math
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


class WebPreview:
    def __init__(self, port=8000, on_command=None, on_exposure=None, exposure=None, on_test=None):
        self.on_command, self.on_test = on_command, on_test
        self.on_exposure, self.exposure = on_exposure, exposure or {}
        self._images = {}  # stream name -> [version, image, JPEG bytes or None until encoded]
        self._lock = threading.Lock()
        server = ThreadingHTTPServer(("0.0.0.0", port), _make_handler(self))
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"preview: http://{_local_ip()}:{port}/")

    def show(self, name, image):
        """Publish a new image (not copied: don't draw on it afterwards)."""
        with self._lock:
            version = self._images[name][0] + 1 if name in self._images else 0
            self._images[name] = [version, image, None]

    def _get(self, name):
        """(version, JPEG bytes) of the latest image, or None if there is none."""
        with self._lock:
            entry = self._images.get(name)
            if entry is None:
                return None
            version, image, jpg = entry
        if jpg is None:
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])   # outside the lock
            if not ok:
                return None
            jpg = buf.tobytes()
            with self._lock:
                if self._images[name][0] == version:
                    self._images[name][2] = jpg
        return version, jpg

    def _names(self):
        with self._lock:
            return sorted(self._images)


def _make_handler(preview):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"   # keep-alive: drive commands reuse one connection
        disable_nagle_algorithm = True  # else each small reply waits ~40 ms for a TCP ack

        def log_message(self, *args):
            pass

        def do_POST(self):
            handler = {"/cmd": preview.on_command, "/exposure": preview.on_exposure,
                       "/test": preview.on_test}.get(self.path)
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))   # always read it (keep-alive)
            if handler is None:
                self.send_error(404)
                return
            try:
                cmd = json.loads(body or b"{}")
                if self.path == "/cmd":
                    forward, turn = float(cmd.get("forward", 0.0)), float(cmd.get("turn", 0.0))
                    if not (math.isfinite(forward) and math.isfinite(turn)):
                        raise ValueError("not a number")   # NaN would get past the speed clamps
                    status = handler({"forward": forward, "turn": turn})
                elif self.path == "/test":
                    status = handler(str(cmd["action"]))
                else:
                    value = float(cmd["value"])
                    if not math.isfinite(value):
                        raise ValueError("not a number")
                    status = handler(str(cmd["camera"]), value)
            except (ValueError, TypeError, AttributeError, KeyError):   # not JSON, or not the right object
                self.send_error(400)
                return
            body = json.dumps({"status": status}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            name = self.path.strip("/")
            if not name:
                self._send_index()
            elif preview._get(name) is None:
                self.send_error(404)
            else:
                self._send_stream(name)

        def _send_index(self):
            # Fill the window without scrolling. With a "map" stream: map on the left at full
            # height, the other streams stacked on the right. Otherwise: one row.
            names = preview._names()
            others = [n for n in names if n != "map"]
            order = (["map"] if "map" in names else []) + others
            controls = ((_CONTROLS if preview.on_command is not None else "")
                        + (_EXPOSURE.replace("{SLIDERS}", "".join(
                               _SLIDER.replace("{CAM}", c).replace("{VAL}", str(int(v)))
                               for c, v in preview.exposure.items()))
                           if preview.on_exposure is not None else "")
                        + (_TESTS if preview.on_test is not None else ""))
            imgs = "".join(f'<figure class="{"map" if n == "map" else ""}"><figcaption>{n}</figcaption>'
                           f'<img src="/{n}">{controls if n == order[0] else ""}</figure>' for n in order)
            if "map" in names and others:
                layout = (f"display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);"
                          f"grid-template-rows:repeat({len(others)},minmax(0,1fr))")
            else:
                layout = f"display:grid;grid-template-columns:repeat({len(names)},minmax(0,1fr))"
            style = ("html,body{margin:0;height:100%;background:#222;color:#eee;font-family:sans-serif}"
                     f"body{{{layout};gap:8px;padding:8px;box-sizing:border-box;height:100vh}}"
                     "figure{margin:0;min-height:0;display:flex;flex-direction:column}"
                     "figure.map{grid-row:1/-1}"
                     "figcaption{font-size:14px;margin-bottom:4px}"
                     "img{flex:1;min-height:0;width:100%;object-fit:contain}"
                     + (_CONTROLS_CSS if controls else ""))
            body = f"<html><head><style>{style}</style></head><body>{imgs}</body></html>".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_stream(self, name):
            # MJPEG: one long response where each part replaces the previous image
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")   # the stream ends when the connection does
            self.end_headers()
            self.close_connection = True
            sent = None
            try:
                while True:
                    latest = preview._get(name)
                    if latest is not None and latest[0] != sent:
                        sent, jpg = latest
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        self.wfile.flush()
                    time.sleep(0.02)
            except (BrokenPipeError, ConnectionResetError, OSError):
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


_CONTROLS_CSS = (
    ".drive{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:8px 0;font-size:14px}"
    ".pad{display:grid;grid-template-columns:repeat(3,44px);grid-template-rows:repeat(2,44px);gap:4px}"
    ".pad button{font-size:18px;border-radius:6px;border:1px solid #666;background:#333;color:#eee;"
    "touch-action:none;user-select:none}"
    ".pad button.on{background:#2a6;border-color:#4c8}"
    "#stop{height:92px;width:92px;border-radius:50%;border:none;background:#c33;color:#fff;"
    "font-size:18px;font-weight:bold}"
    ".drive label{display:flex;flex-direction:column;gap:2px}"
    "#drivestatus{min-width:16em;color:#aaa}"
    ".tests button{padding:6px 10px;border-radius:6px;border:1px solid #666;background:#333;color:#eee}"
    "#teststatus,#expstatus{color:#aaa}"
    ".tests button.confirm{background:#a60;border-color:#fc6;font-weight:bold}"
)

_CONTROLS = """
<div class="drive">
  <div class="pad">
    <span></span><button data-k="w">&#9650;</button><span></span>
    <button data-k="a">&#9664;</button><button data-k="s">&#9660;</button><button data-k="d">&#9654;</button>
  </div>
  <button id="stop">STOP</button>
  <label>speed <span><input id="spd" type="range" min="0.15" max="0.5" step="0.05" value="0.15"> <b id="spdv"></b> m/s</span></label>
  <label>turn <span><input id="trn" type="range" min="30" max="90" step="5" value="30"> <b id="trnv"></b> deg/s</span></label>
  <div id="drivestatus">WASD / arrows / buttons: hold to drive. Space or STOP: stop.</div>
</div>
<script>
const held = {};
// e.code is the physical key, so Shift or Caps Lock can't turn a release into a different key
const keyMap = {KeyW:"w", ArrowUp:"w", KeyS:"s", ArrowDown:"s", KeyA:"a", ArrowLeft:"a", KeyD:"d", ArrowRight:"d"};
const spd = document.getElementById("spd"), trn = document.getElementById("trn");
function labels() {
  document.getElementById("spdv").textContent = (+spd.value).toFixed(2);
  document.getElementById("trnv").textContent = trn.value;
}
spd.oninput = trn.oninput = labels; labels();
function show() {
  document.querySelectorAll(".pad button").forEach(b => b.classList.toggle("on", !!held[b.dataset.k]));
}
function stopAll() { for (const k in held) held[k] = false; show(); send.moving = true; send(); }
function setKey(k, on) {               // send at once on a change, not at the next tick
  if (!!held[k] === on) return;        // key auto-repeat: nothing changed
  held[k] = on; show(); send.moving = true; send();
}
document.addEventListener("keydown", e => {
  if (e.code === "Space") { stopAll(); e.preventDefault(); return; }
  if (e.metaKey || e.ctrlKey) { stopAll(); return; }   // shortcuts; macOS drops keyups while Cmd is down
  const k = keyMap[e.code]; if (k) { setKey(k, true); e.preventDefault(); }
});
document.addEventListener("keyup", e => { const k = keyMap[e.code]; if (k) setKey(k, false); });
// Switching windows while a key is held would miss its release: stop. Otherwise send nothing,
// so switching windows doesn't cancel a test that is running on its own.
window.addEventListener("blur", () => { if (Object.values(held).some(v => v)) stopAll(); });
document.querySelectorAll(".pad button").forEach(b => {
  b.addEventListener("pointerdown", e => { b.setPointerCapture(e.pointerId); setKey(b.dataset.k, true); });
  ["pointerup", "pointercancel", "lostpointercapture"].forEach(ev =>
    b.addEventListener(ev, () => setKey(b.dataset.k, false)));
});
document.getElementById("stop").onclick = stopAll;
function send() {
  const f = (held.w ? 1 : 0) - (held.s ? 1 : 0), t = (held.a ? 1 : 0) - (held.d ? 1 : 0);
  if (!f && !t && !send.moving) return;          // idle: nothing to say (the robot stops on its own)
  send.moving = !!(f || t);
  const body = JSON.stringify({forward: f * spd.value, turn: t * trn.value * Math.PI / 180});
  if (send.busy) { send.next = body; return; }   // one request at a time, so a stop can't overtake a go
  post(body);
}
function post(body) {
  send.busy = true;
  fetch("/cmd", {method: "POST", body})
    .then(r => r.json()).then(j => document.getElementById("drivestatus").textContent = j.status)
    .catch(() => document.getElementById("drivestatus").textContent = "no connection to the robot")
    .finally(() => {
      send.busy = false;
      if (send.next) { const b = send.next; send.next = null; post(b); }   // newest command only
    });
}
setInterval(send, 100);
</script>
"""

_EXPOSURE = """
<div class="drive">
  {SLIDERS}
  <div id="expstatus">longer = brighter, but blurs when moving; over ~16 ms lowers the frame rate</div>
</div>
<script>
document.querySelectorAll(".exp").forEach(exp => {
  const label = () => exp.parentElement.querySelector("b").textContent = (exp.value / 10).toFixed(1);
  exp.oninput = label; label();
  exp.onchange = () =>   // on release, not while dragging
    fetch("/exposure", {method: "POST", body: JSON.stringify({camera: exp.dataset.cam, value: +exp.value})})
      .then(r => r.json()).then(j => document.getElementById("expstatus").textContent = j.status)
      .catch(() => document.getElementById("expstatus").textContent = "no connection to the robot");
});
</script>
"""

_SLIDER = ('<label>{CAM} exposure <span><input class="exp" data-cam="{CAM}" type="range" min="5" max="300" '
           'step="5" value="{VAL}"> <b></b> ms</span></label>')

_TESTS = """
<div class="drive tests">
  <b>tests</b>
  <button data-a="localize">localize (360)</button>
  <button data-a="resetmap">reset map</button>
  <button data-a="origin">mark origin</button>
  <button data-a="still">still 30 s</button>
  <button data-a="fwd1">forward 1 m</button>
  <button data-a="fwd2">forward 2 m</button>
  <button data-a="back2">back 2 m</button>
  <button data-a="spinl">spin 360 left</button>
  <button data-a="spinr">spin 360 right</button>
  <button data-a="goorigin">go to origin</button>
  <button data-a="path:waypoints">paint arrow</button>
  <button data-a="mason">Mason's arrow</button>
  <button data-a="stop">stop test</button>
  <div id="teststatus">results show on the map and go into tests.csv</div>
</div>
<script>
const testButtons = document.querySelectorAll(".tests button");
testButtons.forEach(b => b.dataset.label = b.textContent);
testButtons.forEach(b => b.onclick = () =>
  fetch("/test", {method: "POST", body: JSON.stringify({action: b.dataset.a})})
    .then(r => r.json()).then(j => {
      document.getElementById("teststatus").textContent = j.status;
      testButtons.forEach(o => { o.textContent = o.dataset.label; o.classList.remove("confirm"); });
      if (j.status.startsWith("preview")) {     // first click shows the path: the second one starts it
        b.textContent = "CONFIRM " + b.dataset.label; b.classList.add("confirm");
        setTimeout(() => { b.textContent = b.dataset.label; b.classList.remove("confirm"); }, 30000);
      }
    })
    .catch(() => document.getElementById("teststatus").textContent = "no connection to the robot"));
</script>
"""


# server.py
#
# Serves the live avatar page and streams the fatigue value to it.
#
#   python3 avatar_live/server.py          # standalone, for a browser check
#
# From the capture app:
#
#   from avatar_live.server import AvatarServer
#   srv = AvatarServer(); srv.start()
#   srv.update(fatigue=F_avatar, state="squat")
#
# Server-sent events rather than a WebSocket. The traffic is one-way -- the app
# tells the page what the fatigue is and the page never answers -- and SSE needs
# nothing beyond the standard library, so the capture environment gains no new
# dependency for this.

from __future__ import annotations

import json
import os
import queue
import threading
import time
import subprocess
import tempfile
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))

# Idle clients are dropped rather than queued indefinitely: a browser tab left
# open on a paused laptop must not grow an unbounded backlog of stale values.
CLIENT_QUEUE_MAX = 8
KEEPALIVE_S = 15.0


CHROME_MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def open_page(url: str) -> str:
    """
    Open the avatar page in its own window, ready to run.

    Chrome is launched in app mode -- no tabs, no address bar -- so the
    participant sees the avatar and nothing else. Two flags matter:

      --autoplay-policy   lets the breathing start without anyone clicking.
                          The page still shows its click-to-start gate if this
                          is refused, so a silent session is never possible.
      --user-data-dir     a throwaway profile. Custom flags are ignored if
                          Chrome is already running with the normal profile,
                          and a separate one also keeps the participant screen
                          clear of the researcher's tabs and extensions.

    Falls back to the default browser, where a click will be needed.
    """
    if os.path.exists(CHROME_MAC):
        profile = os.path.join(tempfile.gettempdir(), "oak-avatar-chrome")
        try:
            subprocess.Popen(
                [CHROME_MAC,
                 "--app=%s" % url,
                 "--user-data-dir=%s" % profile,
                 "--autoplay-policy=no-user-gesture-required",
                 "--window-size=1180,820",
                 "--no-first-run", "--no-default-browser-check"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return "chrome"
        except OSError:
            pass
    webbrowser.open(url)
    return "default browser (you will need to click once to start the sound)"


class _Hub:
    """Fan-out of the latest state to every connected page."""

    def __init__(self):
        self._lock = threading.Lock()
        self._clients: list[queue.Queue] = []
        self._state = {"fatigue": 0.0, "state": "squat", "phase": None}
        self._frame: bytes | None = None
        self._frame_seq = 0

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=CLIENT_QUEUE_MAX)
        with self._lock:
            self._clients.append(q)
            snapshot = dict(self._state)
        q.put(snapshot)          # new tab gets the current value immediately
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def set_frame(self, jpeg: bytes) -> None:
        with self._lock:
            self._frame = jpeg
            self._frame_seq += 1

    def frame(self) -> tuple:
        with self._lock:
            return self._frame, self._frame_seq

    def publish(self, **fields) -> None:
        with self._lock:
            self._state.update({k: v for k, v in fields.items() if v is not None})
            payload = dict(self._state)
            targets = list(self._clients)
        for q in targets:
            try:
                q.put_nowait(payload)
            except queue.Full:
                pass             # a page that cannot keep up simply skips values


class _Handler(SimpleHTTPRequestHandler):
    hub: _Hub = None            # set by AvatarServer

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def log_message(self, fmt, *args):
        pass                     # the capture app's stdout stays readable

    def end_headers(self):
        # The page is edited between runs and a stale cached copy looks exactly
        # like a feature that does not work. Never cache it.
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/events":
            return self._events()
        if path == "/camera.mjpg":
            return self._camera()
        if path == "/debug":
            # The page reporting a value back for verification. Headless
            # Chrome's --dump-dom races the module's top-level await, so a
            # request is the reliable way to get a number out of the page.
            from urllib.parse import parse_qs, urlparse
            msg = parse_qs(urlparse(self.path).query).get("msg", [""])[0]
            print("[page] %s" % msg, flush=True)
            self.send_response(204)
            self.end_headers()
            return
        return super().do_GET()

    def _camera(self):
        """
        Motion JPEG stream of the front camera.

        An <img> tag consumes this natively, so the page needs no video
        decoding code and the frames land behind the avatar with the browser
        doing the compositing. Only whole new frames are sent -- a client that
        connects between frames waits rather than being fed a duplicate.
        """
        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last = -1
        try:
            while True:
                buf, seq = self.hub.frame()
                if buf is None or seq == last:
                    time.sleep(0.01)
                    continue
                last = seq
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 b"Content-Length: "
                                 + str(len(buf)).encode() + b"\r\n\r\n")
                self.wfile.write(buf)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        q = self.hub.subscribe()
        try:
            while True:
                try:
                    payload = q.get(timeout=KEEPALIVE_S)
                    chunk = "data: %s\n\n" % json.dumps(payload)
                except queue.Empty:
                    chunk = ": keepalive\n\n"
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass                 # tab closed
        finally:
            self.hub.unsubscribe(q)


class AvatarServer:
    """Background HTTP + SSE server for the avatar page."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8765):
        self.hub = _Hub()
        handler = type("_BoundHandler", (_Handler,), {"hub": self.hub})
        self._httpd = ThreadingHTTPServer((host, port), handler)
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None
        self.url = "http://%s:%d/index.html" % (host, self._httpd.server_port)

    def start(self) -> str:
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        daemon=True)
        self._thread.start()
        return self.url

    def set_frame(self, jpeg: bytes) -> None:
        """Hand the page a new camera frame, already JPEG-encoded."""
        self.hub.set_frame(jpeg)

    def update(self, fatigue: float | None = None,
               state: str | None = None,
               phase: float | None = None) -> None:
        """
        Push new state to every page.

        fatigue  0-100, sets the avatar's posture and breathing
        state    'squat' or 'idle', which clip pair to play
        phase    0-1 position within the current rep. The page follows this
                 rather than its own clock, so the avatar the participant
                 copies stays in step with the reps the app is counting.
        """
        self.hub.publish(fatigue=fatigue, state=state, phase=phase)

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


if __name__ == "__main__":
    srv = AvatarServer()
    print("avatar page:", srv.start())
    print("no app attached -- the page's slider drives the avatar. ctrl-c to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        srv.stop()

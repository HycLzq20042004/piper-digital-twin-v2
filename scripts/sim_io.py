"""Local transport. Kit state is touched exclusively by the simulation thread."""

import io
import json
import os
import queue
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image
from wire import CAMERAS, PORTS, valid_packet


class LocalServer(ThreadingHTTPServer):
    request_queue_size = 64


class Bridge:
    def __init__(self, accept_replay):
        self.latest = {}
        self.arrivals = {side: deque(maxlen=1024) for side in PORTS}
        self.lock = threading.Lock()
        self.frames = {}
        self.raw = queue.Queue(maxsize=1)
        self.commands = queue.Queue(32)
        self.stopped = threading.Event()
        self.status = {"ready": False}
        self.sockets = []
        for side, port in PORTS.items():
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.bind(("127.0.0.1", port))
            sock.settimeout(0.2)
            self.sockets.append(sock)
            sources = [f"slave-feedback:can_{side}"]
            if accept_replay:
                sources.extend(f"{prefix}:can_{side}" for prefix in ("replay", "replay-init"))
            threading.Thread(target=self.receive, args=(sock, side, sources), daemon=True).start()
        threading.Thread(target=self.encode, daemon=True).start()
        self.server = LocalServer(("127.0.0.1", 8081), Handler)
        self.server.bridge = self
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def receive(self, sock, side, sources):
        while not self.stopped.is_set():
            try:
                data, _ = sock.recvfrom(8192)
                packet = json.loads(data)
                if valid_packet(packet, sources):
                    with self.lock:
                        self.arrivals[side].append(time.monotonic())
                        family = "udp_live" if packet["source"].startswith("slave-feedback:") else "replay"
                        self.latest.setdefault(family, {})[side] = packet
            except (TimeoutError, ValueError, UnicodeError, RecursionError, TypeError):
                continue
            except OSError:
                return

    def take(self, mode=None):
        with self.lock:
            packets, self.latest = self.latest, {}
            if mode == "idle":
                return packets.get("udp_live") or packets.get("replay", {})
            return packets.get(mode, {})

    def rates(self):
        cutoff = time.monotonic() - 1
        with self.lock:
            return {side: sum(t >= cutoff for t in times) for side, times in self.arrivals.items()}

    def encode(self):
        seq = 0
        while not self.stopped.is_set():
            try:
                mode, pictures = self.raw.get(timeout=0.2)
            except queue.Empty:
                continue
            seq += 1
            frames = {}
            for name, pixels in pictures.items():
                if mode == "depth":
                    # Inverse-distance palette, black for missing RTX returns.
                    valid = np.isfinite(pixels) & (pixels > 0)
                    v = np.clip(1 - np.nan_to_num(pixels, posinf=3) / 3, 0, 1)
                    pixels = np.uint8(255 * np.stack([v, 1 - abs(2 * v - 1), 1 - v], axis=-1))
                    pixels[~valid] = 0
                output = io.BytesIO()
                picture = Image.fromarray(pixels)
                if picture.mode == "RGBA":
                    picture = picture.convert("RGB")
                picture.save(output, "JPEG", quality=80)
                frames[name] = (seq, mode, output.getvalue())
            self.frames = frames

    def close(self):
        self.stopped.set()
        self.server.shutdown()
        self.server.server_close()
        for sock in self.sockets:
            sock.close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def handle(self):
        try:
            super().handle()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass  # A browser can detach its MJPEG stream at any time.

    def log_message(self, *args):
        pass

    def reply(self, status, body, mime="application/json", **headers):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, str(value))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionError, OSError):
            pass

    def authorized(self):
        token = os.environ.get("PIPER_CONTROL_TOKEN")
        if token and self.headers.get("X-Piper-Token") != token:
            self.reply(403, b"{}")
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        bridge = self.server.bridge
        if self.path == "/status":
            try:
                body = json.dumps(bridge.status, allow_nan=False).encode()
            except ValueError as exc:
                self.reply(500, json.dumps({"detail": f"Invalid status value: {exc}"}).encode())
                return
            self.reply(200, body)
        elif self.path.startswith("/frame/") and self.path[7:] in CAMERAS:
            frame = bridge.frames.get(self.path[7:])
            if frame:
                seq, mode, jpeg = frame
                if self.headers.get("If-None-Match") == f'"{seq}"':
                    self.send_response(304)
                    self.end_headers()
                else:
                    self.reply(
                        200, jpeg, "image/jpeg", **{"X-Frame": seq, "X-Mode": mode, "ETag": f'"{seq}"'}
                    )
            else:
                self.reply(503, b"{}")
        else:
            self.reply(404, b"{}")

    def do_POST(self):
        if not self.authorized():
            return
        bridge = self.server.bridge
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= 1024:
                raise ValueError("Invalid length")
            data = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/shutdown":
                bridge.stopped.set()
                self.reply(200, b"{}")
                return
            result = queue.Queue(1)
            bridge.commands.put_nowait((self.path, data, result))
            code, payload = result.get(timeout=4)
            self.reply(code, json.dumps(payload).encode())
        except (ValueError, TypeError, queue.Empty, queue.Full) as exc:
            self.reply(503, json.dumps({"detail": str(exc) or "Simulation busy"}).encode())

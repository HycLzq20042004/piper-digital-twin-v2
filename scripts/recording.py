"""Sample both measured articulations at 50 Hz of simulation time."""

import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

MANUAL = Path(__file__).resolve().parents[1] / "evidence/manual_recordings"


class Recorder:
    def __init__(self):
        self.file = None
        self.frames = 0
        self.path = None

    def status(self):
        return {
            "active": self.file is not None,
            "frames": self.frames,
            "path": str(self.path) if self.path else None,
        }

    def write(self, row):
        self.file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

    def start(self, measured):
        if self.file:
            raise ValueError("Recording already active")
        MANUAL.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = MANUAL / f"manual-{stamp}-{uuid4().hex[:8]}.jsonl"
        self.file = self.path.with_suffix(".partial").open("x", encoding="utf8")
        self.frames = 0
        self.elapsed = 0
        self.origin = time.monotonic_ns()
        self.prev = measured
        self.write(
            {
                "type": "header",
                "version": 1,
                "can": "can_right",
                "requested_hz": 50,
                "capture": "simulated_dual_arm",
                "left_field": "left_packet",
            }
        )
        self.sample(measured)
        return self.status()

    def sample(self, measured):
        stamp = self.origin + self.frames * 20_000_000

        def packet(i, side):
            q = measured[i]
            return {
                "v": 1,
                "seq": self.frames,
                "source": "slave-feedback:can_" + side,
                "source_mono_ns": stamp,
                "joints_rad": q[:6].tolist(),
                "gripper_opening_m": min(0.07, max(0.0, float(q[6] - q[7]))),
            }

        self.write(
            {
                "type": "sample",
                "recv_mono_ns": stamp,
                "packet": packet(1, "right"),
                "left_packet": packet(0, "left"),
            }
        )
        self.frames += 1

    def advance(self, dt, measured):
        start = self.elapsed
        self.elapsed += dt
        while self.frames / 50 <= self.elapsed + 1e-9:
            t = min(1.0, (self.frames / 50 - start) / dt)
            self.sample(self.prev + t * (measured - self.prev))
        self.prev = measured

    def stop(self):
        if self.file:
            self.write({"type": "end", "samples": self.frames})
            self.file.close()
            self.file = None
            self.path.with_suffix(".partial").replace(self.path)
        return self.status()

"""Read historical recordings in place and schedule local UDP against absolute deadlines."""

import argparse
import json
import socket
import threading
import time
from pathlib import Path

if __package__:
    from .wire import MIRROR, PORTS, valid_packet
else:
    from wire import MIRROR, PORTS, valid_packet

EVIDENCE = Path(__file__).resolve().parents[2] / "piper_digital_twin_20261103" / "evidence"
MANUAL = Path(__file__).resolve().parents[1] / "evidence/manual_recordings"


def recordings():
    items = []
    for path in (*EVIDENCE.glob("*.jsonl"), *MANUAL.glob("*.jsonl")):
        if path.resolve().parent != path.parent or not path.is_file():
            continue
        stat = path.stat()
        if stat.st_size:
            manual = path.parent == MANUAL
            name = "manual_recordings/" + path.name if manual else path.name
            items.append(
                {"name": name, "manual": manual, "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}
            )
    return sorted(items, key=lambda item: item["modified_ns"], reverse=True)


def load_samples(name):
    if name not in {item["name"] for item in recordings()}:
        raise ValueError("Unknown recording")
    samples = []
    previous = 0
    path = MANUAL / Path(name).name if name.startswith("manual_recordings/") else EVIDENCE / name
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("type") != "sample":
                continue
            packet = row["packet"]
            stamp = packet.get("source_mono_ns")
            if (
                not valid_packet(packet, ["slave-feedback:can_right"])
                or type(stamp) is not int
                or stamp <= previous
            ):
                raise ValueError("Invalid feedback or non-monotonic source clock")
            previous = stamp
            if "left_packet" in row:
                left = row["left_packet"]
                if not valid_packet(left, ["slave-feedback:can_left"]) or left.get("source_mono_ns") != stamp:
                    raise ValueError("Invalid paired left-arm sample")
                packet["_left"] = left
            samples.append((stamp, packet))
    if len(samples) < 2:
        raise ValueError("At least two samples required")
    return samples


class Replay:
    def __init__(self):
        self.cv = threading.Condition()
        self.thread = None
        self.state = {"state": "stopped", "progress": 0, "elapsed_s": 0}
        self.anchor = 0
        self.paused_at = 0

    def snapshot(self):
        with self.cv:
            return self.state.copy()

    def start(self, name, samples, speed, mode, loop):
        if mode == "recorded" and "_left" not in samples[0][1]:
            raise ValueError("This trajectory contains only a right arm")
        if mode not in ("right_only", "dual_mirror", "recorded") or not 0.25 <= speed <= 2:
            raise ValueError("Invalid replay parameters")
        self.stop()
        with self.cv:
            self.state = {
                "state": "playing",
                "file": name,
                "speed": speed,
                "mode": mode,
                "loop": loop,
                "duration_s": (samples[-1][0] - samples[0][0]) / 1e9,
                "progress": 0,
                "elapsed_s": 0,
            }
            self.anchor = time.monotonic_ns()
            self.thread = threading.Thread(target=self._run, args=(samples,), daemon=True)
            self.thread.start()

    def pause(self, paused=None):
        with self.cv:
            state = self.state["state"]
            if state not in ("playing", "paused"):
                raise ValueError("No active replay")
            if paused is None:
                paused = state == "playing"
            now = time.monotonic_ns()
            if paused and state == "playing":
                self.paused_at = now
                self.state["state"] = "paused"
            elif not paused and state == "paused":
                self.anchor += now - self.paused_at
                self.state["state"] = "playing"
            self.cv.notify_all()

    def stop(self):
        with self.cv:
            self.state["state"] = "stopped"
            self.cv.notify_all()
        if self.thread:
            self.thread.join()
            self.thread = None

    def _run(self, samples):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                index = 0
                while True:
                    with self.cv:
                        state = self.state
                        if state["state"] == "stopped":
                            return
                        if state["state"] == "paused":
                            self.cv.wait()
                            continue
                        stamp, packet = samples[index]
                        elapsed = stamp - samples[0][0]
                        delay = self.anchor + int(elapsed / state["speed"]) - time.monotonic_ns()
                        if delay > 0:
                            self.cv.wait(delay / 1e9)
                            continue
                        sides = PORTS if state["mode"] != "right_only" else ("right",)
                        for side in sides:
                            original = (
                                packet["_left"] if side == "left" and state["mode"] == "recorded" else packet
                            )
                            data = dict(original, source=f"replay:can_{side}")
                            data.pop("_left", None)
                            if side == "left" and state["mode"] == "dual_mirror":
                                data["joints_rad"] = [a * b for a, b in zip(MIRROR, packet["joints_rad"])]
                            sock.sendto(json.dumps(data).encode(), ("127.0.0.1", PORTS[side]))
                        state.update(elapsed_s=elapsed / 1e9, progress=elapsed / 1e9 / state["duration_s"])
                        index += 1
                        if index == len(samples):
                            if not state["loop"]:
                                state["state"] = "finished"
                                return
                            self.anchor += int((elapsed + samples[1][0] - samples[0][0]) / state["speed"])
                            index = 0
        except (OSError, ValueError) as exc:
            with self.cv:
                self.state.update(state="error", error=str(exc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?")
    parser.add_argument("--mode", choices=["dual_mirror", "right_only", "recorded"], default="right_only")
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    if args.file:
        player = Replay()
        player.start(args.file, load_samples(args.file), args.speed, args.mode, args.loop)
        try:
            while player.snapshot()["state"] == "playing":
                time.sleep(0.1)
        finally:
            player.stop()
    else:
        print(json.dumps(recordings(), indent=2))

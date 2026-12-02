"""Live Windows acceptance. Start a dedicated gateway, exercise RTX/PhysX, then reap its tree."""

import argparse
import asyncio
import io
import json
import multiprocessing as mp
import socket
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import httpx
import psutil
import uvicorn
import websockets
import yaml
from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.wire import CAMERAS

URL = "http://127.0.0.1:8080"
FILE = "grasp-right-20261103-213453.jsonl"


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def serve(stop_event):
    async def run():
        server = uvicorn.Server(
            uvicorn.Config(
                "gateway.app:app", host="127.0.0.1", port=8080, access_log=False, timeout_graceful_shutdown=2
            )
        )
        task = asyncio.create_task(server.serve())
        while not stop_event.is_set() and not task.done():
            await asyncio.sleep(0.1)
        server.should_exit = True
        await task

    asyncio.run(run())


async def frame(client, camera, mode, duration=0):
    first_time = None
    count = 0
    last = -1
    async with client.stream("GET", "/stream/" + camera, timeout=8) as r:
        r.raise_for_status()
        buffer = bytearray()
        async for block in r.aiter_bytes():
            buffer.extend(block)
            while (offset := buffer.find(b"\r\n\r\n")) >= 0:
                lines = bytes(buffer[:offset]).strip().decode().split("\r\n")
                check(lines[0] == "--piper", "Bad MJPEG boundary")
                headers = dict(s.split(": ", 1) for s in lines[1:])
                size = int(headers["Content-Length"])
                end = offset + 4 + size
                if len(buffer) < end:
                    break
                image = Image.open(io.BytesIO(buffer[offset + 4 : end]))
                image.load()
                del buffer[:end]
                deviation = max(ImageStat.Stat(image).stddev)
                check(
                    image.format == "JPEG" and image.size == (640, 480) and deviation > 1,
                    f"{camera}: invalid frame",
                )
                check(headers["X-Mode"] == mode, f"{camera}: expected {mode}, received {headers}")
                if not duration:
                    return {
                        "bytes": size,
                        "width": image.width,
                        "height": image.height,
                        "stddev": round(deviation, 2),
                        "frame": headers["X-Frame"],
                        "mode": mode,
                    }
                seq = int(headers["X-Frame"])
                check(seq > last, f"{camera}: duplicate or stale frame")
                last = seq
                now = time.monotonic()
                first_time = first_time or now
                count += 1
                if now - first_time >= duration:
                    return {"frames": count, "fps": round((count - 1) / (now - first_time), 2)}


async def verify(report, gui_smoke=False):
    from scripts.replay_feeder import EVIDENCE

    def evidence():
        return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in EVIDENCE.glob("*.jsonl")}

    before = evidence()
    for port in (8080, 8081, 8301, 8302):
        kind = socket.SOCK_STREAM if port < 8300 else socket.SOCK_DGRAM
        with socket.socket(socket.AF_INET, kind) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", port))
    stop_event = mp.Event()
    process = mp.Process(target=serve, args=(stop_event,))
    process.start()
    owned = {}
    parent = psutil.Process(process.pid)

    def remember():
        for p in [parent, *parent.children(recursive=True)]:
            try:
                owned[p.pid] = p.create_time()
            except psutil.NoSuchProcess:
                pass

    async with httpx.AsyncClient(base_url=URL, trust_env=False, timeout=20) as client:

        async def get(path):
            r = await client.get(path)
            r.raise_for_status()
            return r.json()

        async def post(path, body=None):
            r = await client.post("/api/" + path, json=body)
            check(r.is_success, f"{path} {r.status_code}: {r.text[:400]}")
            return r.json()

        async def wait_ready():
            start = time.monotonic()
            while time.monotonic() - start < 420:
                remember()
                status = await get("/api/status")
                if status["state"] == "ready":
                    return round(time.monotonic() - start, 2)
                check(status["state"] != "exited", "Isaac exited; see runtime/sim.log")
                await asyncio.sleep(0.5)
            raise TimeoutError("Isaac readiness after 420 seconds")

        try:
            for _ in range(120):
                try:
                    if (await get("/api/status"))["gateway_pid"] == process.pid:
                        break
                except httpx.HTTPError:
                    pass
                check(process.is_alive(), "Gateway exited during startup")
                await asyncio.sleep(0.25)
            else:
                raise TimeoutError("gateway startup")
            report["static_http"] = {
                path: (await client.get(path)).status_code for path in ("/", "/app.js", "/style.css")
            }
            check(all(v == 200 for v in report["static_http"].values()), "Static assets unavailable")
            report["offline_frame"] = await frame(client, "overview", "offline")
            files = await get("/api/replays")
            report["recordings"] = len(files)
            check(FILE in [r["name"] for r in files], "Missing acceptance recording")
            await post("sim/start", {"headless": True, "accept_replay": True})
            report["ready_s"] = await wait_ready()

            async def four(mode):
                return dict(zip(CAMERAS, await asyncio.gather(*(frame(client, c, mode) for c in CAMERAS))))

            report["rgb"] = await four("rgb")
            for preset in ("front", "side", "top", "iso"):
                await post("camera/overview_preset", {"preset": preset})
            report["presets"] = ["front", "side", "top", "iso"]
            await post("camera/stream_mode", {"mode": "depth"})
            await asyncio.sleep(1)
            report["depth"] = await four("depth")
            await post("camera/stream_mode", {"mode": "rgb"})
            await asyncio.sleep(1)
            base = (await get("/api/status"))["simulation"]["arms"]
            async with websockets.connect("ws://127.0.0.1:8080/ws/telemetry", proxy=None) as ws:
                streams = asyncio.gather(*(frame(client, c, "rgb", 5) for c in CAMERAS))
                await post("replay/start", {"file": FILE, "speed": 1, "mode": "dual_mirror", "loop": False})
                start = time.monotonic()
                sides = ("left", "right")
                shift = {s: 0.0 for s in sides}
                udp = {s: [] for s in sides}
                physics = []
                messages = 0
                while time.monotonic() - start < 5:
                    data = json.loads(await asyncio.wait_for(ws.recv(), 3))
                    messages += 1
                    snap = data["simulation"]
                    if time.monotonic() - start > 1.2:
                        physics.append(snap["physics_hz"])
                        for s in sides:
                            udp[s].append(snap["udp_hz"][s])
                    for s in sides:
                        q = snap["arms"][s]["actual"]
                        shift[s] = max(
                            shift[s], max(abs(a - b) for a, b in zip(q[:6], base[s]["actual"][:6]))
                        )
                report["dual_mirror"] = {
                    "file": FILE,
                    "seconds": round(time.monotonic() - start, 2),
                    "telemetry_hz": round(messages / (time.monotonic() - start), 2),
                    "physics_hz": statistics.median(physics),
                    "udp_hz": {s: statistics.median(udp[s]) for s in sides},
                    "measured_travel_rad": shift,
                }
                report["concurrent_mjpeg"] = dict(zip(CAMERAS, await streams))
                check(
                    all(15 <= item["fps"] <= 20 for item in report["concurrent_mjpeg"].values()),
                    "Four concurrent MJPEG streams outside 15–20 Hz",
                )
                for s in sides:
                    check(43 <= statistics.median(udp[s]) <= 55 and shift[s] > 0.025, "UDP or movement: " + s)
                check(114 <= statistics.median(physics) <= 126, "Wall-clock PhysX rate outside tolerance")
                check(18 <= report["dual_mirror"]["telemetry_hz"] <= 22, "WebSocket rate outside tolerance")
                await post("replay/pause", {"paused": True})
                paused = (await get("/api/status"))["replay"]["progress"]
                await asyncio.sleep(0.25)
                check((await get("/api/status"))["replay"]["progress"] == paused, "Pause did not hold")
                await post("replay/pause", {"paused": False})
                await asyncio.sleep(0.2)
                check((await get("/api/status"))["replay"]["progress"] > paused, "Resume did not advance")
                await post("replay/stop")
                await post("action/smooth_home")
                seen = False
                samples = 0
                bound = max(max(abs(a) for a in snap["arms"][s]["actual"][:6]) for s in sides) + 0.15
                deadline = time.monotonic() + 22
                while time.monotonic() < deadline:
                    snap = json.loads(await asyncio.wait_for(ws.recv(), 3))["simulation"]
                    if snap["home"] == "returning":
                        seen = True
                        samples += 1
                        check(
                            all(max(abs(a) for a in snap["arms"][s]["actual"][:6]) < bound for s in sides),
                            "Home diverged",
                        )
                    if seen and snap["home"] == "complete":
                        break
                else:
                    raise TimeoutError("Home did not settle")
                errors = {s: max(abs(x) for x in snap["arms"][s]["actual"][:6]) for s in sides}
                check(max(errors.values()) < 0.02, "Home error >= 0.02 rad")
                report["smooth_home"] = {"samples": samples, "max_abs_rad": errors, "state": snap["home"]}
            props = await post("action/reset_props")
            cfg = yaml.safe_load((ROOT / "config/rig_config.yaml").read_text(encoding="utf-8"))
            top = cfg["work_table"]["top_z_m"]
            for key, height in [
                ("red_cube", cfg["props"]["red_cube"]["size_xyz_m"][2] / 2),
                ("test_ball", cfg["props"]["test_ball"]["radius_m"]),
                ("green_bucket", 0),
            ]:
                prop = cfg["props"][key]
                actual = props[prop["prim_name"]]
                expected = [*prop["xy_m"], top + height + 0.0005]
                check(max(abs(a - b) for a, b in zip(expected, actual["position"])) < 1e-5, "Prop position")
                check(
                    abs(abs(actual["orientation"][0]) - 1) < 1e-5
                    and max(map(abs, actual["linear"] + actual["angular"])) < 1e-6,
                    "Prop rotation/velocity",
                )
            report["reset_props"] = props
            await post("replay/start", {"file": FILE, "speed": 2, "mode": "right_only", "loop": True})
            await asyncio.sleep(1.6)
            right = (await get("/api/status"))["simulation"]
            report["right_only_2x"] = {
                "udp_hz": right["udp_hz"],
                "left_target": right["arms"]["left"]["target"],
            }
            check(
                right["udp_hz"]["left"] == 0
                and 87 <= right["udp_hz"]["right"] <= 108
                and max(map(abs, right["arms"]["left"]["target"])) == 0,
                "Right-only mode",
            )
            await post("replay/stop")
            remember()
            if gui_smoke:
                previous_pid = right["pid"]
                await post("sim/restart", {"headless": False, "accept_replay": False})
                gui_ready = await wait_ready()
                gui_frame = await frame(client, "overview", "rgb")
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                    for side, port in (("left", 8301), ("right", 8302)):
                        for source in ("replay", "replay-init"):
                            packet = {
                                "v": 1,
                                "seq": 0,
                                "source": f"{source}:can_{side}",
                                "joints_rad": [0.1] * 6,
                                "gripper_opening_m": 0.01,
                            }
                            probe.sendto(json.dumps(packet).encode(), ("127.0.0.1", port))
                await asyncio.sleep(0.35)
                gui = await get("/api/status")
                rejected = await client.post("/api/replay/start", json={"file": FILE})
                check(
                    not gui["options"]["headless"]
                    and gui["simulation"]["pid"] != previous_pid
                    and not psutil.pid_exists(previous_pid),
                    "GUI restart did not replace headless process",
                )
                check(
                    rejected.status_code == 409
                    and all(v == 0 for v in gui["simulation"]["udp_hz"].values())
                    and all(a["source"] is None for a in gui["simulation"]["arms"].values()),
                    "Live-only mode accepted replay",
                )
                report["gui_restart"] = {"ready_s": gui_ready, "overview": gui_frame, "replay_rejected": True}
                remember()
            await post("sim/stop")
            check((await get("/api/status"))["state"] == "offline", "Sim stop failed")
        finally:
            try:
                if process.is_alive():
                    remember()
                    await post("sim/stop")
            finally:
                stop_event.set()
                await asyncio.to_thread(process.join, 20)
                if process.is_alive():
                    process.terminate()
                    process.join(5)
                residual = [
                    pid
                    for pid, birth in owned.items()
                    if psutil.pid_exists(pid) and psutil.Process(pid).create_time() == birth
                ]
                report["cleanup"] = {
                    "owned_pids": sorted(owned),
                    "residual_pids": residual,
                    "gateway_exit": process.exitcode,
                }
                check(not residual and process.exitcode == 0, "Owned process cleanup failed")
    check(before == evidence(), "Historical recording metadata changed")
    report["evidence_unchanged"] = True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui-smoke", action="store_true", help="Also restart in GUI/live-only mode")
    args = parser.parse_args()
    report = {"passed": False, "started": datetime.now().astimezone().isoformat()}
    try:
        asyncio.run(verify(report, args.gui_smoke))
        report["passed"] = True
    except Exception:  # noqa: BLE001 - every failed acceptance must produce the JSON report
        report["error"] = traceback.format_exc()
    path = ROOT / "evidence/m2_web_e2e.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    raise SystemExit(0 if report["passed"] else 1)

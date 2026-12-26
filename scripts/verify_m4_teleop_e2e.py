"""Exercise the browser controls, loopback gateway and real Isaac Sim physics on Windows."""

import asyncio
import base64
import io
import json
import math
import multiprocessing as mp
import os
import socket
import subprocess
import tempfile
import time
import traceback
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import httpx
import psutil
import websockets
from PIL import Image, ImageChops, ImageStat
from verify_m2_web_e2e import CAMERAS, ROOT, URL, check, serve

SNAPS = ROOT / "evidence/snapshots"


class Browser:
    def __init__(self, profile):
        choices = [
            Path(os.environ["ProgramFiles(x86)"]) / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe",
        ]
        exe = next(p for p in choices if p.exists())
        self.profile = Path(profile)
        self.proc = subprocess.Popen(
            [
                str(exe),
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                "--disable-background-networking",
                "--disable-extensions",
                "--window-size=1440,960",
                "--remote-debugging-port=0",
                "--user-data-dir=" + profile,
                URL,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.id = 0
        self.ws = None

    async def attach(self, client):
        for _ in range(100):
            await asyncio.sleep(0.1)
            portfile = self.profile / "DevToolsActivePort"
            if portfile.exists():
                port = portfile.read_text().splitlines()[0]
                tabs = (await client.get(f"http://127.0.0.1:{port}/json/list")).json()
                tab = next((t for t in tabs if t["type"] == "page" and t["url"].startswith(URL)), None)
                if tab:
                    self.ws = await websockets.connect(
                        tab["webSocketDebuggerUrl"], proxy=None, max_size=10_000_000
                    )
                    return
        raise TimeoutError("Browser did not open the console")

    async def cdp(self, method, params):
        self.id += 1
        await self.ws.send(json.dumps({"id": self.id, "method": method, "params": params}))
        while True:
            msg = json.loads(await asyncio.wait_for(self.ws.recv(), 5))
            if msg.get("id") == self.id:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]

    async def js(self, expr):
        r = await self.cdp("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        if "exceptionDetails" in r:
            raise ValueError(r["exceptionDetails"])
        return r["result"].get("value")

    async def until(self, expr):
        for _ in range(120):
            if await self.js(expr):
                return
            await asyncio.sleep(0.1)
        raise TimeoutError(expr)

    async def close(self):
        if self.ws:
            try:
                await self.ws.send(json.dumps({"id": self.id + 1, "method": "Browser.close"}))
                await self.ws.close()
            except websockets.ConnectionClosed:
                pass
        try:
            await asyncio.to_thread(self.proc.wait, 5)
        except subprocess.TimeoutExpired:
            for p in psutil.Process(self.proc.pid).children(recursive=True):
                try:
                    p.terminate()
                except psutil.NoSuchProcess:
                    pass
            self.proc.terminate()
            self.proc.wait(5)


def free_ports():
    for port in (8080, 8081, 8301, 8302):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM if port < 8300 else socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", port))


async def jpeg(client, cam):
    async with client.stream("GET", "/stream/" + cam, timeout=8) as r:
        r.raise_for_status()
        buf = bytearray()
        async for chunk in r.aiter_bytes():
            buf.extend(chunk)
            h = buf.find(b"\r\n\r\n")
            if h < 0:
                continue
            headers = dict(x.split(": ", 1) for x in bytes(buf[:h]).decode().split("\r\n")[1:])
            size = int(headers["Content-Length"])
            if len(buf) < h + 4 + size:
                continue
            raw = bytes(buf[h + 4 : h + 4 + size])
            im = Image.open(io.BytesIO(raw))
            check(
                headers["X-Mode"] == "rgb"
                and im.size == (640, 480)
                and im.format == "JPEG"
                and max(ImageStat.Stat(im).stddev) > 1,
                cam + " invalid live JPEG",
            )
            return raw


async def run(report):
    free_ports()
    event = mp.Event()
    gateway = mp.Process(target=serve, args=(event,))
    gateway.start()
    parent = psutil.Process(gateway.pid)
    owned = {gateway.pid: parent.create_time()}

    def remember():
        for p in parent.children(recursive=True):
            try:
                owned[p.pid] = p.create_time()
            except psutil.NoSuchProcess:
                pass

    profile = tempfile.TemporaryDirectory(dir=ROOT / "runtime", ignore_cleanup_errors=True)
    browser = None
    async with httpx.AsyncClient(base_url=URL, trust_env=False, timeout=20) as c:

        async def get(path):
            r = await c.get(path)
            r.raise_for_status()
            return r.json()

        async def status():
            return (await get("/api/status"))["simulation"]

        async def post(path, body=None):
            r = await c.post("/api/" + path, json=body)
            check(r.is_success, f"{path} {r.status_code} {r.text[:320]}")
            return r.json()

        async def wait(label, predicate, timeout=5):
            end = time.monotonic() + timeout
            while time.monotonic() < end:
                s = await status()
                if predicate(s):
                    return s
                await asyncio.sleep(0.06)
            raise AssertionError(f"{label}: {json.dumps(s, ensure_ascii=False)}")

        async def jog(arm, xyz, rpy=(0, 0, 0), frame="world"):
            return await post(
                "control/cartesian_jog",
                {"arm": arm, "delta_xyz_m": xyz, "delta_rpy_rad": rpy, "frame": frame},
            )

        async def grip(arm, width):
            return await post("control/gripper", {"arm": arm, "opening_m": width})

        def sub(a, b):
            return [x - y for x, y in zip(a, b)]

        async def grasp(arm, prop, center):
            await grip(arm, 0.07)
            await wait("open jaws", lambda s: s["arms"][arm]["actual"][6] > 0.068, 4)
            # Approach high, then descend using only measured TCP feedback.
            now = (await status())["arms"][arm]
            above = [center[0], center[1], 0.88]
            await jog(arm, sub(above, now["tcp_xyz_m"]), [0, math.radians(30), 0])
            await wait("pregrasp", lambda s: math.dist(s["arms"][arm]["tcp_xyz_m"], above) < 0.009)
            await asyncio.sleep(0.3)
            before = (await status())["props_xyz_m"][prop][2]
            at = [center[0], center[1], center[2]]
            now = (await status())["arms"][arm]["tcp_xyz_m"]
            await jog(arm, sub(at, now))
            await wait("at object", lambda s: math.dist(s["arms"][arm]["tcp_xyz_m"], at) < 0.008)
            await asyncio.sleep(0.3)
            await grip(arm, 0)
            await asyncio.sleep(2)
            closed = await status()
            await jog(arm, [0, 0, 0.10])
            await asyncio.sleep(1.65)
            heights = []
            for _ in range(6):
                s = await status()
                heights.append(s["props_xyz_m"][prop][2])
                await asyncio.sleep(0.1)
            result = {
                "body": prop,
                "arm": arm,
                "initial_z_m": before,
                "held_z_m": min(heights),
                "lift_m": min(heights) - before,
                "requested_lift_m": 0.10,
                "measured_closed_width_m": closed["arms"][arm]["actual"][6],
            }
            report[prop] = result
            check(result["lift_m"] >= 0.06, f"{prop} physical grasp {result}")

        try:
            for _ in range(100):
                try:
                    if (await get("/api/status"))["gateway_pid"] == gateway.pid:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.15)
            else:
                raise TimeoutError("gateway startup")
            browser = Browser(profile.name)
            await browser.attach(c)
            await browser.until(
                "document.querySelector('#quick') && !document.querySelector('#quick').disabled && document.querySelector('#state').textContent==='已停止'"
            )
            await browser.js(
                "document.querySelector('#task').value='rigid_pick_place';"
                "document.querySelector('#accept').checked=true;"
                "document.querySelector('#quick').click()"
            )
            t = time.monotonic()
            while time.monotonic() - t < 360:
                remember()
                s = await get("/api/status")
                check(s["state"] != "exited", "Kit exited, see runtime/sim.log")
                if s["state"] == "ready":
                    break
                await asyncio.sleep(0.4)
            else:
                raise TimeoutError("Headless startup")
            report["browser_start"] = {
                "ready_s": round(time.monotonic() - t, 2),
                "mode": s["simulation"]["control_mode"],
            }
            await browser.until(
                "document.querySelector('#overlay').hidden && !document.querySelector('#ready').disabled"
            )
            check(s["simulation"]["preset"] == "full_rig", "wrong default overview")
            SNAPS.mkdir(exist_ok=True, parents=True)
            report["snapshots"] = {}
            for name in CAMERAS:
                raw = await jpeg(c, name)
                path = SNAPS / (("full_rig" if name == "overview" else name) + ".jpg")
                path.write_bytes(raw)
                report["snapshots"][name] = {
                    "path": str(path.relative_to(ROOT)),
                    "resolution": [640, 480],
                    "bytes": len(raw),
                }
            shot = await browser.cdp("Page.captureScreenshot", {"format": "jpeg", "quality": 78})
            (ROOT / "runtime/m4-browser.jpg").write_bytes(base64.b64decode(shot["data"]))
            await browser.js("document.querySelector('#ready').click()")
            await asyncio.sleep(2.4)
            s = await status()
            ready = {a: s["arms"][a]["tcp_xyz_m"] for a in ("left", "right")}
            report["ready_work"] = {
                "world_xyz_m": ready,
                "collision_alarms": s["collision_alarms"],
                "last_collision": s["last_collision"],
            }
            check(
                s["control_mode"] == "manual"
                and all(0.5 < p[0] < 1.2 and abs(p[2] - 0.95) < 0.012 for p in ready.values())
                and s["collision_alarms"] == 0,
                "Ready pose or contact: " + str(report["ready_work"]),
            )
            start_q = s["arms"]["right"]["goal"]
            joints = start_q[:6].copy()
            joints[0] += 0.10
            t = time.monotonic()
            await post(
                "control/joints",
                {"arm": "right", "joints_rad": joints, "gripper_m": 0.07, "mirror_other": False},
            )
            s = await wait(
                "joint follow",
                lambda s: max(map(abs, sub(s["arms"]["right"]["actual"][:6], joints))) < 0.02,
                1.95,
            )
            report["joint_follow"] = {
                "seconds": round(time.monotonic() - t, 3),
                "max_error_rad": max(map(abs, sub(s["arms"]["right"]["actual"][:6], joints))),
            }
            check(report["joint_follow"]["seconds"] < 2, "Joint response time")
            await asyncio.sleep(0.3)
            report["world_jog"] = []
            for delta in ([0.05, 0, 0], [0, 0, -0.04]):
                before = (await status())["arms"]["right"]["tcp_xyz_m"]
                await jog("right", delta)
                await asyncio.sleep(1.1)
                after = (await status())["arms"]["right"]["tcp_xyz_m"]
                displacement = sub(after, before)
                error = math.dist(displacement, delta)
                report["world_jog"].append({"command_m": delta, "measured_m": displacement, "error_m": error})
                check(error < 0.010, "World jog")
            raw1 = await jpeg(c, "head")
            await post("control/camera_stand", {"lift_m": 0.25, "pitch_rad": 0.15})
            s = await wait(
                "mast",
                lambda s: (
                    abs(s["camera_stand"]["lift_m"] - 0.25) < 0.003
                    and abs(s["camera_stand"]["pitch_rad"] - 0.15) < 0.008
                ),
            )
            await asyncio.sleep(0.25)
            diff = ImageChops.difference(
                Image.open(io.BytesIO(raw1)), Image.open(io.BytesIO(await jpeg(c, "head")))
            )
            report["camera_stand"] = {
                **s["camera_stand"],
                "mean_pixel_difference": sum(ImageStat.Stat(diff).mean) / 3,
            }
            check(report["camera_stand"]["mean_pixel_difference"] > 1, "Head camera did not move")
            await post(
                "control/joints",
                {"arm": "right", "joints_rad": start_q[:6], "gripper_m": 0.07, "mirror_other": False},
            )
            await asyncio.sleep(1.2)
            await grasp("right", "RedCube", [0.62, -0.20, 0.776])
            await grasp("left", "TestBall", [0.62, 0.20, 0.785])
            await browser.js(
                "document.querySelector('[data-tab=replay]').click();document.querySelector('#rec').click()"
            )
            await wait("record start", lambda s: s["recording"]["active"])
            await jog("right", [0, 0, -0.03])
            await asyncio.sleep(1)
            await browser.js("document.querySelector('#save').click()")
            info = (await wait("record stop", lambda s: not s["recording"]["active"]))["recording"]
            name = "manual_recordings/" + Path(info["path"]).name
            await browser.until("document.querySelector('#files').value===" + json.dumps(name))
            check(name in {x["name"] for x in await get("/api/replays")}, "missing recording")
            content = await asyncio.to_thread(Path(info["path"]).read_text, encoding="utf8")
            rows = [json.loads(line) for line in content.splitlines()]
            samples = [r for r in rows if r["type"] == "sample"]
            check(
                len(samples) == info["frames"]
                and len(samples) > 35
                and all(
                    b["packet"]["source_mono_ns"] - a["packet"]["source_mono_ns"] == 20_000_000
                    for a, b in pairwise(samples)
                ),
                "recording cadence",
            )
            await post("replay/start", {"file": name, "mode": "recorded", "speed": 1, "loop": True})
            s = await wait(
                "paired replay", lambda s: s["control_mode"] == "replay" and min(s["udp_hz"].values()) >= 49
            )
            for arm, field in (("left", "left_packet"), ("right", "packet")):
                goal = s["arms"][arm]["goal"]
                nearest = min(
                    max(map(abs, sub(goal, [*row[field]["joints_rad"], row[field]["gripper_opening_m"]])))
                    for row in samples
                )
                check(nearest < 0.0001, "Paired replay mismatch: " + arm)
            report["recording"] = {
                "file": name,
                "frames": info["frames"],
                "period_ms": 20,
                "replay_udp_hz": s["udp_hz"],
            }
            await grip("both", 0.07)
            s = await get("/api/status")
            await wait("manual override", lambda s: s["control_mode"] == "manual")
            check(s["replay"]["state"] == "stopped", "Manual override failed to stop replay")
            await asyncio.sleep(1.8)
            # Exercise a local tool-axis jog and an absolute world-frame mirrored move.
            base = (await status())["arms"]["right"]
            roll, pitch, yaw = map(math.radians, base["tcp_rpy_deg"])
            axis = [math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)]
            expected = [p + 0.025 * d for p, d in zip(base["tcp_xyz_m"], axis)]
            await jog("right", [0.025, 0, 0], frame="ee")
            await asyncio.sleep(0.9)
            r = (await status())["arms"]["right"]
            report["ee_jog_error_m"] = math.dist(r["tcp_xyz_m"], expected)
            check(report["ee_jog_error_m"] < 0.01, "EE-frame jog")
            await post(
                "control/move_tcp",
                {
                    "arm": "right",
                    "xyz_m": base["tcp_xyz_m"],
                    "rpy_rad": [roll, pitch, yaw],
                    "frame": "world",
                    "mirror_other": True,
                },
            )
            await asyncio.sleep(1.25)
            s = await status()
            report["absolute_move_error_m"] = math.dist(s["arms"]["right"]["tcp_xyz_m"], base["tcp_xyz_m"])
            mirror = [v * k for v, k in zip(s["arms"]["right"]["goal"], [-1, 1, 1, -1, 1, -1, 1])]
            check(
                report["absolute_move_error_m"] < 0.01
                and max(map(abs, sub(s["arms"]["left"]["goal"], mirror))) < 1e-5,
                "Mirrored Move TCP",
            )
            await post("action/smooth_home")
            s = await wait("home", lambda s: s["home"] == "complete", 15)
            report["home_max_rad"] = max(abs(q) for a in s["arms"].values() for q in a["actual"][:6])
            check(report["home_max_rad"] < 0.02, "Home error")
            props = await post("action/reset_props")
            expected = {
                "RedCube": [0.62, -0.20, 0.7755],
                "TestBall": [0.62, 0.20, 0.7705],
                "GreenBucket": [0.72, 0, 0.7505],
            }
            for k, p in props.items():
                check(
                    math.dist(expected[k], p["position"]) < 1e-5
                    and max(map(abs, p["linear"] + p["angular"])) < 1e-6,
                    "prop reset",
                )
            report["props_reset"] = list(props)
        finally:
            if browser:
                await browser.close()
            profile.cleanup()
            remember()
            try:
                await post("sim/stop")
            finally:
                event.set()
                await asyncio.to_thread(gateway.join, 20)
                if gateway.is_alive():
                    gateway.terminate()
                    gateway.join(5)
                remaining = [
                    pid
                    for pid, t in owned.items()
                    if psutil.pid_exists(pid) and psutil.Process(pid).create_time() == t
                ]
                report["cleanup"] = {"remaining_pids": remaining, "gateway_exit": gateway.exitcode}
                check(not remaining and gateway.exitcode == 0, "Process cleanup")
                free_ports()
                report["cleanup"]["released_ports"] = [8080, 8081, 8301, 8302]


if __name__ == "__main__":
    report = {"passed": False, "started": datetime.now().astimezone().isoformat()}
    try:
        asyncio.run(run(report))
        report["passed"] = True
    except Exception:  # noqa: BLE001 - preserve the failing acceptance step in the report
        report["error"] = traceback.format_exc()
    path = ROOT / "evidence/m4_teleop_e2e.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(path, report["passed"], report.get("error", ""), flush=True)
    raise SystemExit(0 if report["passed"] else 1)

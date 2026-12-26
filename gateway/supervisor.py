"""Own the entire Isaac batch/Kit process tree, including early startup."""

import asyncio
import os
import secrets
import subprocess
import time
from collections import deque
from pathlib import Path

import httpx
import psutil
import win32api
import win32con
import win32job

ROOT = Path(__file__).resolve().parents[1]


class Supervisor:
    def __init__(self):
        self.process = self.job = self.reader = None
        self.logs = deque(maxlen=80)
        self.snapshot = {}
        self.state = "offline"
        self.last_response = 0.0
        self.options = {"headless": True, "accept_replay": False}
        self.lock = asyncio.Lock()
        self.http = httpx.AsyncClient(base_url="http://127.0.0.1:8081", trust_env=False, timeout=1.0)
        self.log_number = 0
        self.frames = {}
        self.frame_locks = {}

    def log(self, message):
        self.log_number += 1
        self.logs.append({"id": self.log_number, "text": time.strftime("%H:%M:%S ") + str(message)[:700]})

    async def frame(self, camera):
        lock = self.frame_locks.setdefault(camera, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            last, frame = self.frames.get(camera, (0, None))
            if now - last < 0.024:
                return frame
            headers = {"If-None-Match": f'"{frame[1]}"'} if frame else {}
            reply = await self.http.get("/frame/" + camera, headers=headers)
            if reply.status_code == 200:
                frame = (reply.content, reply.headers["X-Frame"], reply.headers["X-Mode"])
            self.frames[camera] = now, frame
            return frame

    def start(self, opts):
        if self.process:
            raise ValueError("Simulation is already running")
        kit = Path(os.environ.get("ISAAC_SIM_DIR", r"D:\IsaacSim\6.2.0")) / "python.bat"
        if not kit.is_file():
            raise ValueError(f"Missing {kit}")
        token = secrets.token_hex(20)
        self.http.headers["X-Piper-Token"] = token
        logfile = ROOT / "runtime/sim.log"
        logfile.parent.mkdir(exist_ok=True)
        self.job = win32job.CreateJobObject(None, "")
        try:
            info = win32job.QueryInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation)
            info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            win32job.SetInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation, info)
            flags = "--headless" if opts["headless"] else "--gui"
            if opts["accept_replay"]:
                flags += " --accept-replay"
            cmd = f'cmd.exe /d /s /c ""{kit}" "scripts\\sim_service.py" {flags}"'
            env = dict(os.environ, PIPER_CONTROL_TOKEN=token, PYTHONUNBUFFERED="1")
            env["PIPER_AUTO_COLLECT"] = "1" if opts.get("auto_collect", True) else "0"
            for name in ("task_preset", "cloth_asset", "visual_preset", "shirt_material"):
                if opts.get(name):
                    env["PIPER_" + name.upper()] = opts[name]
            for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "PYTHONEXE"):
                env.pop(key, None)
            with logfile.open("wb") as output:
                self.process = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW | 0x4,
                )  # CREATE_SUSPENDED
            handle = win32api.OpenProcess(win32con.PROCESS_ALL_ACCESS, False, self.process.pid)
            try:
                win32job.AssignProcessToJobObject(self.job, handle)
            finally:
                handle.Close()
            psutil.Process(self.process.pid).resume()
            self.reader = logfile.open("rb")
        except Exception:
            if self.process:
                self.process.kill()
            self.release()
            raise
        self.frames.clear()
        self.options = opts
        self.state = "starting"
        self.snapshot = {}
        self.log("Starting Isaac Sim " + flags)

    def release(self):
        try:
            if self.job:
                self.job.Close()
                self.job = None
            if self.process:
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                finally:
                    self.process = None
        finally:
            if self.reader:
                self.reader.close()
                self.reader = None
            self.snapshot = {}

    async def stop(self):
        if self.process:
            self.state = "stopping"
            self.log("Stopping Isaac Sim")
            try:
                await self.http.post("/shutdown", timeout=1.0)
                await asyncio.to_thread(self.process.wait, 120 if self.snapshot.get("dataset_saving") else 12)
            except (httpx.HTTPError, subprocess.TimeoutExpired):
                pass
            self.release()
        self.state = "offline"

    async def poll(self, replay):
        while True:
            if self.process and not self.lock.locked():
                async with self.lock:
                    if self.reader:
                        for line in self.reader.readlines(32768)[-8:]:
                            self.log(line.decode("utf-8", "replace").rstrip())
                    if self.process.poll() is not None:
                        self.log(f"Isaac process exited ({self.process.returncode})")
                        replay.stop()
                        self.release()
                        self.state = "exited"
                    else:
                        try:
                            response = await self.http.get("/status", timeout=0.35)
                            response.raise_for_status()
                            self.snapshot = response.json()
                            self.last_response = time.monotonic()
                            self.state = "ready" if self.snapshot.get("ready") else "starting"
                            if self.snapshot.get("control_mode") == "replay" and replay.snapshot()[
                                "state"
                            ] in ("finished", "error", "stopped"):
                                await self.http.post("/end_replay", json={})
                        except httpx.HTTPError:
                            if not self.snapshot:
                                self.state = "starting"
                            elif time.monotonic() - self.last_response > 1.5:
                                self.state = "unavailable"
            await asyncio.sleep(0.045)

    async def action(self, name, data=None):
        if self.state != "ready":
            raise ValueError("Simulation is not ready")
        response = await self.http.post("/" + name, json=data or {}, timeout=5.0)
        if response.status_code != 200:
            try:
                detail = response.json().get("detail", "Simulation busy")
            except ValueError:
                detail = response.text.strip() or f"Simulation error ({response.status_code})"
            raise ValueError(detail)
        self.log(name + (" " + str(data) if data else ""))
        return response.json()

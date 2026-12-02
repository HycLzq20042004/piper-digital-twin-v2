"""Standalone loopback-only FastAPI console. Run with the host virtual environment."""

import asyncio
import io
import os
from contextlib import asynccontextmanager, suppress
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from gateway.supervisor import ROOT, Supervisor
from scripts.replay_feeder import Replay, load_samples, recordings
from scripts.wire import CAMERAS


@asynccontextmanager
async def lifespan(app):
    global sim, player
    sim, player = Supervisor(), Replay()
    task = asyncio.create_task(sim.poll(player))
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        player.stop()
        await sim.stop()
        await sim.http.aclose()


app = FastAPI(lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


class Options(BaseModel):
    headless: bool = True
    accept_replay: bool = False


class Playback(BaseModel):
    file: str
    mode: Literal["right_only", "dual_mirror"] = "right_only"
    speed: float = Field(1, ge=0.25, le=2)
    loop: bool = False


class View(BaseModel):
    preset: Literal["front", "side", "top", "iso"]


class Mode(BaseModel):
    mode: Literal["rgb", "depth"]


class Pause(BaseModel):
    paused: bool


@app.exception_handler(ValueError)
async def invalid(request, exc):
    from fastapi.responses import JSONResponse

    return JSONResponse({"detail": str(exc)}, status_code=409)


@app.exception_handler(httpx.HTTPError)
async def unavailable(request, exc):
    from fastapi.responses import JSONResponse

    return JSONResponse({"detail": "Simulation connection unavailable"}, status_code=503)


def status():
    return {
        "state": sim.state,
        "options": sim.options,
        "simulation": sim.snapshot,
        "replay": player.snapshot(),
        "gateway_pid": os.getpid(),
        "logs": list(sim.logs),
    }


@app.get("/api/status")
async def get_status():
    return status()


@app.post("/api/sim/start")
async def start(options: Options | None = None):
    async with sim.lock:
        sim.start((options or Options()).model_dump())
        return status()


@app.post("/api/sim/stop")
async def stop():
    async with sim.lock:
        player.stop()
        await sim.stop()
        return status()


@app.post("/api/sim/restart")
async def restart(options: Options | None = None):
    async with sim.lock:
        player.stop()
        await sim.stop()
        sim.start(options.model_dump() if options else sim.options)
        return status()


@app.get("/api/replays")
def replays():
    return recordings()


@app.post("/api/replay/start")
async def play(options: Playback):
    async with sim.lock:
        if not sim.options["accept_replay"] or sim.state != "ready":
            raise ValueError("Start the simulator with replay enabled")
        samples = await asyncio.to_thread(load_samples, options.file)
        player.stop()
        await sim.action("prepare_replay", {"mode": options.mode})
        player.start(options.file, samples, options.speed, options.mode, options.loop)
        sim.log("Replay " + options.file)
        return player.snapshot()


@app.post("/api/replay/pause")
async def pause(options: Pause | None = None):
    async with sim.lock:
        player.pause(options.paused if options else None)
        return player.snapshot()


@app.post("/api/replay/stop")
async def end_replay():
    async with sim.lock:
        player.stop()
        return player.snapshot()


@app.post("/api/action/smooth_home")
async def home():
    async with sim.lock:
        player.stop()
        return await sim.action("smooth_home")


@app.post("/api/action/reset_props")
async def props():
    async with sim.lock:
        return await sim.action("reset_props")


@app.post("/api/camera/overview_preset")
async def preset(view: View):
    async with sim.lock:
        return await sim.action("overview_preset", view.model_dump())


@app.post("/api/camera/stream_mode")
async def mode(view: Mode):
    async with sim.lock:
        return await sim.action("stream_mode", view.model_dump())


def offline_image():
    picture = Image.new("RGB", (640, 480), "#131b22")
    ImageDraw.Draw(picture).text((320, 240), "CAMERA OFFLINE", fill="#98acb6", anchor="mm")
    buffer = io.BytesIO()
    picture.save(buffer, "JPEG")
    return buffer.getvalue()


OFFLINE = offline_image()


@app.get("/stream/{camera}")
async def stream(camera: str):
    if camera not in CAMERAS:
        raise HTTPException(404)

    async def frames():
        last = None
        while True:
            jpeg, key, mode = OFFLINE, "offline", "offline"
            if sim.state == "ready":
                try:
                    r = await sim.http.get("/frame/" + camera)
                    if r.status_code == 200:
                        jpeg, key, mode = r.content, r.headers["X-Frame"], r.headers["X-Mode"]
                except httpx.HTTPError:
                    pass
            if last != key or key == "offline":
                header = (
                    f"--piper\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n"
                    f"X-Frame: {key}\r\nX-Mode: {mode}\r\n\r\n"
                )
                yield header.encode() + jpeg + b"\r\n"
                last = key
            await asyncio.sleep(0.025 if key != "offline" else 0.35)

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=piper",
        headers={"Cache-Control": "no-store"},
    )


@app.websocket("/ws/telemetry")
async def telemetry(ws: WebSocket):
    await ws.accept()
    try:
        deadline = asyncio.get_running_loop().time()
        while True:
            await ws.send_json(status())
            deadline = max(deadline + 0.05, asyncio.get_running_loop().time())
            await asyncio.sleep(max(0, deadline - asyncio.get_running_loop().time()))
    except (WebSocketDisconnect, OSError):
        pass


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

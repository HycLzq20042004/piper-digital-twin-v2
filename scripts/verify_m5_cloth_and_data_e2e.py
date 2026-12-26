"""Exercise the actual Kit GPU solver, calibrated cameras, successful capture and legacy consoles."""

import asyncio
import json
import math
import multiprocessing as mp
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import h5py
import httpx
import numpy as np
import psutil
import verify_m2_web_e2e as m2
import verify_m4_teleop_e2e as m4

ROOT = m2.ROOT
REPORT = ROOT / "evidence/m5_cloth_and_data_e2e.json"
SNAPS = ROOT / "evidence/snapshots_m5"


def save(report):
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")


async def cloth_run(report):
    m4.free_ports()
    event = mp.Event()
    gateway = mp.Process(target=m2.serve, args=(event,))
    gateway.start()
    parent = psutil.Process(gateway.pid)
    owned = {parent.pid: parent.create_time()}
    async with httpx.AsyncClient(base_url=m2.URL, timeout=20, trust_env=False) as client:

        async def status():
            state = (await client.get("/api/status")).json()
            for p in parent.children(recursive=True):
                try:
                    owned[p.pid] = p.create_time()
                except psutil.NoSuchProcess:
                    pass
            if state["state"] == "exited":
                raise RuntimeError("Kit exited: " + str(state["logs"][-4:]))
            return state["simulation"]

        async def wait(predicate, timeout=70):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                s = await status()
                if s.get("motion_error") or s.get("dataset_error"):
                    raise RuntimeError(str([s.get("motion_error"), s.get("dataset_error"), s.get("cloth")]))
                if predicate(s):
                    return s
                await asyncio.sleep(0.12)
            raise TimeoutError(
                str(
                    {
                        k: s.get(k)
                        for k in ("steps", "phase", "task_success", "cloth", "capture_frames", "arms")
                    }
                )
            )

        async def post(path, data=None):
            r = await client.post("/api/" + path, json=data)
            if not r.is_success:
                raise RuntimeError(path + ": " + r.text)
            return r.json()

        async def shots(phase):
            SNAPS.mkdir(parents=True, exist_ok=True)
            for cam in ("overview", "head"):
                filename = SNAPS / f"m5_cloth_{phase}_{cam}.jpg"
                filename.write_bytes(await m4.jpeg(client, cam))
                report.setdefault("snapshots", []).append(str(filename.relative_to(ROOT)))

        try:
            for _ in range(100):
                try:
                    if (await client.get("/")).is_success:
                        break
                except httpx.ConnectError:
                    pass
                await asyncio.sleep(0.15)
            await post("sim/start", {"headless": True, "accept_replay": True, "task_preset": "cloth_folding"})
            s = await wait(lambda s: s.get("ready") and s["steps"] >= 240, 180)
            await post("camera/overview_preset", {"preset": "table_close"})
            n = s["steps"]
            s = await wait(lambda s: s["steps"] >= n + 60)
            report["flat"] = {
                **s["cloth"],
                "steps": s["steps"],
                "gpu": s["physics_backend"],
                "measured_physics_hz": s["physics_hz"],
            }
            assert (
                s["physics_backend"] == "GPU"
                and s["cloth"]["on_table"]
                and 0.90 <= s["area_ratio"] <= 1.05
                and 0.747 <= s["cloth"]["min_z"] <= s["cloth"]["max_z"] < 0.76
            )
            await shots("flat")
            uv = [320, 240]
            assert math.dist(s["head_cloth_uv"], uv) < 65, s["head_cloth_uv"]
            result = await post(
                "control/pixel_target",
                {"camera": "head", "u": uv[0], "v": uv[1], "arm": "auto", "action": "hover"},
            )
            point = result["xyz_m"]
            corners = np.array(s["cloth"]["corners"])
            inside = np.all(corners.min(axis=0)[:2] <= point[:2]) and np.all(
                corners.max(axis=0)[:2] >= point[:2]
            )
            assert abs(point[2] - 0.75) < 0.03 and inside, (
                point,
                s["cloth"],
            )
            issued = s["steps"]
            s = await wait(lambda s: s["steps"] > issued + 90 and s.get("macro") is None)
            dest = s["arms"][result["arm"]]["tcp_xyz_m"]
            err = math.dist(dest, [point[0], point[1], point[2] + 0.08])
            report["pixel_hover"] = {"uv": uv, "target": point, "measured_tcp": dest, "error_m": err}
            assert err < 0.018, err
            # New attempt begins at reset and contains the complete macro.
            await post("action/reset_props")
            await post("datasets/toggle_auto_collect", {"enabled": True})
            before = {e["id"] for e in (await client.get("/api/datasets")).json()["episodes"]}
            await post("control/macro", {"name": "auto_fold_half"})
            s = await wait(lambda s: s.get("task_success") and not s.get("macro"), 100)
            report["folded"] = {**s["cloth"], "result": s["result"], "retracted": s["retracted"]}
            assert s["area_ratio"] <= 0.62 and s["cloth"]["on_table"] and s["retracted"]
            await shots("folded")
            s = await wait(lambda s: s.get("last_episode") and s["last_episode"] not in before, 180)
            rows = (await client.get("/api/datasets")).json()["episodes"]
            row = next(e for e in rows if e["id"] == s["last_episode"])
            path = Path(row["hdf5"])
            assert path.with_name(path.stem + "_meta.json").is_file() and (
                await client.get("/api/datasets/" + row["id"] + "/thumb")
            ).content.startswith(b"\xff\xd8")
            shapes = {}
            with h5py.File(path) as f:
                n = len(f["timestamps_s"])
                assert n == row["frames"] and n > 20
                assert np.allclose(np.diff(f["timestamps_s"][:]), 0.05, atol=1e-7)
                specs = {
                    "observations/qpos": (16,),
                    "observations/qvel": (16,),
                    "observations/tcp_pose": (2, 6),
                    "actions/joint_targets": (16,),
                    "task_metrics": (4,),
                }
                for cam in ("head", "left_wrist", "right_wrist"):
                    for mode, shape in (("rgb", (480, 640, 3)), ("depth", (480, 640))):
                        key = "observations/images/" + cam + "_" + mode
                        specs[key] = shape
                        assert (
                            np.any(f[key][0])
                            and np.any(f[key][-1])
                            and f[key].dtype == np.dtype("uint8" if mode == "rgb" else "uint16")
                        )
                for k, shape in specs.items():
                    assert f[k].shape == (n, *shape) and f[k].compression == "gzip"
                    shapes[k] = list(f[k].shape)
                assert (
                    f["task_metrics"][-1, 3] == 1 and np.max(np.ptp(f["observations/qpos"][:], axis=0)) > 0.1
                )
            report["episode"] = {**row, "shapes": shapes, "bytes": path.stat().st_size}
            with tempfile.TemporaryDirectory(dir=ROOT / "runtime", ignore_cleanup_errors=True) as profile:
                browser = m4.Browser(profile)
                try:
                    await browser.attach(client)
                    await browser.until(
                        "!!(document.querySelector('#lamp.on') && document.querySelector('[data-tab=dataset]'))"
                    )
                    assert await browser.js(
                        "!document.querySelector('.toast') && !!document.querySelector('#head') && !!document.querySelector('#left_wrist') && !!document.querySelector('#right_wrist')"
                    ), "Unexpected initial toast or missing camera img ids"
                    await browser.js("document.querySelector('[data-tab=dataset]').click()")
                    await browser.until(
                        "document.querySelector('#cards article img')?.naturalWidth === 480 && !document.querySelector('#dataset').hidden"
                    )
                    await browser.until("""(() => {
                        const image=document.querySelector('#overview');
                        if(!image.naturalWidth)return false;
                        const c=document.createElement('canvas'); c.width=40;c.height=30;
                        const ctx=c.getContext('2d');ctx.drawImage(image,0,0,40,30);
                        return ctx.getImageData(0,0,40,30).data.filter((v,i)=>i%4===0 && v>80).length>60;
                    })()""")
                    report["browser"] = {"live_overview": True, "episode_card": True}
                finally:
                    await browser.close()
            await post("scene/visual_preset", {"preset": "warm_home"})
            await post("control/macro", {"name": "auto_fold_quarter"})
            s = await wait(lambda s: s["result"] == "quarter" and s["task_success"] and not s["macro"], 100)
            s = await wait(lambda s: s.get("last_episode") not in (None, row["id"]), 90)
            report["quarter"] = {
                "episode": s["last_episode"],
                "area_ratio": s["area_ratio"],
                "on_table": s["on_table"],
                "visual_preset": s["visual_preset"],
            }
            await post(
                "sim/restart", {"headless": True, "task_preset": "rigid_pick_place", "auto_collect": False}
            )
            s = await wait(lambda s: s.get("ready") and s.get("task_preset") == "rigid_pick_place", 180)
            await post("control/macro", {"name": "auto_pick_cube_to_bucket"})
            s = await wait(lambda s: s["task_success"] and not s["macro"], 70)
            report["rigid_macro"] = {"result": s["result"], "positions": s["props_xyz_m"]}
            assert s["result"] == "RedCube"
            await post(
                "sim/restart",
                {
                    "headless": True,
                    "task_preset": "cloth_folding",
                    "cloth_asset": "tshirt_flat",
                    "auto_collect": False,
                },
            )
            s = await wait(
                lambda s: s.get("ready") and s.get("cloth_asset") == "tshirt_flat" and s["steps"] >= 120, 180
            )
            report["tshirt"] = {
                "area_ratio": s["area_ratio"],
                "on_table": s["on_table"],
                "corners": s["cloth"]["corners"],
            }
            assert s["on_table"] and 0.90 <= s["area_ratio"] <= 1.05
            # Reproduce the keyboard workflow, including a speed update during closure.
            arm = "right"
            await post("control/gripper", {"arm": arm, "opening_m": 0.07})
            picked = await post(
                "control/pixel_target", {"camera": "head", "u": 320, "v": 240, "arm": arm, "action": "hover"}
            )
            s = await wait(
                lambda s: (
                    not s.get("macro")
                    and s["arms"][arm]["actual"][6] > 0.065
                    and abs(s["arms"][arm]["tcp_xyz_m"][2] - picked["xyz_m"][2] - 0.08) < 0.012
                )
            )
            contact = [*picked["xyz_m"][:2], 0.768]
            await post(
                "control/move_tcp",
                {"arm": arm, "xyz_m": contact, "rpy_rad": np.deg2rad(s["arms"][arm]["tcp_rpy_deg"]).tolist()},
            )
            # Contact with the table can deflect the open fingers laterally.
            # The subsequent lift must move real solver vertices with the pads.
            await wait(
                lambda s: (
                    abs(s["arms"][arm]["tcp_xyz_m"][2] - contact[2]) < 0.006
                    and math.dist(s["arms"][arm]["tcp_xyz_m"][:2], contact[:2]) < 0.025
                )
            )
            await post("control/gripper", {"arm": arm, "opening_m": 0.0})
            jog = {"arm": arm, "xyz_m_s": [0.0, 0.0, 0.0]}
            await post("control/velocity_jog", jog)
            s = await wait(lambda s: 1 in s.get("pinched", []), 18)
            initial_z = s["arms"][arm]["tcp_xyz_m"][2]
            deadline = time.monotonic() + 18
            while time.monotonic() < deadline:
                await post("control/velocity_jog", {**jog, "xyz_m_s": [0.0, 0.0, 0.12]})
                await asyncio.sleep(0.08)
                s = await status()
                if s["arms"][arm]["tcp_xyz_m"][2] > initial_z + 0.035:
                    break
            await post("control/velocity_jog", jog)
            assert (
                1 in s["pinched"]
                and s["arms"][arm]["tcp_xyz_m"][2] > initial_z + 0.035
                and s["cloth"]["max_z"] > initial_z + 0.012
            ), s["cloth"]
            report["manual_cloth_grip"] = {
                "tcp_lift_m": s["arms"][arm]["tcp_xyz_m"][2] - initial_z,
                "garment_max_z_m": s["cloth"]["max_z"],
            }
            await post("control/gripper", {"arm": arm, "opening_m": 0.07})
            await wait(lambda s: not s["pinched"] and s["arms"][arm]["actual"][6] > 0.055)
            rejected_quarter = await client.post("/api/control/macro", json={"name": "auto_fold_quarter"})
            assert rejected_quarter.status_code in (400, 409), rejected_quarter.text
            # Explicitly reset after manual cloth grip (auto_fold_half refuses non-canonical shirts)
            # and complete a full T-shirt fold.
            await post("action/reset_props")
            reset_step = (await status())["steps"]
            await wait(
                lambda s: s["steps"] >= reset_step + 24 and s["cloth"]["on_table"] and s["garment_obs"]["canonical"],
                30,
            )
            await post("control/macro", {"name": "auto_fold_half"})
            s = await wait(lambda s: s.get("task_success") and not s.get("macro"), 160)
            assert (
                s["result"] == "half"
                and s["retracted"]
                and all(s["shirt_checks"].values())
                and s["hem_skew_mm"] <= 14
                and s["cloth"]["cuff_offset_mm"] <= 90
            ), s
            report["tshirt_fold"] = {
                "area_ratio": s["area_ratio"],
                "hem_skew_mm": s["hem_skew_mm"],
                "peak_height_mm": s["peak_height_mm"],
                "height_p95_mm": s["height_p95_mm"],
                "cuff_offset_mm": s["cloth"]["cuff_offset_mm"],
                "shirt_checks": s["shirt_checks"],
                "corner_heights_mm": s["cloth"]["corner_heights_mm"],
            }
        finally:
            try:
                await post("sim/stop")
            finally:
                event.set()
                await asyncio.to_thread(gateway.join, 25)
                if gateway.is_alive():
                    gateway.terminate()
                    gateway.join(5)
                remaining = [
                    pid
                    for pid, t in owned.items()
                    if psutil.pid_exists(pid) and psutil.Process(pid).create_time() == t
                ]
                report["cleanup"] = {"remaining_pids": remaining, "gateway_exit": gateway.exitcode}
                m4.free_ports()
                report["cleanup"]["released_ports"] = [8080, 8081, 8301, 8302]
                assert not remaining and gateway.exitcode == 0


async def run():
    report = {"passed": False, "started": datetime.now().astimezone().isoformat()}
    m4.SNAPS = ROOT / "runtime/m5-rigid-snapshots"
    for key, fn in (("cloth", cloth_run), ("m4", m4.run), ("m2", m2.verify)):
        part = report.setdefault(key, {})
        try:
            await fn(part)
            part["passed"] = True
        except Exception:  # noqa: BLE001 - preserve each independent acceptance failure
            part["passed"] = False
            part["error"] = traceback.format_exc()
        print(key, part["passed"], part.get("error", ""), flush=True)
        save(report)
    report["passed"] = all(report[k]["passed"] for k in ("cloth", "m4", "m2"))
    save(report)
    return report["passed"]


if __name__ == "__main__":
    raise SystemExit(0 if asyncio.run(run()) else 1)

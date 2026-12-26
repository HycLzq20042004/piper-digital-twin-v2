"""Run PhysX T-shirt trials without RTX or recording. Invoke with Isaac Sim python.bat.

Example: scripts/verify_prod_unfold.py --out <directory> ARM:17 ARM:18 L1:101 L2:201
Only the initial scramble may replace mesh coordinates. All manipulation uses
the production controller and solver. A trial cannot reset the cloth mid-run.
"""

import argparse
import json
import os
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class DummyBridge:
    def __init__(self):
        self.frames = {}
        self.status = {}

    def take(self, mode=None):
        return {}

    def rates(self):
        return {"left": 0, "right": 0}


class PhysicsOnlyViews:
    mode = "rgb"
    preset = "table_close"
    replaying = False

    def project_head(self, point):
        return None

    def for_replay(self, enabled):
        self.replaying = enabled


def measure_motion(trace):
    """Use phase-entry samples up to the end marker, excluding post-release observation."""
    steps = {}
    simultaneous = {"sleeves": False, "hem": False}
    for row, following in pairwise(trace):
        phase = row["phase"]
        if not phase:
            continue
        steps[phase] = steps.get(phase, 0) + following["step"] - row["step"]
        if phase in simultaneous and row["held"] == [0, 1]:
            simultaneous[phase] = True
    return {"physics_steps": sum(steps.values()), "phase_steps": steps, "bilateral": simultaneous}


def confirmed_gather(row, seed, end_step):
    """Require the same completed, matching history entry as the web console."""
    return bool(
        row and row.get("macro") == "auto_gather_and_fold"
        and row.get("seed") == seed and row.get("level") == "ARM"
        and row.get("finish_step") == end_step and row.get("post_step") == end_step + 180
        and row.get("post_check") == "confirmed" and row.get("passed")
    )


def main():
    from cloth_builder import SHIRT_FABRICS

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shirt-material", choices=tuple(SHIRT_FABRICS), default="heavy")
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()
    for case in args.cases:
        level, _, seed = case.partition(":")
        if level not in ("FRESH", "ARM", "L1", "L2") or not seed.isdecimal() or int(seed) > 2147483647:
            parser.error(f"Expected ARM, L1, L2 or FRESH and a seed, got {case!r}")
    sys.argv[1:] = []
    run = args.out.resolve()
    run.mkdir(exist_ok=True, parents=True)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "width": 320,
            "height": 240,
            "multi_gpu": False,
            "renderer": "MinimalRendering",
            "minimal_shading_mode": 4,
            "limit_cpu_threads": 4,
            "disable_viewport_updates": True,
            "extra_args": [
                "--portable",
                "--portable-root",
                str(run.parent / "kit_sim"),
                "--/app/file/ignoreUnsavedOnExit=true",
                "--ext-folder", str(Path(os.environ["ISAAC_PATH"]) / "extscache"),
            ],
        },
        experience=str(ROOT / "config/piper_physics.kit"),
    )
    try:
        import omni.timeline
        import omni.usd
        import yaml
        from cloth_builder import Cloth
        from contact_monitor import ContactMonitor
        from garment_perception import SimTeacherPerception
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import PhysxSchema
        from sim_service import Controller

        cfg = yaml.safe_load(
            (ROOT / "config/rig_config.yaml").read_text(encoding="utf-8")
        )
        cfg["task_preset"] = "cloth_folding"
        cfg["cloth_asset"] = "tshirt_flat"
        cfg["visual_preset"] = "studio_clean"

        ctx = omni.usd.get_context()
        assert ctx.open_stage(str(ROOT / "scenes/main_digital_twin.usda"))
        stage = ctx.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        stage.DefinePrim("/World/Room", "Xform").GetReferences().AddReference(
            str(ROOT / "scenes/realistic_room_env.usda")
        )
        stage.GetPrimAtPath("/World/Environment/Props").SetActive(False)
        phys = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/PhysicsScene"))
        phys.CreateEnableGPUDynamicsAttr(True)
        phys.CreateBroadphaseTypeAttr("GPU")
        SimulationManager.set_backend("warp")
        SimulationManager.set_device("cuda:0")

        cfg["shirt_material"] = args.shirt_material
        cloth = Cloth(stage, "tshirt_flat", args.shirt_material)
        cfg["fabric"] = cloth.fabric
        contacts = ContactMonitor(
            stage, [cfg["arms"][s]["prim_path"] for s in ("left", "right")]
        )
        views = PhysicsOnlyViews()
        for _ in range(4):
            app.update()
        timeline = omni.timeline.get_timeline_interface()
        timeline.set_looping(True)
        print("Physics starting", flush=True)
        timeline.play()
        for _ in range(4):
            app.update()

        print("Binding cloth", flush=True)
        bridge = DummyBridge()
        control = Controller(cfg, bridge, views, stage, contacts)
        control.cloth = cloth
        control.dataset.enabled = False
        cloth.bind()
        control.perception = SimTeacherPerception(cloth, cfg["work_table"]["top_z_m"])
        control.stand_goal[:] = [0.12, 0.51]
        control.visual(cfg["visual_preset"])
        dt = SimulationManager.get_physics_dt()
        assert abs(dt - 1 / 120) < 1e-6

        def advance(n):
            for _ in range(n):
                control.advance(dt, SimulationManager.step)

        def read(points):
            m = cloth.metrics(points=points)
            o = control.perception.observe(points=points, metrics=m)
            return {
                "step": control.steps,
                "phase": control.motion.phase,
                "area": round(m["area_ratio"], 4),
                "yaw": round(o["yaw_deg"], 2),
                "peak": round(o["peak_mm"], 2),
                "p95": round(m["height_p95_mm"], 2),
                "hem": round(m["hem_skew_mm"], 2),
                "cuff": round(m["cuff_offset_mm"], 2),
                "canonical": o["canonical"],
                "on_table": o["on_table"],
                "edge_clearance_mm": o["edge_clearance_mm"],
                "last_pinch": dict(control.motion.last_pinch),
                "center": o["center_xy"],
                "tucked": o["cuff_inward_sides"],
                "held": sorted(control.motion.held),
                "error": control.motion.error,
            }

        def forbidden_reset():
            raise AssertionError("Unexpected reset during trial")

        original_reset = cloth.reset
        print("Solver ready", flush=True)
        advance(120)
        outcomes = []
        for number, case in enumerate(args.cases):
            if (run / "STOP").exists():
                break
            level, seed = case.split(":")
            seed = int(seed)
            tag = f"{number:02d}_{level}_{seed}"
            t = time.monotonic()
            cloth.reset = original_reset
            control.command("/reset_props", {})
            advance(84)
            cloth.reset = forbidden_reset
            if level in ("L1", "L2"):
                info = control.command(
                    "/scramble_cloth", {"level": level, "seed": seed}
                )
                advance(info["settle_steps"] + 24)
            motion = control.motion
            trace = []
            nodes = {}

            def record(label, trace=trace, nodes=nodes, tag=tag):
                points = cloth.points()
                item = read(points)
                trace.append(item)
                nodes[f"{control.steps}_{label}"] = points
                print(
                    tag,
                    label,
                    *(
                        item[k]
                        for k in (
                            "step",
                            "area",
                            "yaw",
                            "peak",
                            "p95",
                            "hem",
                            "cuff",
                            "held",
                            "error",
                        )
                    ),
                    flush=True,
                )
                return item

            start = record("start")
            macro = {"FRESH": "auto_fold_half", "ARM": "auto_gather_and_fold"}.get(
                level, "auto_unfold_and_fold"
            )
            motion_start = time.monotonic()
            control.command("/macro", {"name": macro, "seed": seed})
            last = None
            for _ in range(24000):
                if motion.name is None:
                    break
                if last != motion.phase:
                    last = motion.phase
                    record(last)
                advance(1)
            else:
                raise TimeoutError(tag)
            motion_s = time.monotonic() - motion_start
            end = record("end")
            timing = measure_motion(trace)
            control.publish()
            accepted = bool(bridge.status["task_success"])
            advance(180)
            control.publish()
            final = record("rest")
            st = bridge.status
            history = st.get("fold_history") or []
            row = history[-1] if history and history[-1].get("finish_step") == end["step"] else None
            phases = {row["phase"] for row in trace}
            completed = accepted and "inspect" in phases and all(timing["bilateral"].values())
            if level != "FRESH":
                completed = completed and st["preparation"].get("flat", {}).get("passed", False)
            if level == "ARM":
                completed = completed and {"settle", "verify_flat"}.issubset(phases) and any(
                    sample["phase"] == "gather" and sample["held"] == [0, 1] for sample in trace
                )
                completed = completed and confirmed_gather(row, seed, end["step"])
            repair = st.get("fold_repair") or {}
            passes = repair.get("passes", [])
            result = {
                "case": case,
                "repair": repair,
                "fold_control": st.get("fold_control"),
                "cost": {k: round(v, 3) for k, v in control.cycle_cost.items()},
                "repair_count": len(passes),
                "passed_at_finish": accepted,
                "fold_result": row,
                "motion_hz": round(timing["physics_steps"] / max(1e-6, motion_s), 2),
                "elapsed": round(time.monotonic() - t, 1),
                "motion_elapsed_s": round(motion_s, 2),
                "fabric": cloth.fabric,
                **timing,
                "success": bool(completed and st["task_success"] and st["retracted"] and not motion.error and not motion.held),
                "checks": st.get("shirt_checks"),
                "initial": start,
                "final": final,
                "preparation": st.get("preparation"),
                "trace": trace,
            }
            (run / (tag + ".json")).write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
            )
            np.savez_compressed(run / (tag + ".npz"), **nodes)
            outcomes.append((level, result["success"], len(passes), motion_s, timing["physics_steps"]))
            print(
                "RESULT",
                tag,
                result["success"],
                result["elapsed"],
                result["checks"],
                flush=True,
            )
        print("TOTAL", sum(x[1] for x in outcomes), "/", len(outcomes), flush=True)
        full = [x for x in outcomes if x[0] == "ARM"]
        if full:
            passed = [x for x in full if x[1]]
            print(
                "ARM",
                json.dumps({
                    "count": len(full),
                    "direct": sum(ok and n == 0 for _, ok, n, _, _ in full),
                    "recovered": sum(ok and n > 0 for _, ok, n, _, _ in full),
                    "success_rate": sum(x[1] for x in full) / len(full),
                    "median_s": float(np.median([x[3] for x in full])),
                    "median_steps": float(np.median([x[4] for x in full])),
                    "successful_median_s": float(np.median([x[3] for x in passed])) if passed else None,
                    "successful_median_steps": float(np.median([x[4] for x in passed])) if passed else None,
                }),
                flush=True,
            )
        control.dataset.close()
    finally:
        app.close()


if __name__ == "__main__":
    main()

"""Read-only M1 headless verification for PiPER Digital Twin v2.

Run with Isaac Sim 6.2 Python:
    D:\\IsaacSim\\6.2.0\\python.bat scripts\\verify_m1_stage.py

Strictly read-only: never modifies scenes/, assets/, or config/.
Checks:
  1. Zero absolute drive-letter paths (C:/, D:/, etc.) in scenes/*.usda and zero unresolved USD references.
  2. /World/LeftArm and /World/RightArm both have PhysicsArticulationRootAPI, 8 drivable joints (J1-J6 + J7/J8),
     and measured base-link spacing matches config/rig_config.yaml within 1.0 mm (REP-103: Left +Y, Right -Y).
  3. All required workstation structures (Table Top/Legs/Beams, OfficialV2Stand, Gantry) and test props
     (RedCube, TestBall, GreenBucket) have PhysicsCollisionAPI enabled; 3 camera mounts exist with calibrated=False.
  4. 60 real PhysX steps (0.50 s at 120 Hz) in headless Isaac Sim 6.2 confirm arms and props stay stable on the
     table without penetration, falling, or flying away.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "rig_config.yaml"
SCENES_DIR = PROJECT_ROOT / "scenes"
MAIN_STAGE = SCENES_DIR / "main_digital_twin.usda"

ABS_DRIVE_RE = re.compile(r"[A-Za-z]:[\\/]")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def check_usda_text_no_abs_paths() -> tuple[bool, list[str]]:
    violations: list[str] = []
    usda_files = sorted(SCENES_DIR.glob("*.usda"))
    if not usda_files:
        return False, ["No .usda files found in scenes/"]
    for f in usda_files:
        for lineno, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if ABS_DRIVE_RE.search(line):
                violations.append(f"{f.name}:{lineno}: {line.strip()}")
    return len(violations) == 0, violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--steps", type=int, default=60, help="PhysX steps to simulate (default 60 = 0.50 s at 120 Hz)")
    args, _ = parser.parse_known_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    expected_spacing = float(cfg["arms"]["spacing_m"])
    table_top_z = float(cfg["workstation"]["table"]["top_z_m"])

    # Pre-Kit static file checks
    piper_path = (SCENES_DIR / cfg["arms"]["asset_rel_path"]).resolve()
    piper_sha = sha256_file(piper_path)
    sha_ok = piper_sha == cfg["arms"]["expected_asset_sha256"].lower()
    no_abs_ok, abs_violations = check_usda_text_no_abs_paths()

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 640, "height": 480})
    exit_code = 0
    try:
        import numpy as np
        import omni.physx
        import omni.timeline
        import omni.usd
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        t0 = time.perf_counter()
        ctx = omni.usd.get_context()
        ok_open = ctx.open_stage(str(MAIN_STAGE))
        if not ok_open:
            raise RuntimeError(f"Failed to open {MAIN_STAGE}")
        for _ in range(5):
            app.update()

        stage = ctx.get_stage()
        if stage is None:
            raise RuntimeError("Stage is None after open_stage")

        # ------------------------------------------------------------------
        # CHECK 1: Relative references, zero unresolved refs, zero composition errors
        # ------------------------------------------------------------------
        unresolved_refs: list[str] = []
        abs_ref_paths: list[str] = []
        checked_refs = 0

        def inspect_layer(layer: Sdf.Layer, visited: set[str]) -> None:
            nonlocal checked_refs
            key = str(Path(layer.realPath).resolve()) if layer.realPath else layer.identifier
            if key in visited:
                return
            visited.add(key)
            base_dir = Path(layer.realPath).parent if layer.realPath else SCENES_DIR

            for sub in layer.subLayerPaths:
                checked_refs += 1
                if ABS_DRIVE_RE.search(sub):
                    abs_ref_paths.append(f"{layer.identifier} subLayer -> {sub}")
                resolved = (base_dir / sub).resolve()
                if not resolved.is_file():
                    unresolved_refs.append(f"{layer.identifier} subLayer -> {sub}")
                else:
                    sub_layer = Sdf.Layer.FindOrOpen(str(resolved))
                    if sub_layer:
                        inspect_layer(sub_layer, visited)

            def walk_spec(spec: Sdf.PrimSpec) -> None:
                nonlocal checked_refs
                for ref in spec.referenceList.GetAddedOrExplicitItems():
                    if not ref.assetPath:
                        continue
                    checked_refs += 1
                    if ABS_DRIVE_RE.search(ref.assetPath):
                        abs_ref_paths.append(f"{layer.identifier} {spec.path} ref -> {ref.assetPath}")
                    resolved = (base_dir / ref.assetPath).resolve()
                    if not resolved.is_file():
                        unresolved_refs.append(f"{layer.identifier} {spec.path} ref -> {ref.assetPath}")
                    elif resolved.suffix.lower() in (".usda", ".usd", ".usdc"):
                        ref_layer = Sdf.Layer.FindOrOpen(str(resolved))
                        if ref_layer:
                            inspect_layer(ref_layer, visited)
                for pl in spec.payloadList.GetAddedOrExplicitItems():
                    if not pl.assetPath:
                        continue
                    checked_refs += 1
                    if ABS_DRIVE_RE.search(pl.assetPath):
                        abs_ref_paths.append(f"{layer.identifier} {spec.path} payload -> {pl.assetPath}")
                    resolved = (base_dir / pl.assetPath).resolve()
                    if not resolved.is_file():
                        unresolved_refs.append(f"{layer.identifier} {spec.path} payload -> {pl.assetPath}")
                for child in spec.nameChildren:
                    walk_spec(child)

            for root_spec in layer.rootPrims:
                walk_spec(root_spec)

        inspect_layer(stage.GetRootLayer(), set())
        comp_errors = [str(e) for e in stage.GetCompositionErrors()]
        check1_pass = no_abs_ok and not abs_ref_paths and not unresolved_refs and not comp_errors

        # ------------------------------------------------------------------
        # CHECK 2: Dual arms ArticulationRoot, 8 drivable joints, base spacing, camera mounts
        # ------------------------------------------------------------------
        arm_details: dict[str, dict] = {}
        xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
        for side, arm_path in (("left", "/World/LeftArm"), ("right", "/World/RightArm")):
            arm_prim = stage.GetPrimAtPath(arm_path)
            if not arm_prim.IsValid():
                raise RuntimeError(f"Missing arm prim: {arm_path}")
            art_roots = []
            for p in Usd.PrimRange(arm_prim):
                if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                    art_roots.append(str(p.GetPath()))
            drivable_joints = []
            for j in range(1, 9):
                jp = stage.GetPrimAtPath(f"{arm_path}/joints/joint{j}")
                drive_type = "angular" if j <= 6 else "linear"
                if jp.IsValid() and jp.HasAPI(UsdPhysics.DriveAPI, drive_type):
                    drv = UsdPhysics.DriveAPI.Get(jp, drive_type)
                    stiff = drv.GetStiffnessAttr().Get() or 0.0
                    damp = drv.GetDampingAttr().Get() or 0.0
                    fmax = drv.GetMaxForceAttr().Get() or 0.0
                    if stiff > 0.0 and fmax > 0.0:
                        drivable_joints.append({
                            "name": f"joint{j}",
                            "drive": drive_type,
                            "stiffness_usd": round(float(stiff), 4),
                            "damping_usd": round(float(damp), 4),
                            "max_force": float(fmax),
                        })
            base_prim = stage.GetPrimAtPath(f"{arm_path}/base_link")
            base_world = xcache.GetLocalToWorldTransform(base_prim).ExtractTranslation()
            arm_details[side] = {
                "prim_path": arm_path,
                "articulation_roots": art_roots,
                "drivable_joint_count": len(drivable_joints),
                "drivable_joints": [j["name"] for j in drivable_joints],
                "usd_base_world_m": [round(float(base_world[k]), 6) for k in range(3)],
            }

        l_pos = np.array(arm_details["left"]["usd_base_world_m"], dtype=float)
        r_pos = np.array(arm_details["right"]["usd_base_world_m"], dtype=float)
        usd_spacing = float(np.linalg.norm(l_pos - r_pos))
        spacing_err_mm = abs(usd_spacing - expected_spacing) * 1000.0
        rep103_ok = bool(l_pos[1] > 0.0 and r_pos[1] < 0.0)

        cam_mounts = {}
        for cname, ccfg in cfg["cameras"].items():
            mpath = f"{ccfg['parent_prim_path']}/{ccfg['mount_prim_name']}"
            mprim = stage.GetPrimAtPath(mpath)
            cam_mounts[cname] = {
                "prim_path": mpath,
                "valid": bool(mprim.IsValid()),
                "calibrated": mprim.GetCustomDataByKey("calibrated") if mprim.IsValid() else None,
                "serial": mprim.GetCustomDataByKey("serial") if mprim.IsValid() else None,
            }

        check2_pass = (
            all(len(d["articulation_roots"]) >= 1 and d["drivable_joint_count"] == 8 for d in arm_details.values())
            and spacing_err_mm < 1.0
            and rep103_ok
            and all(m["valid"] and m["calibrated"] is False for m in cam_mounts.values())
        )

        # ------------------------------------------------------------------
        # CHECK 3: Colliders on Table (Top/Legs/Beams), Stand, Gantry, Props
        # ------------------------------------------------------------------
        required_colliders = [
            "/World/WorkstationRig/GroundPlane/CollisionPlane",
            "/World/WorkstationRig/Table/Top",
            "/World/WorkstationRig/Table/Leg_FL",
            "/World/WorkstationRig/Table/Leg_FR",
            "/World/WorkstationRig/Table/Leg_RL",
            "/World/WorkstationRig/Table/Leg_RR",
            "/World/WorkstationRig/Table/Beam_Front",
            "/World/WorkstationRig/Table/Beam_Rear",
            "/World/WorkstationRig/Table/Beam_Left",
            "/World/WorkstationRig/Table/Beam_Right",
            "/World/WorkstationRig/OfficialV2Stand/Frame",
            "/World/WorkstationRig/OfficialV2Stand/CameraBracket",
            "/World/WorkstationRig/Gantry/Upright_Left",
            "/World/WorkstationRig/Gantry/Upright_Right",
            "/World/WorkstationRig/Gantry/Crossbar_Rear",
            "/World/WorkstationRig/Gantry/OverheadBoom",
            "/World/WorkstationRig/Gantry/HeadCameraPlate",
            "/World/Environment/Props/RedCube",
            "/World/Environment/Props/TestBall",
            "/World/Environment/Props/GreenBucket/Bottom",
        ]
        wall_segs = int(cfg["props"]["green_bucket"]["wall_segments"])
        for i in range(wall_segs):
            required_colliders.append(f"/World/Environment/Props/GreenBucket/Wall_{i:02d}")

        missing_colliders = []
        for cpath in required_colliders:
            p = stage.GetPrimAtPath(cpath)
            if not p.IsValid() or not p.HasAPI(UsdPhysics.CollisionAPI):
                missing_colliders.append(f"{cpath} (missing prim or CollisionAPI)")
                continue
            en = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            if en is False:
                missing_colliders.append(f"{cpath} (collisionEnabled=False)")

        # ------------------------------------------------------------------
        # CHECK 4: 60 real PhysX steps (0.50 s at 120 Hz) stability verification
        # ------------------------------------------------------------------
        arms_view = Articulation(["/World/LeftArm", "/World/RightArm"])
        base_links = RigidPrim(["/World/LeftArm/base_link", "/World/RightArm/base_link"])
        prop_paths = [
            "/World/Environment/Props/RedCube",
            "/World/Environment/Props/TestBall",
            "/World/Environment/Props/GreenBucket",
        ]
        props_view = RigidPrim(prop_paths)

        step_count = 0
        sim_time_s = 0.0

        def on_physics_step(dt: float) -> None:
            nonlocal step_count, sim_time_s
            step_count += 1
            sim_time_s += float(dt)

        sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_physics_step)
        timeline = omni.timeline.get_timeline_interface()
        timeline.play()

        # Wait for first physics initialization tick
        app.update()
        init_base_pos, _ = base_links.get_world_poses()
        init_base_pos = init_base_pos.numpy().copy()
        init_prop_pos, _ = props_view.get_world_poses()
        init_prop_pos = init_prop_pos.numpy().copy()
        init_dof_names = list(arms_view.dof_names)
        init_dof_pos = arms_view.get_dof_positions().numpy().copy()

        max_updates = 200
        updates = 0
        while step_count < args.steps and updates < max_updates:
            app.update()
            updates += 1

        final_base_pos, _ = base_links.get_world_poses()
        final_base_pos = final_base_pos.numpy().copy()
        final_prop_pos, _ = props_view.get_world_poses()
        final_prop_pos = final_prop_pos.numpy().copy()
        prop_lin_vel, prop_ang_vel = props_view.get_velocities()
        prop_lin_vel = prop_lin_vel.numpy().copy()
        final_dof_pos = arms_view.get_dof_positions().numpy().copy()
        final_dof_vel = arms_view.get_dof_velocities().numpy().copy()

        sub = None
        timeline.stop()

        phys_spacing = float(np.linalg.norm(final_base_pos[0] - final_base_pos[1]))
        phys_spacing_err_mm = abs(phys_spacing - expected_spacing) * 1000.0
        base_drift_mm = float(np.max(np.linalg.norm(final_base_pos - init_base_pos, axis=1))) * 1000.0
        max_joint_drift = float(np.max(np.abs(final_dof_pos - init_dof_pos)))
        max_joint_speed = float(np.max(np.abs(final_dof_vel)))

        # Expected bottom Z offset from prim origin for each prop
        prop_half_h = [
            float(cfg["props"]["red_cube"]["size_xyz_m"][2]) / 2.0,
            float(cfg["props"]["test_ball"]["radius_m"]),
            0.0,  # GreenBucket origin is at its base
        ]
        prop_report = {}
        props_stable = True
        for idx, name in enumerate(("RedCube", "TestBall", "GreenBucket")):
            dp = final_prop_pos[idx] - init_prop_pos[idx]
            xy_drift_mm = float(math.hypot(dp[0], dp[1])) * 1000.0
            z_bottom = float(final_prop_pos[idx][2]) - prop_half_h[idx]
            z_err_mm = (z_bottom - table_top_z) * 1000.0
            speed = float(np.linalg.norm(prop_lin_vel[idx]))
            ok = (xy_drift_mm < 5.0) and (-3.0 <= z_err_mm <= 5.0) and (speed < 0.05)
            if not ok:
                props_stable = False
            prop_report[name] = {
                "init_pos_m": [round(float(x), 5) for x in init_prop_pos[idx]],
                "final_pos_m": [round(float(x), 5) for x in final_prop_pos[idx]],
                "bottom_z_m": round(z_bottom, 5),
                "bottom_vs_table_mm": round(z_err_mm, 3),
                "xy_drift_mm": round(xy_drift_mm, 3),
                "final_speed_m_s": round(speed, 5),
                "stable": ok,
            }

        arms_stable = (
            len(init_dof_names) == 8
            and phys_spacing_err_mm < 1.0
            and base_drift_mm < 1.0
            and max_joint_drift < 0.15
            and max_joint_speed < 0.5
        )
        check3_4_pass = (not missing_colliders) and (step_count >= args.steps) and arms_stable and props_stable

        overall = sha_ok and check1_pass and check2_pass and check3_4_pass

        summary = {
            "overall_pass": overall,
            "elapsed_wall_s": round(time.perf_counter() - t0, 2),
            "config_path": str(args.config),
            "piper_usdc_sha256": piper_sha,
            "piper_usdc_sha256_pass": sha_ok,
            "check1_paths_and_refs": {
                "pass": check1_pass,
                "usda_text_no_abs_paths": no_abs_ok,
                "abs_violations": abs_violations,
                "abs_ref_paths": abs_ref_paths,
                "checked_references": checked_refs,
                "unresolved_references": unresolved_refs,
                "composition_errors": comp_errors,
            },
            "check2_arms_and_cameras": {
                "pass": check2_pass,
                "expected_spacing_m": expected_spacing,
                "usd_measured_spacing_m": round(usd_spacing, 6),
                "usd_spacing_error_mm": round(spacing_err_mm, 4),
                "rep103_left_pos_y_right_neg_y": rep103_ok,
                "arms": arm_details,
                "camera_mounts": cam_mounts,
            },
            "check3_colliders": {
                "pass": not missing_colliders,
                "checked_count": len(required_colliders),
                "missing_or_disabled": missing_colliders,
            },
            "check4_physics_60_steps": {
                "pass": (step_count >= args.steps) and arms_stable and props_stable,
                "physics_steps_executed": step_count,
                "simulated_time_s": round(sim_time_s, 4),
                "articulation_dof_names": init_dof_names,
                "phys_measured_spacing_m": round(phys_spacing, 6),
                "phys_spacing_error_mm": round(phys_spacing_err_mm, 4),
                "max_arm_base_drift_mm": round(base_drift_mm, 4),
                "max_joint_drift_rad": round(max_joint_drift, 5),
                "max_joint_speed_rad_s": round(max_joint_speed, 5),
                "arms_stable": arms_stable,
                "props_stable": props_stable,
                "props": prop_report,
            },
        }
        print("M1_VERIFY_RESULT_BEGIN")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        print("M1_VERIFY_RESULT_END", flush=True)
        if not overall:
            exit_code = 1
    finally:
        app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

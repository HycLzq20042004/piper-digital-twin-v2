"""Read-only M1.5 headless verification for PiPER Digital Twin v2 (Cobot Magic Tracer2 mobile workstation).

Run with Isaac Sim 6.2 Python:
    D:\\IsaacSim\\6.2.0\\python.bat scripts\\verify_m1_stage.py

Strictly read-only: never modifies scenes/, assets/, or config/.
Checks:
  1. Zero absolute drive-letter paths (C:/, D:/) in scenes/*.usda, zero unresolved USD references,
     zero composition errors, and zero external dependencies in assets/workstation/cobot_magic_tracer2_body.usd.
  2. /World/LeftArm & /World/RightArm match exact official Cobot Magic coordinates (+0.23875, +-0.300, +0.775)
     and rear masters (-0.379, +-0.3075, +0.901) within 1.0 mm, have PhysicsArticulationRootAPI + 8 drivable joints (J1-J8), and 3 camera mounts exist
     (HeadCameraMount under mid_camera_link at lifted/pitched pose, Left/Right wrist mounts, calibrated=False).
  3. All 46 required colliders (GroundPlane, Tracer2 chassis/wheels/body/camera stand, front WorkTable Top/Legs/Beams,
     RedCube, TestBall, GreenBucket) have PhysicsCollisionAPI enabled, and chassis vs front WorkTable have positive X clearance.
  4. 60 real PhysX steps (0.50 s at 120 Hz) in headless Isaac Sim 6.2 confirm parked chassis, camera stand, dual arms,
     and all 3 props on the front table remain completely stable without penetration, falling, or flying away.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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
    ch_cfg = cfg["robot_chassis"]
    arms_cfg = cfg["arms"]
    tbl_cfg = cfg["work_table"]

    expected_spacing = float(arms_cfg["spacing_m"])
    table_top_z = float(tbl_cfg["top_z_m"])
    ch_pos = [float(v) for v in ch_cfg["parked_pose_xyz_m"]]
    expected_left_xyz = [ch_pos[0] + float(arms_cfg["base_x_m"]), ch_pos[1] + expected_spacing / 2.0, ch_pos[2] + float(arms_cfg["base_z_m"])]
    expected_right_xyz = [ch_pos[0] + float(arms_cfg["base_x_m"]), ch_pos[1] - expected_spacing / 2.0, ch_pos[2] + float(arms_cfg["base_z_m"])]

    # Pre-Kit static file checks
    piper_path = (SCENES_DIR / arms_cfg["asset_rel_path"]).resolve()
    piper_sha = sha256_file(piper_path)
    sha_ok = piper_sha == arms_cfg["expected_asset_sha256"].lower()
    chassis_path = (SCENES_DIR / ch_cfg["asset_rel_path"]).resolve()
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

        # Verify standalone chassis USD has zero external asset dependencies
        ch_layer = Sdf.Layer.FindOrOpen(str(chassis_path))
        chassis_ext_refs = [r for r in (ch_layer.GetExternalReferences() if ch_layer else []) if r]
        chassis_self_contained = (ch_layer is not None) and (len(chassis_ext_refs) == 0)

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
        check1_pass = no_abs_ok and not abs_ref_paths and not unresolved_refs and not comp_errors and chassis_self_contained

        # ------------------------------------------------------------------
        # CHECK 2: Four arms ArticulationRoot, 8 drivable joints, exact official coords, camera mounts
        # ------------------------------------------------------------------
        arm_details: dict[str, dict] = {}
        xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
        for side, arm_path, exp_xyz in (
            ("left", "/World/LeftArm", expected_left_xyz),
            ("right", "/World/RightArm", expected_right_xyz),
            ("left_master", "/World/LeftMasterArm", np.array(ch_pos) + [-0.379, 0.3075, 0.901]),
            ("right_master", "/World/RightMasterArm", np.array(ch_pos) + [-0.379, -0.3075, 0.901]),
        ):
            arm_prim = stage.GetPrimAtPath(arm_path)
            if not arm_prim.IsValid():
                raise RuntimeError(f"Missing arm prim: {arm_path}")
            art_roots = []
            for p in Usd.PrimRange(arm_prim):
                if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                    art_roots.append(str(p.GetPath()))
            master = side.endswith("_master")
            joint_scope = "Physics" if master else "joints"
            drivable_joints = []
            for j in range(1, 9):
                jp = stage.GetPrimAtPath(f"{arm_path}/{joint_scope}/joint{j}")
                drive_type = "angular" if j <= 6 else "linear"
                if jp.IsValid() and jp.HasAPI(UsdPhysics.DriveAPI, drive_type):
                    drv = UsdPhysics.DriveAPI.Get(jp, drive_type)
                    stiff = drv.GetStiffnessAttr().Get() or 0.0
                    fmax = drv.GetMaxForceAttr().Get() or 0.0
                    if stiff > 0.0 and fmax > 0.0:
                        drivable_joints.append(f"joint{j}")
            base_prim = stage.GetPrimAtPath(arm_path + ("/Geometry" if master else "") + "/base_link")
            base_world = xcache.GetLocalToWorldTransform(base_prim).ExtractTranslation()
            actual_xyz = [round(float(base_world[k]), 6) for k in range(3)]
            coord_err_mm = float(np.linalg.norm(np.array(actual_xyz) - np.array(exp_xyz))) * 1000.0
            arm_details[side] = {
                "prim_path": arm_path,
                "articulation_roots": art_roots,
                "drivable_joint_count": len(drivable_joints),
                "drivable_joints": drivable_joints,
                "expected_base_world_m": [round(v, 6) for v in exp_xyz],
                "usd_base_world_m": actual_xyz,
                "coord_error_mm": round(coord_err_mm, 4),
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
            world_xyz = None
            if mprim.IsValid():
                wt = xcache.GetLocalToWorldTransform(mprim).ExtractTranslation()
                world_xyz = [round(float(wt[k]), 5) for k in range(3)]
            cam_mounts[cname] = {
                "prim_path": mpath,
                "valid": bool(mprim.IsValid()),
                "world_xyz_m": world_xyz,
                "calibrated": mprim.GetCustomDataByKey("calibrated") if mprim.IsValid() else None,
                "serial": mprim.GetCustomDataByKey("serial") if mprim.IsValid() else None,
            }

        check2_pass = (
            all(
                len(d["articulation_roots"]) >= 1
                and d["drivable_joint_count"] == 8
                and d["coord_error_mm"] < 1.0
                for d in arm_details.values()
            )
            and spacing_err_mm < 1.0
            and rep103_ok
            and all(m["valid"] and m["calibrated"] is False for m in cam_mounts.values())
        )

        # ------------------------------------------------------------------
        # CHECK 3: Colliders on Chassis, Camera Stand, Front WorkTable, Props + Zero Initial Penetration
        # ------------------------------------------------------------------
        ch_root = ch_cfg["prim_path"]
        required_colliders = [
            "/World/WorkstationRig/GroundPlane/CollisionPlane",
            # Tracer2 chassis, wheels & casters
            f"{ch_root}/Geometry/footprint/base_link/base_link",
            f"{ch_root}/Geometry/footprint/base_link/right_link/right_link_1",
            f"{ch_root}/Geometry/footprint/base_link/left_Link/left_Link_1",
            f"{ch_root}/Geometry/footprint/base_link/right_front_link/right_front_link_1",
            f"{ch_root}/Geometry/footprint/base_link/right_rear_link/right_rear_link_1",
            f"{ch_root}/Geometry/footprint/base_link/left_front_link/left_front_link_1",
            f"{ch_root}/Geometry/footprint/base_link/left_rear_link/left_rear_link_1",
            # Cobot Magic body_v2 7 exact box colliders
            f"{ch_root}/Geometry/footprint/body_Link/body_col_LowerHousing",
            f"{ch_root}/Geometry/footprint/body_Link/body_col_MidColumn",
            f"{ch_root}/Geometry/footprint/body_Link/body_col_SlaveArmShelf",
            f"{ch_root}/Geometry/footprint/body_Link/body_col_CenterConsoleTop",
            f"{ch_root}/Geometry/footprint/body_Link/body_col_RearMasterShelf",
            f"{ch_root}/Geometry/footprint/body_Link/body_col_CameraMast",
            f"{ch_root}/Geometry/footprint/body_Link/body_col_TopDisplayMount",
            # Front lift/tilt camera stand & mid_camera_link
            f"{ch_root}/Geometry/footprint/body_Link/camera_stand_1_Link/camera_stand_1_1",
            f"{ch_root}/Geometry/footprint/body_Link/camera_stand_1_Link/camera_stand_2_Link/camera_stand_2_1",
            f"{ch_root}/Geometry/footprint/body_Link/camera_stand_1_Link/camera_stand_2_Link/mid_camera_link/box",
            # Front WorkTable (Top + 4 Legs + 4 Beams)
            "/World/WorkstationRig/WorkTable/Top",
            "/World/WorkstationRig/WorkTable/Leg_FL",
            "/World/WorkstationRig/WorkTable/Leg_FR",
            "/World/WorkstationRig/WorkTable/Leg_RL",
            "/World/WorkstationRig/WorkTable/Leg_RR",
            "/World/WorkstationRig/WorkTable/Beam_Front",
            "/World/WorkstationRig/WorkTable/Beam_Rear",
            "/World/WorkstationRig/WorkTable/Beam_Left",
            "/World/WorkstationRig/WorkTable/Beam_Right",
            # Test props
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

        # Compute world AABBs to prove zero initial penetration between CobotMagicChassis and WorkTable
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        ch_rng = bbox_cache.ComputeWorldBound(stage.GetPrimAtPath(ch_root)).ComputeAlignedRange()
        tbl_rng = bbox_cache.ComputeWorldBound(stage.GetPrimAtPath("/World/WorkstationRig/WorkTable")).ComputeAlignedRange()
        ch_max_x = float(ch_rng.GetMax()[0])
        tbl_min_x = float(tbl_rng.GetMin()[0])
        chassis_table_clearance_m = tbl_min_x - ch_max_x
        no_chassis_table_overlap = chassis_table_clearance_m > 0.05

        check3_pass = (not missing_colliders) and no_chassis_table_overlap

        # ------------------------------------------------------------------
        # CHECK 4: 60 real PhysX steps (0.50 s at 120 Hz) stability verification
        # ------------------------------------------------------------------
        arms_view = Articulation(["/World/LeftArm", "/World/RightArm"])
        rear = [f"/World/{side}MasterArm/Geometry/base_link" for side in ("Left", "Right")]
        masters_view = Articulation(rear)
        base_links = RigidPrim(["/World/LeftArm/base_link", "/World/RightArm/base_link", *rear])
        chassis_tracked_paths = [
            f"{ch_root}/Geometry/footprint/base_link",
            f"{ch_root}/Geometry/footprint/body_Link",
            f"{ch_root}/Geometry/footprint/body_Link/camera_stand_1_Link/camera_stand_2_Link/mid_camera_link",
        ]
        chassis_view = RigidPrim(chassis_tracked_paths)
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

        # First physics initialization tick
        app.update()
        init_chassis_pos, _ = chassis_view.get_world_poses()
        init_chassis_pos = init_chassis_pos.numpy().copy()
        init_base_pos, _ = base_links.get_world_poses()
        init_base_pos = init_base_pos.numpy().copy()
        init_prop_pos, _ = props_view.get_world_poses()
        init_prop_pos = init_prop_pos.numpy().copy()
        init_dof_names = list(arms_view.dof_names)
        init_dof_pos = np.vstack([arms_view.get_dof_positions().numpy(), masters_view.get_dof_positions().numpy()])

        max_updates = 200
        updates = 0
        while step_count < args.steps and updates < max_updates:
            app.update()
            updates += 1

        final_chassis_pos, _ = chassis_view.get_world_poses()
        final_chassis_pos = final_chassis_pos.numpy().copy()
        ch_lin_vel, _ = chassis_view.get_velocities()
        ch_lin_vel = ch_lin_vel.numpy().copy()
        final_base_pos, _ = base_links.get_world_poses()
        final_base_pos = final_base_pos.numpy().copy()
        final_prop_pos, _ = props_view.get_world_poses()
        final_prop_pos = final_prop_pos.numpy().copy()
        prop_lin_vel, _ = props_view.get_velocities()
        prop_lin_vel = prop_lin_vel.numpy().copy()
        final_dof_pos = np.vstack([arms_view.get_dof_positions().numpy(), masters_view.get_dof_positions().numpy()])
        final_dof_vel = np.vstack([arms_view.get_dof_velocities().numpy(), masters_view.get_dof_velocities().numpy()])

        del sub  # Release the physics step subscription before stopping the timeline.
        timeline.stop()

        # Chassis & camera stand stability
        chassis_report = {}
        chassis_stable = True
        for idx, (label, max_drift_allow_mm) in enumerate((
            ("tracer2_base_link", 1.0),
            ("cobot_body_Link", 1.0),
            ("mid_camera_link", 3.0),
        )):
            drift_mm = float(np.linalg.norm(final_chassis_pos[idx] - init_chassis_pos[idx])) * 1000.0
            speed = float(np.linalg.norm(ch_lin_vel[idx]))
            ok = (drift_mm < max_drift_allow_mm) and (speed < 0.02)
            if not ok:
                chassis_stable = False
            chassis_report[label] = {
                "init_pos_m": [round(float(x), 5) for x in init_chassis_pos[idx]],
                "final_pos_m": [round(float(x), 5) for x in final_chassis_pos[idx]],
                "drift_mm": round(drift_mm, 4),
                "final_speed_m_s": round(speed, 5),
                "stable": ok,
            }

        phys_spacing = float(np.linalg.norm(final_base_pos[0] - final_base_pos[1]))
        phys_spacing_err_mm = abs(phys_spacing - expected_spacing) * 1000.0
        base_drift_mm = float(np.max(np.linalg.norm(final_base_pos - init_base_pos, axis=1))) * 1000.0
        max_joint_drift = float(np.max(np.abs(final_dof_pos - init_dof_pos)))
        max_joint_speed = float(np.max(np.abs(final_dof_vel)))

        prop_half_h = [
            float(cfg["props"]["red_cube"]["size_xyz_m"][2]) / 2.0,
            float(cfg["props"]["test_ball"]["radius_m"]),
            0.0,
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
        check4_pass = (step_count >= args.steps) and chassis_stable and arms_stable and props_stable
        overall = sha_ok and check1_pass and check2_pass and check3_pass and check4_pass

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
                "chassis_usd_self_contained": chassis_self_contained,
                "chassis_usd_external_refs": chassis_ext_refs,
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
            "check3_colliders_and_clearance": {
                "pass": check3_pass,
                "checked_count": len(required_colliders),
                "missing_or_disabled": missing_colliders,
                "chassis_world_x_bounds_m": [round(float(ch_rng.GetMin()[0]), 4), round(ch_max_x, 4)],
                "table_world_x_bounds_m": [round(tbl_min_x, 4), round(float(tbl_rng.GetMax()[0]), 4)],
                "chassis_to_table_x_clearance_m": round(chassis_table_clearance_m, 4),
                "no_chassis_table_overlap": no_chassis_table_overlap,
            },
            "check4_physics_60_steps": {
                "pass": check4_pass,
                "physics_steps_executed": step_count,
                "simulated_time_s": round(sim_time_s, 4),
                "chassis_stable": chassis_stable,
                "chassis": chassis_report,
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

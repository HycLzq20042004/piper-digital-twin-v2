"""Build modular layered USD stages for PiPER Digital Twin v2 (Cobot Magic Tracer2 mobile workstation).

Reads config/rig_config.yaml and generates 4 relative-reference-only USD layers under scenes/:
  1. scenes/workstation_rig.usda    - GroundPlane + parked Cobot Magic Tracer2 chassis (+ lift/tilt camera stand) + front WorkTable (all with CollisionAPI)
  2. scenes/dual_piper_rig.usda     - References workstation_rig.usda + mounts /World/LeftArm & /World/RightArm (full-physics piper.usdc) + two rear master arms + 3 camera mount Xforms
  3. scenes/environment_props.usda  - Soft uniform lab lighting + matte tabletop physics material + 3 test props (RedCube, TestBall, GreenBucket)
  4. scenes/main_digital_twin.usda  - Top-level stage assembling all layers via relative USD references only (zero drive-letter paths)

Run with Isaac Sim 6.2 Python:
    D:\\IsaacSim\\6.2.0\\python.bat scripts\\build_workstation_stage.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path


def _bootstrap_pxr() -> None:
    try:
        from pxr import PhysxSchema, Usd  # noqa: F401
        return
    except ImportError:
        pass
    isaac_root = Path(os.environ.get("ISAAC_SIM_ROOT", r"D:\IsaacSim\6.2.0"))
    extscache = isaac_root / "extscache"
    usd_libs = next((p for p in sorted(extscache.glob("omni.usd.libs-*")) if p.is_dir()), None)
    physx_ext = next((p for p in sorted(extscache.glob("omni.usd.schema.physx-*")) if p.is_dir()), None)
    if usd_libs is None:
        raise RuntimeError(
            f"Cannot locate pxr (omni.usd.libs-*) under {extscache}. "
            "Run with Isaac Sim python.bat or set ISAAC_SIM_ROOT."
        )
    for ext in (usd_libs, physx_ext):
        if ext is None:
            continue
        if str(ext) not in sys.path:
            sys.path.insert(0, str(ext))
        bin_dir = ext / "bin"
        if bin_dir.is_dir():
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(bin_dir))
    import pxr
    if physx_ext is not None:
        physx_pxr = str(physx_ext / "pxr")
        if physx_pxr not in pxr.__path__:
            pxr.__path__.append(physx_pxr)
        from pxr import Plug
        plugins_dir = physx_ext / "plugins"
        if plugins_dir.is_dir():
            for sub in plugins_dir.iterdir():
                res = sub / "resources"
                if res.is_dir():
                    Plug.Registry().RegisterPlugins([str(res)])


_bootstrap_pxr()

import yaml
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "rig_config.yaml"
SCENES_DIR = PROJECT_ROOT / "scenes"

# Official URDF nominal zero origins for the camera stand joints
CAMERA_STAND_1_BASE_XYZ = (0.18, 0.0, 0.87)
CAMERA_STAND_2_BASE_XYZ = (0.043, 0.0, -0.002)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def new_usda_stage(path: Path, default_prim: str, fps: float, custom_data: dict | None = None) -> Usd.Stage:
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(float(fps))
    stage.SetStartTimeCode(0.0)
    stage.SetEndTimeCode(3600.0)
    if custom_data:
        stage.GetRootLayer().customLayerData = custom_data
    root = UsdGeom.Xform.Define(stage, f"/{default_prim}")
    stage.SetDefaultPrim(root.GetPrim())
    return stage


def create_matte_physics_material(
    stage: Usd.Stage,
    prim_path: str,
    color_rgb: list[float],
    roughness: float = 0.80,
    metallic: float = 0.0,
    static_friction: float = 0.8,
    dynamic_friction: float = 0.7,
    restitution: float = 0.0,
) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, prim_path)
    shader = UsdShade.Shader.Define(stage, f"{prim_path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color_rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.05, 0.05, 0.05))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    phys_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys_mat.CreateStaticFrictionAttr(float(static_friction))
    phys_mat.CreateDynamicFrictionAttr(float(dynamic_friction))
    phys_mat.CreateRestitutionAttr(float(restitution))
    return mat


def apply_collision_and_material(
    prim: Usd.Prim,
    mat: UsdShade.Material | None,
    contact_offset: float,
    rest_offset: float,
    mesh_approx: str | None = None,
) -> None:
    col = UsdPhysics.CollisionAPI.Apply(prim)
    col.CreateCollisionEnabledAttr(True)
    pcol = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    pcol.CreateContactOffsetAttr(float(contact_offset))
    pcol.CreateRestOffsetAttr(float(rest_offset))
    if mesh_approx is not None:
        mcol = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mcol.CreateApproximationAttr(mesh_approx)
    if mat is not None:
        binding = UsdShade.MaterialBindingAPI.Apply(prim)
        binding.Bind(mat)
        binding.Bind(mat, materialPurpose="physics")


def add_box(
    stage: Usd.Stage,
    prim_path: str,
    size_xyz: tuple[float, float, float],
    pos_xyz: tuple[float, float, float],
    mat: UsdShade.Material | None,
    contact_offset: float,
    rest_offset: float,
    rot_z_deg: float | None = None,
) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, prim_path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*pos_xyz))
    if rot_z_deg is not None:
        cube.AddRotateZOp().Set(float(rot_z_deg))
    cube.AddScaleOp().Set(Gf.Vec3f(*size_xyz))
    apply_collision_and_material(cube.GetPrim(), mat, contact_offset, rest_offset)
    return cube


def define_convex_cube_mesh(
    stage: Usd.Stage,
    prim_path: str,
    size_xyz: tuple[float, float, float],
) -> UsdGeom.Mesh:
    """Create a closed 8-vertex cube mesh centered at local origin for explicit convexHull collision."""
    hx, hy, hz = size_xyz[0] / 2.0, size_xyz[1] / 2.0, size_xyz[2] / 2.0
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([
        Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, -hy, -hz), Gf.Vec3f(hx, hy, -hz), Gf.Vec3f(-hx, hy, -hz),
        Gf.Vec3f(-hx, -hy, hz),  Gf.Vec3f(hx, -hy, hz),  Gf.Vec3f(hx, hy, hz),  Gf.Vec3f(-hx, hy, hz),
    ])
    mesh.CreateFaceVertexCountsAttr([4, 4, 4, 4, 4, 4])
    mesh.CreateFaceVertexIndicesAttr([
        0, 3, 2, 1,  # -Z
        4, 5, 6, 7,  # +Z
        0, 1, 5, 4,  # -Y
        2, 3, 7, 6,  # +Y
        0, 4, 7, 3,  # -X
        1, 2, 6, 5,  # +X
    ])
    mesh.CreateExtentAttr([Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, hy, hz)])
    mesh.CreateSubdivisionSchemeAttr("none")
    return mesh


def build_workstation_rig(cfg: dict) -> Path:
    out = SCENES_DIR / "workstation_rig.usda"
    phys = cfg["physics"]
    ch = cfg["robot_chassis"]
    tbl = cfg["work_table"]
    co, ro = phys["contact_offset_m"], phys["rest_offset_m"]

    lift_m = float(ch["camera_lift_m"])
    lift_lo, lift_hi = [float(v) for v in ch["camera_lift_limits_m"]]
    if not (lift_lo - 1e-6 <= lift_m <= lift_hi + 1e-6):
        raise ValueError(f"camera_lift_m={lift_m} outside limits [{lift_lo}, {lift_hi}]")

    pitch_rad = float(ch["camera_pitch_rad"])
    pitch_lo, pitch_hi = [float(v) for v in ch["camera_pitch_limits_rad"]]
    if not (pitch_lo - 1e-6 <= pitch_rad <= pitch_hi + 1e-6):
        raise ValueError(f"camera_pitch_rad={pitch_rad} outside limits [{pitch_lo}, {pitch_hi}]")

    stage = new_usda_stage(
        out,
        "WorkstationRig",
        phys["time_codes_per_second"],
        custom_data={
            "schema": cfg["schema"],
            "coordinate_frame": cfg["coordinate_frame"],
            "fix_base": bool(ch["fix_base"]),
            "camera_lift_m": lift_m,
            "camera_pitch_rad": pitch_rad,
            "purpose": "REP-103 GroundPlane + parked official Cobot Magic Tracer2 chassis (stripped of 4 arms) + front WorkTable with full colliders.",
        },
    )

    # Materials
    UsdGeom.Scope.Define(stage, "/WorkstationRig/Materials")
    mat_floor = create_matte_physics_material(
        stage, "/WorkstationRig/Materials/GroundMaterial", [0.14, 0.15, 0.17], roughness=0.92, static_friction=0.8, dynamic_friction=0.7
    )
    mat_top = create_matte_physics_material(
        stage,
        "/WorkstationRig/Materials/TableTopMaterial",
        tbl["material"]["diffuse_color_rgb"],
        roughness=tbl["material"]["roughness"],
        metallic=tbl["material"]["metallic"],
        static_friction=tbl["material"]["static_friction"],
        dynamic_friction=tbl["material"]["dynamic_friction"],
        restitution=tbl["material"]["restitution"],
    )
    mat_frame = create_matte_physics_material(
        stage, "/WorkstationRig/Materials/TableFrameMaterial", tbl["frame_color_rgb"], roughness=0.55, metallic=0.45
    )

    # 1. GroundPlane at Z = 0
    UsdGeom.Xform.Define(stage, "/WorkstationRig/GroundPlane")
    gmesh = UsdGeom.Mesh.Define(stage, "/WorkstationRig/GroundPlane/VisualMesh")
    gmesh.CreatePointsAttr([Gf.Vec3f(-10, -10, 0), Gf.Vec3f(10, -10, 0), Gf.Vec3f(10, 10, 0), Gf.Vec3f(-10, 10, 0)])
    gmesh.CreateFaceVertexCountsAttr([4])
    gmesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    gmesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    gmesh.CreateExtentAttr([Gf.Vec3f(-10, -10, 0), Gf.Vec3f(10, 10, 0)])
    UsdShade.MaterialBindingAPI.Apply(gmesh.GetPrim()).Bind(mat_floor)

    gplane = UsdGeom.Plane.Define(stage, "/WorkstationRig/GroundPlane/CollisionPlane")
    gplane.CreateAxisAttr("Z")
    gplane.CreatePurposeAttr("guide")
    apply_collision_and_material(gplane.GetPrim(), mat_floor, co, ro)

    # 2. Official Cobot Magic Tracer2 Chassis (relative reference to self-contained binary USD)
    chassis_local = "/WorkstationRig/CobotMagicChassis"
    ch_xf = UsdGeom.Xform.Define(stage, chassis_local)
    ch_prim = ch_xf.GetPrim()
    ch_prim.GetReferences().AddReference(ch["asset_rel_path"])
    ch_xf.ClearXformOpOrder()
    ch_pos = [float(v) for v in ch["parked_pose_xyz_m"]]
    qw, qx, qy, qz = [float(v) for v in ch["parked_orientation_quat_wxyz"]]
    ch_xf.AddTranslateOp().Set(Gf.Vec3d(*ch_pos))
    ch_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
    ch_prim.SetCustomDataByKey("fix_base", bool(ch["fix_base"]))
    ch_prim.SetCustomDataByKey("camera_lift_m", lift_m)
    ch_prim.SetCustomDataByKey("camera_pitch_rad", pitch_rad)

    # Apply configured camera lift (camera_stand_1) & downward pitch (camera_stand_2)
    # Shifting both visual link rest pose and joint localPos0/localRot0 + limits keeps static USD and PhysX 100% identical with zero startup jump.
    cs1_z = CAMERA_STAND_1_BASE_XYZ[2] + lift_m
    cs1_link = stage.OverridePrim(f"{chassis_local}/Geometry/footprint/body_Link/camera_stand_1_Link")
    cs1_link.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(
        Gf.Vec3d(CAMERA_STAND_1_BASE_XYZ[0], CAMERA_STAND_1_BASE_XYZ[1], cs1_z)
    )

    cs1_joint = stage.OverridePrim(f"{chassis_local}/Physics/camera_stand_1_joint")
    cs1_joint.CreateAttribute("physics:localPos0", Sdf.ValueTypeNames.Point3f).Set(
        Gf.Vec3f(CAMERA_STAND_1_BASE_XYZ[0], CAMERA_STAND_1_BASE_XYZ[1], cs1_z)
    )
    cs1_joint.CreateAttribute("physics:lowerLimit", Sdf.ValueTypeNames.Float).Set(float(lift_lo - lift_m))
    cs1_joint.CreateAttribute("physics:upperLimit", Sdf.ValueTypeNames.Float).Set(float(lift_hi - lift_m))
    cs1_joint.CreateAttribute("drive:linear:physics:targetPosition", Sdf.ValueTypeNames.Float).Set(0.0)
    cs1_joint.CreateAttribute("drive:linear:physics:stiffness", Sdf.ValueTypeNames.Float).Set(5000.0)
    cs1_joint.CreateAttribute("drive:linear:physics:damping", Sdf.ValueTypeNames.Float).Set(200.0)
    cs1_joint.CreateAttribute("drive:linear:physics:maxForce", Sdf.ValueTypeNames.Float).Set(200.0)

    pitch_qf = Gf.Quatf(float(math.cos(pitch_rad / 2.0)), Gf.Vec3f(0.0, float(math.sin(pitch_rad / 2.0)), 0.0))
    cs2_link = stage.OverridePrim(
        f"{chassis_local}/Geometry/footprint/body_Link/camera_stand_1_Link/camera_stand_2_Link"
    )
    cs2_link.CreateAttribute("xformOp:orient", Sdf.ValueTypeNames.Quatf).Set(pitch_qf)

    cs2_joint = stage.OverridePrim(f"{chassis_local}/Physics/camera_stand_2_joint")
    cs2_joint.CreateAttribute("physics:localRot0", Sdf.ValueTypeNames.Quatf).Set(pitch_qf)
    cs2_joint.CreateAttribute("physics:lowerLimit", Sdf.ValueTypeNames.Float).Set(float(math.degrees(pitch_lo - pitch_rad)))
    cs2_joint.CreateAttribute("physics:upperLimit", Sdf.ValueTypeNames.Float).Set(float(math.degrees(pitch_hi - pitch_rad)))
    cs2_joint.CreateAttribute("drive:angular:physics:targetPosition", Sdf.ValueTypeNames.Float).Set(0.0)
    cs2_joint.CreateAttribute("drive:angular:physics:stiffness", Sdf.ValueTypeNames.Float).Set(float(500.0 * math.pi / 180.0))
    cs2_joint.CreateAttribute("drive:angular:physics:damping", Sdf.ValueTypeNames.Float).Set(float(30.0 * math.pi / 180.0))
    cs2_joint.CreateAttribute("drive:angular:physics:maxForce", Sdf.ValueTypeNames.Float).Set(50.0)

    # 3. Front WorkTable in +X (Top + 4 Legs + 4 Under-table Beams, ALL with CollisionAPI)
    UsdGeom.Xform.Define(stage, "/WorkstationRig/WorkTable")
    sx, sy, st = [float(v) for v in tbl["size_xyz_m"]]
    near_x = float(tbl["near_edge_x_m"])
    cx = near_x + sx / 2.0
    cy = float(tbl["center_y_m"])
    top_z = float(tbl["top_z_m"])
    leg_sx, leg_sy = [float(v) for v in tbl["leg_size_xy_m"]]
    ins_x, ins_y = [float(v) for v in tbl["leg_inset_xy_m"]]
    bw, bh = [float(v) for v in tbl["beam_cross_section_m"]]

    # Verify clearance from parked Tracer2 front bumper
    bumper_x = ch_pos[0] + float(ch["nominal_bounds_local"]["chassis_front_bumper_x_m"])
    clearance_x = near_x - bumper_x
    if clearance_x <= 0.02:
        raise ValueError(
            f"Front WorkTable near_edge_x_m={near_x:.3f} interferes with Tracer2 front bumper X={bumper_x:.3f} "
            f"(clearance={clearance_x:.3f} m)"
        )

    table_prim = stage.GetPrimAtPath("/WorkstationRig/WorkTable")
    table_prim.SetCustomDataByKey("near_edge_x_m", near_x)
    table_prim.SetCustomDataByKey("far_edge_x_m", round(near_x + sx, 5))
    table_prim.SetCustomDataByKey("top_z_m", top_z)
    table_prim.SetCustomDataByKey("clearance_from_chassis_front_m", round(clearance_x, 5))

    leg_h = top_z - st
    leg_x = sx / 2.0 - ins_x
    leg_y = sy / 2.0 - ins_y

    add_box(stage, "/WorkstationRig/WorkTable/Top", (sx, sy, st), (cx, cy, top_z - st / 2.0), mat_top, co, ro)

    for name, lx, ly in [
        ("Leg_FL", cx + leg_x, cy + leg_y),
        ("Leg_FR", cx + leg_x, cy - leg_y),
        ("Leg_RL", cx - leg_x, cy + leg_y),
        ("Leg_RR", cx - leg_x, cy - leg_y),
    ]:
        add_box(stage, f"/WorkstationRig/WorkTable/{name}", (leg_sx, leg_sy, leg_h), (lx, ly, leg_h / 2.0), mat_frame, co, ro)

    beam_z = top_z - st - bh / 2.0
    span_x = 2.0 * leg_x - leg_sx
    span_y = 2.0 * leg_y - leg_sy
    add_box(stage, "/WorkstationRig/WorkTable/Beam_Front", (bw, span_y, bh), (cx + leg_x, cy, beam_z), mat_frame, co, ro)
    add_box(stage, "/WorkstationRig/WorkTable/Beam_Rear", (bw, span_y, bh), (cx - leg_x, cy, beam_z), mat_frame, co, ro)
    add_box(stage, "/WorkstationRig/WorkTable/Beam_Left", (span_x, bw, bh), (cx, cy + leg_y, beam_z), mat_frame, co, ro)
    add_box(stage, "/WorkstationRig/WorkTable/Beam_Right", (span_x, bw, bh), (cx, cy - leg_y, beam_z), mat_frame, co, ro)

    stage.GetRootLayer().Save()
    return out


def _author_camera_mount(stage: Usd.Stage, mount_path: str, cam_name: str, cam_cfg: dict) -> None:
    xf = UsdGeom.Xform.Define(stage, mount_path)
    ext = cam_cfg["extrinsics"]
    pos = ext["position_xyz_m"]
    qw, qx, qy, qz = [float(v) for v in ext["orientation_quat_wxyz"]]
    xf.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
    prim = xf.GetPrim()
    prim.SetCustomDataByKey("camera_name", cam_name)
    prim.SetCustomDataByKey("calibrated", bool(cam_cfg["calibrated"]))
    prim.SetCustomDataByKey("hardware_model", str(cam_cfg["hardware_model"]))
    prim.SetCustomDataByKey("serial", str(cam_cfg["serial"]))
    prim.SetCustomDataByKey("role", str(cam_cfg["role"]))
    prim.SetCustomDataByKey("intrinsics_json", json.dumps(cam_cfg["intrinsics"], ensure_ascii=True))


def build_dual_piper_rig(cfg: dict) -> Path:
    out = SCENES_DIR / "dual_piper_rig.usda"
    phys = cfg["physics"]
    ch = cfg["robot_chassis"]
    arms = cfg["arms"]
    cams = cfg["cameras"]

    stage = new_usda_stage(
        out,
        "World",
        phys["time_codes_per_second"],
        custom_data={
            "schema": cfg["schema"],
            "coordinate_frame": cfg["coordinate_frame"],
            "arm_spacing_m": float(arms["spacing_m"]),
            "piper_asset_sha256": str(arms["expected_asset_sha256"]),
            "purpose": "Cobot Magic Tracer2 chassis + front WorkTable + two front PiPER followers + two rear teaching arms + 3 camera mount Xforms.",
        },
    )

    # 1. Reference workstation_rig.usda (relative path)
    ws_prim = UsdGeom.Xform.Define(stage, "/World/WorkstationRig").GetPrim()
    ws_prim.GetReferences().AddReference("./workstation_rig.usda")

    # 2. Mount both full-physics PiPER arms at 1:1 official Cobot Magic coordinates relative to chassis parked pose
    ch_pos = [float(v) for v in ch["parked_pose_xyz_m"]]
    base_x = ch_pos[0] + float(arms["base_x_m"])
    base_z = ch_pos[2] + float(arms["base_z_m"])
    half_spacing = float(arms["spacing_m"]) / 2.0
    tcp_off = [float(v) for v in arms["tcp_offset_local_m"]]
    q_init = [float(v) for v in arms["initial_joints_rad_or_m"]]
    kp_si = [float(v) for v in arms["drives_si"]["stiffness"]]
    kd_si = [float(v) for v in arms["drives_si"]["damping"]]
    fmax = [float(v) for v in arms["drives_si"]["max_force"]]
    rad_to_deg_gain = math.pi / 180.0

    for side_key in ("left", "right"):
        scfg = arms[side_key]
        arm_path = scfg["prim_path"]
        arm_y = ch_pos[1] + float(scfg["side_sign_y"]) * half_spacing
        qw, qx, qy, qz = [float(v) for v in scfg["orientation_quat_wxyz"]]

        arm_xf = UsdGeom.Xform.Define(stage, arm_path)
        arm_xf.GetPrim().GetReferences().AddReference(arms["asset_rel_path"])
        arm_xf.ClearXformOpOrder()
        arm_xf.AddTranslateOp().Set(Gf.Vec3d(base_x, arm_y, base_z))
        arm_xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))

        # Author baseline PD drive gains in USD units (per-deg for revolute, per-m for prismatic)
        for j in range(1, 9):
            jprim = stage.OverridePrim(f"{arm_path}/joints/joint{j}")
            if j <= 6:
                drive = UsdPhysics.DriveAPI.Apply(jprim, "angular")
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(float(kp_si[j - 1] * rad_to_deg_gain))
                drive.CreateDampingAttr(float(kd_si[j - 1] * rad_to_deg_gain))
                drive.CreateMaxForceAttr(float(fmax[j - 1]))
                drive.CreateTargetPositionAttr(float(math.degrees(q_init[j - 1])))
                drive.CreateTargetVelocityAttr(0.0)
            else:
                drive = UsdPhysics.DriveAPI.Apply(jprim, "linear")
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(float(kp_si[j - 1]))
                drive.CreateDampingAttr(float(kd_si[j - 1]))
                drive.CreateMaxForceAttr(float(fmax[j - 1]))
                drive.CreateTargetPositionAttr(float(q_init[j - 1]))
                drive.CreateTargetVelocityAttr(0.0)

        # TCP frame + wrist camera mount under gripper_base
        stage.OverridePrim(f"{arm_path}/gripper_base")
        tcp = UsdGeom.Xform.Define(stage, f"{arm_path}/gripper_base/TCP")
        tcp.AddTranslateOp().Set(Gf.Vec3d(*tcp_off))

        cam_key = f"{side_key}_wrist_camera"
        cam_cfg = cams[cam_key]
        mount_path = f"{cam_cfg['parent_prim_path']}/{cam_cfg['mount_prim_name']}"
        _author_camera_mount(stage, mount_path, cam_key, cam_cfg)

    # Both teaching arms have identical URDF chains, including the master handles.
    masters = cfg["master_arms"]
    if not (SCENES_DIR / masters["asset_rel_path"]).is_file():
        raise FileNotFoundError("Run convert_master_arm.py before assembling the rig")
    for side in ("left", "right"):
        mount = masters[side]
        xf = UsdGeom.Xform.Define(stage, mount["prim_path"])
        xf.GetPrim().GetReferences().AddReference(masters["asset_rel_path"])
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*ch_pos) + Gf.Vec3d(*mount["xyz_m"]))

    # 3. Head camera mount directly under official mid_camera_link on CobotMagicChassis
    head_cfg = cams["head_camera"]
    stage.OverridePrim(head_cfg["parent_prim_path"])
    head_mount_path = f"{head_cfg['parent_prim_path']}/{head_cfg['mount_prim_name']}"
    _author_camera_mount(stage, head_mount_path, "head_camera", head_cfg)

    stage.GetRootLayer().Save()
    return out


def build_environment_props(cfg: dict) -> Path:
    out = SCENES_DIR / "environment_props.usda"
    phys = cfg["physics"]
    tbl = cfg["work_table"]
    top_z = float(tbl["top_z_m"])
    co, ro = phys["contact_offset_m"], phys["rest_offset_m"]
    lt = cfg["lighting"]
    props = cfg["props"]

    stage = new_usda_stage(
        out,
        "EnvironmentProps",
        phys["time_codes_per_second"],
        custom_data={
            "schema": cfg["schema"],
            "coordinate_frame": cfg["coordinate_frame"],
            "purpose": "Uniform soft lab lighting, matte tabletop material, and physics test props on the front work table.",
        },
    )

    # 1. Uniform soft laboratory lighting (avoid harsh tabletop glare)
    UsdGeom.Xform.Define(stage, "/EnvironmentProps/Lighting")
    dome = UsdLux.DomeLight.Define(stage, "/EnvironmentProps/Lighting/DomeLight")
    dome.CreateIntensityAttr(float(lt["dome_intensity"]))
    dome.CreateColorAttr(Gf.Vec3f(*lt["dome_color_rgb"]))

    rect_cfg = lt["overhead_soft_rect"]
    rect = UsdLux.RectLight.Define(stage, "/EnvironmentProps/Lighting/OverheadSoftLight")
    rect.CreateIntensityAttr(float(rect_cfg["intensity"]))
    rect.CreateWidthAttr(float(rect_cfg["width_m"]))
    rect.CreateHeightAttr(float(rect_cfg["height_m"]))
    rect.CreateColorAttr(Gf.Vec3f(*rect_cfg["color_rgb"]))
    rect.AddTranslateOp().Set(Gf.Vec3d(*rect_cfg["position_xyz_m"]))

    # 2. Matte tabletop & prop materials
    UsdGeom.Scope.Define(stage, "/EnvironmentProps/Materials")
    create_matte_physics_material(
        stage,
        "/EnvironmentProps/Materials/TableMatteMaterial",
        tbl["material"]["diffuse_color_rgb"],
        roughness=tbl["material"]["roughness"],
        metallic=tbl["material"]["metallic"],
        static_friction=tbl["material"]["static_friction"],
        dynamic_friction=tbl["material"]["dynamic_friction"],
        restitution=tbl["material"]["restitution"],
    )
    mat_cube = create_matte_physics_material(
        stage,
        "/EnvironmentProps/Materials/RedCubeMaterial",
        props["red_cube"]["color_rgb"],
        roughness=props["red_cube"]["roughness"],
        static_friction=props["red_cube"]["static_friction"],
        dynamic_friction=props["red_cube"]["dynamic_friction"],
        restitution=props["red_cube"]["restitution"],
    )
    mat_ball = create_matte_physics_material(
        stage,
        "/EnvironmentProps/Materials/TestBallMaterial",
        props["test_ball"]["color_rgb"],
        roughness=props["test_ball"]["roughness"],
        static_friction=props["test_ball"]["static_friction"],
        dynamic_friction=props["test_ball"]["dynamic_friction"],
        restitution=props["test_ball"]["restitution"],
    )
    mat_bucket = create_matte_physics_material(
        stage,
        "/EnvironmentProps/Materials/GreenBucketMaterial",
        props["green_bucket"]["color_rgb"],
        roughness=props["green_bucket"]["roughness"],
        static_friction=props["green_bucket"]["static_friction"],
        dynamic_friction=props["green_bucket"]["dynamic_friction"],
        restitution=props["green_bucket"]["restitution"],
    )

    # 3. Physics test props (all resting flush on front WorkTable top + 0.5 mm clearance)
    UsdGeom.Xform.Define(stage, "/EnvironmentProps/Props")
    eps_z = 0.0005

    # 3a. RedCube (Mesh + explicit convexHull collision + RigidBody + Mass)
    rc = props["red_cube"]
    rc_sz = tuple(float(v) for v in rc["size_xyz_m"])
    rc_mesh = define_convex_cube_mesh(stage, f"/EnvironmentProps/Props/{rc['prim_name']}", rc_sz)
    rc_mesh.AddTranslateOp().Set(Gf.Vec3d(float(rc["xy_m"][0]), float(rc["xy_m"][1]), top_z + rc_sz[2] / 2.0 + eps_z))
    apply_collision_and_material(rc_mesh.GetPrim(), mat_cube, co, ro, mesh_approx="convexHull")
    UsdPhysics.RigidBodyAPI.Apply(rc_mesh.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(rc_mesh.GetPrim()).CreateMassAttr(float(rc["mass_kg"]))

    # 3b. TestBall (Sphere + Collision + RigidBody + Mass + angularDamping)
    tb = props["test_ball"]
    r_ball = float(tb["radius_m"])
    ball = UsdGeom.Sphere.Define(stage, f"/EnvironmentProps/Props/{tb['prim_name']}")
    ball.CreateRadiusAttr(r_ball)
    ball.AddTranslateOp().Set(Gf.Vec3d(float(tb["xy_m"][0]), float(tb["xy_m"][1]), top_z + r_ball + eps_z))
    apply_collision_and_material(ball.GetPrim(), mat_ball, co, ro)
    UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(ball.GetPrim()).CreateMassAttr(float(tb["mass_kg"]))
    prb = PhysxSchema.PhysxRigidBodyAPI.Apply(ball.GetPrim())
    prb.CreateAngularDampingAttr(float(tb.get("angular_damping", 2.0)))

    # 3c. GreenBucket (RigidBody Xform with compound convex box walls + cylinder bottom for true open cavity)
    gb = props["green_bucket"]
    b_path = f"/EnvironmentProps/Props/{gb['prim_name']}"
    b_xf = UsdGeom.Xform.Define(stage, b_path)
    b_xf.AddTranslateOp().Set(Gf.Vec3d(float(gb["xy_m"][0]), float(gb["xy_m"][1]), top_z + eps_z))
    UsdPhysics.RigidBodyAPI.Apply(b_xf.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(b_xf.GetPrim()).CreateMassAttr(float(gb["mass_kg"]))

    r_out = float(gb["outer_radius_m"])
    h_bkt = float(gb["height_m"])
    w_bkt = float(gb["wall_thickness_m"])
    segs = int(gb["wall_segments"])
    r_mid = r_out - w_bkt / 2.0

    bottom = UsdGeom.Cylinder.Define(stage, f"{b_path}/Bottom")
    bottom.CreateRadiusAttr(r_out)
    bottom.CreateHeightAttr(w_bkt)
    bottom.CreateAxisAttr("Z")
    bottom.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, w_bkt / 2.0))
    apply_collision_and_material(bottom.GetPrim(), mat_bucket, co, ro)

    seg_width = 2.0 * r_out * math.tan(math.pi / segs)
    wall_h = h_bkt - w_bkt
    for i in range(segs):
        ang = 2.0 * math.pi * i / segs
        wx = r_mid * math.cos(ang)
        wy = r_mid * math.sin(ang)
        add_box(
            stage,
            f"{b_path}/Wall_{i:02d}",
            (w_bkt, seg_width, wall_h),
            (wx, wy, w_bkt + wall_h / 2.0),
            mat_bucket,
            co,
            ro,
            rot_z_deg=math.degrees(ang),
        )

    stage.GetRootLayer().Save()
    return out


def build_main_stage(cfg: dict) -> Path:
    out = SCENES_DIR / "main_digital_twin.usda"
    phys = cfg["physics"]
    stage = new_usda_stage(
        out,
        "World",
        phys["time_codes_per_second"],
        custom_data={
            "schema": cfg["schema"],
            "coordinate_frame": cfg["coordinate_frame"],
            "arm_spacing_m": float(cfg["arms"]["spacing_m"]),
            "purpose": "Top-level PiPER Digital Twin v2 (Cobot Magic Tracer2) stage assembling modular layers via relative USD references only.",
        },
    )

    world_prim = stage.GetPrimAtPath("/World")
    world_prim.GetReferences().AddReference("./dual_piper_rig.usda")

    # PhysicsScene
    ps = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    ps.CreateGravityDirectionAttr(Gf.Vec3f(*phys["gravity_direction"]))
    ps.CreateGravityMagnitudeAttr(float(phys["gravity_magnitude"]))
    pxs = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
    pxs.CreateTimeStepsPerSecondAttr(int(phys["time_steps_per_second"]))
    pxs.CreateSolverTypeAttr(str(phys["solver_type"]))
    pxs.CreateEnableCCDAttr(bool(phys["enable_ccd"]))
    pxs.CreateEnableStabilizationAttr(bool(phys["enable_stabilization"]))
    pxs.CreateEnableGPUDynamicsAttr(bool(phys["enable_gpu_dynamics"]))

    # Environment & Props via relative reference
    env_prim = UsdGeom.Xform.Define(stage, "/World/Environment").GetPrim()
    env_prim.GetReferences().AddReference("./environment_props.usda")

    # Bind environment matte material to front WorkTable/Top
    top_over = stage.OverridePrim("/World/WorkstationRig/WorkTable/Top")
    binding = UsdShade.MaterialBindingAPI.Apply(top_over)
    matte_ref = UsdShade.Material(stage.OverridePrim("/World/Environment/Materials/TableMatteMaterial"))
    binding.Bind(matte_ref)
    binding.Bind(matte_ref, materialPurpose="physics")

    # Observation viewport camera framing both Cobot Magic Tracer2 and front work table
    view_cam = UsdGeom.Camera.Define(stage, "/World/OverviewCamera")
    eye = Gf.Vec3d(-0.85, -1.35, 1.75)
    target = Gf.Vec3d(0.45, 0.0, 0.78)
    up = Gf.Vec3d(0.0, 0.0, 1.0)
    mat = Gf.Matrix4d().SetLookAt(eye, target, up).GetInverse()
    view_cam.AddTransformOp().Set(mat)
    view_cam.CreateFocalLengthAttr(24.0)
    view_cam.CreateHorizontalApertureAttr(36.0)
    view_cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))

    stage.GetRootLayer().Save()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    SCENES_DIR.mkdir(parents=True, exist_ok=True)

    # Verify piper.usdc SHA256 and chassis USD presence before generating scenes
    piper_path = (SCENES_DIR / cfg["arms"]["asset_rel_path"]).resolve()
    if not piper_path.is_file():
        raise FileNotFoundError(f"Missing PiPER asset: {piper_path}")
    actual_sha = sha256_file(piper_path)
    expected_sha = cfg["arms"]["expected_asset_sha256"].lower()
    if actual_sha != expected_sha:
        raise ValueError(f"piper.usdc SHA256 mismatch: expected {expected_sha}, got {actual_sha}")

    chassis_path = (SCENES_DIR / cfg["robot_chassis"]["asset_rel_path"]).resolve()
    if not chassis_path.is_file():
        raise FileNotFoundError(
            f"Missing converted chassis USD: {chassis_path}. Run scripts/convert_official_chassis.py first."
        )

    built = [
        build_workstation_rig(cfg),
        build_dual_piper_rig(cfg),
        build_environment_props(cfg),
        build_main_stage(cfg),
    ]
    print(f"[build_workstation_stage] piper.usdc SHA256 OK: {actual_sha}")
    print(f"[build_workstation_stage] chassis = {chassis_path.name} (fix_base={cfg['robot_chassis']['fix_base']}, "
          f"lift={cfg['robot_chassis']['camera_lift_m']:.2f} m, pitch={cfg['robot_chassis']['camera_pitch_rad']:.2f} rad)")
    print(f"[build_workstation_stage] arms: base_x={cfg['arms']['base_x_m']:.5f} m, spacing={cfg['arms']['spacing_m']:.4f} m, "
          f"base_z={cfg['arms']['base_z_m']:.4f} m | work_table: near_x={cfg['work_table']['near_edge_x_m']:.3f} m, "
          f"top_z={cfg['work_table']['top_z_m']:.3f} m")
    for p in built:
        print(f"  wrote: {p.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Convert AgileX official Cobot Magic Tracer2 chassis (stripped of all 4 arms) into a self-contained USD.

Source URDF (read-only upstream):
    assets/upstream_official/mobile_aloha_sim/aloha_new_description/urdf/aloha_tracer2_dabai_dark.urdf

Output (self-contained binary USD inside assets/workstation/, zero dependency on upstream_official):
    assets/workstation/cobot_magic_tracer2_body.usd

Run with Isaac Sim 6.2 Python:
    D:\\IsaacSim\\6.2.0\\python.bat scripts\\convert_official_chassis.py
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_MOBILE_ALOHA = PROJECT_ROOT / "assets" / "upstream_official" / "mobile_aloha_sim"
SOURCE_URDF = UPSTREAM_MOBILE_ALOHA / "aloha_new_description" / "urdf" / "aloha_tracer2_dabai_dark.urdf"
OUTPUT_USD = PROJECT_ROOT / "assets" / "workstation" / "cobot_magic_tracer2_body.usd"

ARM_PREFIXES = ("fl_", "fr_", "bl_", "br_")

PKG_ROOTS = {
    "aloha_new_description": UPSTREAM_MOBILE_ALOHA / "aloha_new_description",
    "tracer2_description": UPSTREAM_MOBILE_ALOHA / "tracer2_description",
    "realsense2_description": UPSTREAM_MOBILE_ALOHA / "realsense2_description",
}

# Exact non-overlapping box colliders measured from body_v2.dae in footprint frame (Z=0 ground),
# preserving full open clearance for front slave arms (+0.23875, +-0.300, 0.775) & rear link2 sweep.
BODY_V2_COLLISION_BOXES = [
    # (name_comment, center_xyz, size_xyz)
    ("LowerHousing",     (0.0135, 0.0, 0.3090), (0.583, 0.578, 0.282)),
    ("MidColumn",        (-0.0250, 0.0, 0.5650), (0.472, 0.492, 0.230)),
    ("SlaveArmShelf",    (0.0025, 0.0, 0.7275), (0.561, 0.694, 0.095)),
    ("CenterConsoleTop", (-0.0405, 0.0, 0.8145), (0.441, 0.440, 0.079)),
    ("RearMasterShelf",  (-0.2990, 0.0, 0.8375), (0.274, 0.714, 0.125)),
    ("CameraMast",       (0.1775, 0.0, 1.1815), (0.017, 0.040, 0.655)),
    ("TopDisplayMount",  (0.1230, 0.0, 1.3795), (0.092, 0.274, 0.259)),
]


def resolve_package_uri(uri: str) -> Path:
    if not uri.startswith("package://"):
        return Path(uri)
    rest = uri[len("package://") :]
    pkg, _, rel = rest.partition("/")
    if pkg not in PKG_ROOTS:
        raise FileNotFoundError(f"Unknown ROS package in URI: {uri}")
    resolved = (PKG_ROOTS[pkg] / rel).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing mesh referenced by URDF: {uri} -> {resolved}")
    return resolved


def bake_collada_transforms(src_dae: Path, dst_dae: Path) -> dict:
    """Bake nested COLLADA <node> transforms (e.g. SolidWorks/Blender 0.001 mm-to-m parent scale) directly into mesh vertices.

    Workaround for urdf_usd_converter mis-applying parent scale matrices to child mm translations in tracer2.dae.
    Preserves all geometries, UVs, normals, and material bindings while flattening every node matrix to identity.
    """
    ns_uri = "http://www.collada.org/2005/11/COLLADASchema"
    ns = {"c": ns_uri}
    ET.register_namespace("", ns_uri)

    tree = ET.parse(str(src_dae))
    root = tree.getroot()
    lib_geom = root.find("c:library_geometries", ns)
    if lib_geom is None:
        shutil.copy2(src_dae, dst_dae)
        return {"baked_instances": 0}

    geom_by_id = {g.attrib.get("id", ""): g for g in lib_geom.findall("c:geometry", ns)}
    new_geoms: list[ET.Element] = []
    baked_instances: list[ET.Element] = []
    min_pt = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    max_pt = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
    counter = 0

    def node_local_matrix(node: ET.Element) -> np.ndarray:
        M = np.eye(4, dtype=np.float64)
        for ch in node:
            tag = ch.tag.split("}")[-1]
            if tag == "matrix" and ch.text:
                M = M @ np.fromstring(ch.text, sep=" ", dtype=np.float64).reshape(4, 4)
            elif tag == "translate" and ch.text:
                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = np.fromstring(ch.text, sep=" ", dtype=np.float64)
                M = M @ T
            elif tag == "scale" and ch.text:
                s = np.fromstring(ch.text, sep=" ", dtype=np.float64)
                M = M @ np.diag([s[0], s[1], s[2], 1.0])
            elif tag == "rotate" and ch.text:
                ax = np.fromstring(ch.text, sep=" ", dtype=np.float64)
                ang = math.radians(ax[3])
                u = ax[:3] / (np.linalg.norm(ax[:3]) + 1e-12)
                c, s = math.cos(ang), math.sin(ang)
                ux, uy, uz = u
                R = np.array([
                    [c + ux * ux * (1 - c), ux * uy * (1 - c) - uz * s, ux * uz * (1 - c) + uy * s, 0.0],
                    [uy * ux * (1 - c) + uz * s, c + uy * uy * (1 - c), uy * uz * (1 - c) - ux * s, 0.0],
                    [uz * ux * (1 - c) - uy * s, uz * uy * (1 - c) + ux * s, c + uz * uz * (1 - c), 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ], dtype=np.float64)
                M = M @ R
        return M

    def bake_geometry(orig_geom: ET.Element, M: np.ndarray, new_id: str) -> ET.Element:
        nonlocal min_pt, max_pt
        g = copy.deepcopy(orig_geom)
        g.attrib["id"] = new_id
        mesh = g.find("c:mesh", ns)
        if mesh is None:
            return g

        # Find POSITION and NORMAL source ids
        pos_ids: set[str] = set()
        norm_ids: set[str] = set()
        verts = mesh.find("c:vertices", ns)
        if verts is not None:
            for inp in verts.findall("c:input", ns):
                sem = inp.attrib.get("semantic", "")
                sid = inp.attrib.get("source", "").lstrip("#")
                if sem == "POSITION":
                    pos_ids.add(sid)
                elif sem == "NORMAL":
                    norm_ids.add(sid)
        for prim_tag in ("c:triangles", "c:polylist", "c:polygons"):
            for prim_el in mesh.findall(prim_tag, ns):
                for inp in prim_el.findall("c:input", ns):
                    if inp.attrib.get("semantic") == "NORMAL":
                        norm_ids.add(inp.attrib.get("source", "").lstrip("#"))

        # Rename internal IDs inside the cloned geometry to keep all IDs globally unique
        id_remap: dict[str, str] = {}
        for el in g.iter():
            old_id = el.attrib.get("id")
            if old_id and el is not g:
                uid = f"{new_id}__{old_id}"
                id_remap[old_id] = uid
                el.attrib["id"] = uid
        for el in g.iter():
            src_ref = el.attrib.get("source")
            if src_ref and src_ref.startswith("#") and src_ref[1:] in id_remap:
                el.attrib["source"] = "#" + id_remap[src_ref[1:]]

        pos_ids_new = {id_remap.get(x, x) for x in pos_ids}
        norm_ids_new = {id_remap.get(x, x) for x in norm_ids}

        R = M[:3, :3]
        t = M[:3, 3]
        N_mat = np.linalg.inv(R).T

        for src in mesh.findall("c:source", ns):
            sid = src.attrib.get("id", "")
            fa = src.find("c:float_array", ns)
            if fa is None or not fa.text:
                continue
            if sid in pos_ids_new:
                arr = np.fromstring(fa.text, sep=" ", dtype=np.float64).reshape(-1, 3)
                pts = arr @ R.T + t
                min_pt = np.minimum(min_pt, pts.min(axis=0))
                max_pt = np.maximum(max_pt, pts.max(axis=0))
                fa.text = " ".join(f"{v:.7g}" for v in pts.ravel())
            elif sid in norm_ids_new:
                arr = np.fromstring(fa.text, sep=" ", dtype=np.float64).reshape(-1, 3)
                nrm = arr @ N_mat.T
                lens = np.linalg.norm(nrm, axis=1, keepdims=True)
                nrm = np.divide(nrm, np.where(lens > 1e-12, lens, 1.0))
                fa.text = " ".join(f"{v:.6g}" for v in nrm.ravel())
        return g

    def walk(node: ET.Element, parent_M: np.ndarray) -> None:
        nonlocal counter
        M = parent_M @ node_local_matrix(node)
        for inst in node.findall("c:instance_geometry", ns):
            gid = inst.attrib.get("url", "").lstrip("#")
            if gid not in geom_by_id:
                continue
            counter += 1
            new_gid = f"{gid}__b{counter}"
            new_geoms.append(bake_geometry(geom_by_id[gid], M, new_gid))
            inst_copy = copy.deepcopy(inst)
            inst_copy.attrib["url"] = f"#{new_gid}"
            baked_instances.append(inst_copy)
        for sub in node.findall("c:node", ns):
            walk(sub, M)

    vscenes = root.findall(".//c:library_visual_scenes/c:visual_scene", ns)
    for vs in vscenes:
        for node in list(vs.findall("c:node", ns)):
            walk(node, np.eye(4, dtype=np.float64))
            vs.remove(node)
        flat_node = ET.SubElement(vs, f"{{{ns_uri}}}node", {"id": "BakedTracer2", "name": "BakedTracer2", "type": "NODE"})
        for inst in baked_instances:
            flat_node.append(inst)

    # Replace library_geometries with baked geometries
    for old_g in list(lib_geom):
        lib_geom.remove(old_g)
    for ng in new_geoms:
        lib_geom.append(ng)

    dst_dae.parent.mkdir(parents=True, exist_ok=True)
    tree.write(str(dst_dae), encoding="utf-8", xml_declaration=True)
    return {
        "baked_instances": counter,
        "baked_min_m": [round(float(x), 5) for x in min_pt],
        "baked_max_m": [round(float(x), 5) for x in max_pt],
    }


def build_stripped_urdf(source_urdf: Path, out_urdf: Path, work_tmp: Path) -> dict:
    """Strip all 4 arms (fl_/fr_/bl_/br_), map package:// meshes to local paths, and sanitize colliders/masses."""
    if not source_urdf.is_file():
        raise FileNotFoundError(f"Source URDF not found: {source_urdf}")

    root = ET.fromstring(source_urdf.read_text(encoding="utf-8"))
    root.attrib["name"] = "cobot_magic_tracer2_body"

    removed_links: list[str] = []
    removed_joints: list[str] = []
    kept_links: list[str] = []
    kept_joints: list[str] = []
    mapped_meshes: list[str] = []

    for elem in list(root):
        if elem.tag not in ("link", "joint"):
            continue
        name = elem.attrib.get("name", "")
        if any(name.startswith(pref) for pref in ARM_PREFIXES):
            root.remove(elem)
            if elem.tag == "link":
                removed_links.append(name)
            else:
                removed_joints.append(name)
            continue
        if elem.tag == "link":
            kept_links.append(name)
        else:
            kept_joints.append(name)

    # Sanitize links & rewrite package:// paths to local absolute paths
    for lk in root.findall("link"):
        lname = lk.attrib["name"]

        # Replace 55 MB concave body_v2.dae collider with exact non-overlapping box primitives
        if lname == "body_Link":
            for col in list(lk.findall("collision")):
                lk.remove(col)
            for cname, (cx, cy, cz), (sx, sy, sz) in BODY_V2_COLLISION_BOXES:
                col_el = ET.SubElement(lk, "collision", {"name": f"body_col_{cname}"})
                ET.SubElement(col_el, "origin", {"xyz": f"{cx:.6f} {cy:.6f} {cz:.6f}", "rpy": "0 0 0"})
                geom_el = ET.SubElement(col_el, "geometry")
                ET.SubElement(geom_el, "box", {"size": f"{sx:.6f} {sy:.6f} {sz:.6f}"})

        # Fix upstream copy-pasted 3.736 kg mass on tiny camera brackets so lift/tilt holds cleanly
        if lname in ("camera_stand_1_Link", "camera_stand_2_Link"):
            mass_val = 0.15 if lname == "camera_stand_1_Link" else 0.10
            iner = lk.find("inertial")
            if iner is not None:
                m_el = iner.find("mass")
                if m_el is not None:
                    m_el.attrib["value"] = f"{mass_val:.4f}"
                o_el = iner.find("origin")
                if o_el is not None:
                    o_el.attrib["xyz"] = "0 0 0"
                i_el = iner.find("inertia")
                if i_el is not None:
                    scale = mass_val / 3.736
                    for k in ("ixx", "iyy", "izz"):
                        i_el.attrib[k] = f"{max(1e-4, float(i_el.attrib.get(k, '0.001')) * scale):.6f}"
                    for k in ("ixy", "ixz", "iyz"):
                        i_el.attrib[k] = "0.0"

        # Align camera_stand_2_Link collision rpy with visual rpy
        if lname == "camera_stand_2_Link":
            col = lk.find("collision")
            if col is not None:
                orig = col.find("origin")
                if orig is not None:
                    orig.attrib["rpy"] = "0.0 3.14 0.0"

        # Resolve all package:// mesh URIs (and bake tracer2.dae parent mm-scale matrix cleanly into meters)
        for mesh_el in lk.findall(".//mesh"):
            uri = mesh_el.attrib.get("filename", "")
            if uri:
                resolved = resolve_package_uri(uri)
                if resolved.name == "tracer2.dae":
                    baked_dae = work_tmp / "baked_meshes" / "tracer2_baked.dae"
                    bake_stats = bake_collada_transforms(resolved, baked_dae)
                    print(f"[convert_official_chassis] Baked tracer2.dae -> {bake_stats}")
                    resolved = baked_dae
                mesh_el.attrib["filename"] = resolved.as_posix()
                mapped_meshes.append(f"{uri} -> {resolved.name}")

    # Increase effort limits on camera lift/tilt joints so they hold target pose cleanly under gravity
    for jt in root.findall("joint"):
        jname = jt.attrib["name"]
        lim = jt.find("limit")
        if jname == "camera_stand_1_joint" and lim is not None:
            lim.attrib["effort"] = "200.0"
        elif jname == "camera_stand_2_joint" and lim is not None:
            lim.attrib["effort"] = "50.0"

    out_urdf.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(str(out_urdf), encoding="utf-8", xml_declaration=True)
    return {
        "source_urdf": str(source_urdf),
        "kept_links": kept_links,
        "kept_joints": kept_joints,
        "removed_link_count": len(removed_links),
        "removed_joint_count": len(removed_joints),
        "mapped_mesh_count": len(mapped_meshes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-urdf", type=Path, default=SOURCE_URDF)
    parser.add_argument("--output-usd", type=Path, default=OUTPUT_USD)
    args, _ = parser.parse_known_args()

    t0 = time.perf_counter()
    work_tmp = Path(tempfile.mkdtemp(prefix="cobot_magic_urdf_conv_"))
    try:
        stripped_urdf = work_tmp / "cobot_magic_tracer2_body.urdf"
        strip_info = build_stripped_urdf(args.source_urdf, stripped_urdf, work_tmp)
        print(f"[convert_official_chassis] Stripped URDF ready: kept {len(strip_info['kept_links'])} links, "
              f"{len(strip_info['kept_joints'])} joints; removed {strip_info['removed_link_count']} arm links, "
              f"{strip_info['removed_joint_count']} arm joints; mapped {strip_info['mapped_mesh_count']} meshes.")

        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True, "width": 640, "height": 480})
        try:
            from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
            from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

            usd_out_dir = work_tmp / "usd_build"
            usd_out_dir.mkdir(parents=True, exist_ok=True)

            cfg = URDFImporterConfig(
                urdf_path=str(stripped_urdf),
                usd_path=str(usd_out_dir),
                merge_fixed_joints=False,
                merge_mesh=False,
                debug_mode=False,
                collision_from_visuals=False,
                collision_type="Convex Hull",
                allow_self_collision=False,
                ros_package_paths=[
                    {"name": k, "path": str(v)} for k, v in PKG_ROOTS.items()
                ],
                fix_base=True,
                joint_drive_type="force",
                joint_target_type="position",
                override_joint_stiffness={
                    "left_joint": 500.0,
                    "right_joint": 500.0,
                    "camera_stand_1_joint": 5000.0,
                    "camera_stand_2_joint": 500.0,
                },
                override_joint_damping={
                    "left_joint": 50.0,
                    "right_joint": 50.0,
                    "camera_stand_1_joint": 200.0,
                    "camera_stand_2_joint": 30.0,
                },
                run_asset_transformer=False,
                run_multi_physics_conversion=True,
            )
            importer = URDFImporter(cfg)
            imported_path = Path(importer.import_urdf())
            print(f"[convert_official_chassis] URDFImporter generated: {imported_path}")

            # Open imported stage, verify/normalize metadata, and export a single self-contained binary .usd
            src_stage = Usd.Stage.Open(str(imported_path))
            if src_stage is None:
                raise RuntimeError(f"Failed to open imported stage: {imported_path}")

            UsdGeom.SetStageUpAxis(src_stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(src_stage, 1.0)

            # Set clean metadata on root layer
            src_stage.GetRootLayer().customLayerData = {
                "source": "agilexrobotics/mobile_aloha_sim@v2.0.0:aloha_tracer2_dabai_dark.urdf",
                "arms_stripped": True,
                "fix_base": True,
                "coordinate_frame": "REP-103",
                "purpose": "Self-contained official Cobot Magic Tracer2 chassis + body_v2 + lift/tilt camera stand (no arms).",
            }

            # Flatten to a single self-contained binary Crate .usd (zero external mesh/sublayer dependencies)
            args.output_usd.parent.mkdir(parents=True, exist_ok=True)
            if args.output_usd.exists():
                args.output_usd.unlink()
            flat_layer = src_stage.Flatten()
            flat_layer.Export(str(args.output_usd), args={"format": "usdc"})

            # Verify exported self-contained USD
            out_stage = Usd.Stage.Open(str(args.output_usd))
            default_prim = out_stage.GetDefaultPrim()
            art_roots = []
            fixed_joints = []
            joints = []
            colliders = []
            meshes = []
            external_deps = [r for r in out_stage.GetRootLayer().GetExternalReferences() if r]

            for prim in out_stage.Traverse():
                p = str(prim.GetPath())
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    art_roots.append(p)
                if prim.IsA(UsdPhysics.FixedJoint):
                    fixed_joints.append(p)
                if prim.IsA(UsdPhysics.Joint):
                    joints.append({"path": p, "type": prim.GetTypeName()})
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    colliders.append(p)
                if prim.IsA(UsdGeom.Mesh):
                    meshes.append(p)

            bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
            overall_rng = bbox_cache.ComputeWorldBound(default_prim).ComputeAlignedRange()
            overall_min = [round(float(overall_rng.GetMin()[i]), 4) for i in range(3)]
            overall_max = [round(float(overall_rng.GetMax()[i]), 4) for i in range(3)]

            summary = {
                "output_usd": str(args.output_usd),
                "file_size_mb": round(args.output_usd.stat().st_size / (1024 * 1024), 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "default_prim": str(default_prim.GetPath()) if default_prim else None,
                "up_axis": UsdGeom.GetStageUpAxis(out_stage),
                "meters_per_unit": UsdGeom.GetStageMetersPerUnit(out_stage),
                "world_bbox_min_m": overall_min,
                "world_bbox_max_m": overall_max,
                "external_references": external_deps,
                "articulation_roots": art_roots,
                "fixed_joints": fixed_joints,
                "joints": joints,
                "collider_count": len(colliders),
                "colliders": colliders,
                "mesh_count": len(meshes),
                "strip_info": strip_info,
            }
            print("CONVERT_CHASSIS_RESULT_BEGIN")
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            print("CONVERT_CHASSIS_RESULT_END", flush=True)
            if external_deps:
                raise RuntimeError(f"Exported USD is NOT self-contained! External refs: {external_deps}")
            if overall_max[0] > 0.45 or overall_min[0] < -0.55 or overall_max[2] > 1.70:
                raise RuntimeError(
                    f"Exported chassis USD bounding box out of expected meter scale: min={overall_min}, max={overall_max}"
                )
        finally:
            app.close()
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

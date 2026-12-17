"""Build the common rear teaching arm USD from the official left/right URDF subtrees."""

import argparse
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from convert_official_chassis import OUTPUT_USD, SOURCE_URDF, resolve_package_uri


def extract(source, dest):
    tree = ET.parse(source)
    root = ET.Element("robot", name="piper_master")
    for elem in tree.getroot():
        name = elem.get("name", "")
        if elem.tag not in ("link", "joint") or not name.startswith("bl_") or name == "bl_base_joint":
            continue
        other = tree.find(f"{elem.tag}[@name='br_{name[3:]}']")
        xml = ET.tostring(elem, encoding="unicode").strip()
        if other is None or xml.replace("bl_", "br_") != ET.tostring(other, encoding="unicode").strip():
            raise ValueError(f"Different rear arms at {name}, cannot share one asset")
        root.append(ET.fromstring(xml.replace('="bl_', '="')))
    if len(root.findall("joint")) != 8 or len(root.findall("link")) != 9:
        raise ValueError("Expected 9 rigid links and 8 joints")
    for mesh in root.findall(".//mesh"):
        mesh.set("filename", resolve_package_uri(mesh.get("filename")).as_posix())
    ET.ElementTree(root).write(dest, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True, help="External conversion scratch folder")
    args, _ = parser.parse_known_args()
    sys.argv[1:] = []
    work = Path(tempfile.mkdtemp(dir=args.work, prefix="master_"))
    urdf = work / "piper_master.urdf"
    extract(SOURCE_URDF, urdf)
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from pxr import Usd, UsdPhysics

        usd_dir = work / "usd"
        usd_dir.mkdir()
        config = URDFImporterConfig(
            urdf_path=str(urdf),
            usd_path=str(usd_dir),
            merge_fixed_joints=False,
            merge_mesh=False,
            collision_from_visuals=False,
            collision_type="Convex Hull",
            fix_base=True,
            allow_self_collision=False,
            joint_drive_type="force",
            joint_target_type="position",
            run_asset_transformer=False,
            run_multi_physics_conversion=True,
            override_joint_stiffness={
                f"joint{i}": v for i, v in enumerate([800] * 3 + [200] * 3 + [600] * 2, 1)
            },
            override_joint_damping={f"joint{i}": v for i, v in enumerate([40] * 3 + [12] * 3 + [8] * 2, 1)},
        )
        stage = Usd.Stage.Open(str(URDFImporter(config).import_urdf()))
        stage.GetRootLayer().customLayerData = {"source": SOURCE_URDF.name, "subtrees": "bl_, br_"}
        joints = [
            p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)
        ]
        if not stage.GetDefaultPrim() or len(joints) != 8:
            raise ValueError("Incomplete master articulation")
        output = OUTPUT_USD.with_name("piper_master.usdc")
        flat = stage.Flatten()
        if any(flat.GetExternalReferences()) or flat.GetExternalAssetDependencies():
            raise ValueError("Master USD still depends on conversion inputs")
        if not flat.Export(str(output)):
            raise RuntimeError(f"Could not write {output}")
        print(
            "Exported",
            output,
            [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)],
            flush=True,
        )
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()

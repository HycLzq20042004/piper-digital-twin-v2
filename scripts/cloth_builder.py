"""Generate indexed towel / shirt assets and bind the native PhysX 6.2 surface solver."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATH = "/World/Garment"


def geometry(kind):
    if kind == "towel_rect":
        nx, ny, length, width = 19, 25, 0.22, 0.30
    elif kind == "tshirt_flat":
        nx, ny, length, width = 27, 31, 0.32, 0.36
    else:
        raise ValueError("Unknown garment")
    vertices, faces, ids = [], [], {}
    for i in range(nx - 1):
        for j in range(ny - 1):
            s, t = (i + 0.5) / (nx - 1), abs(2 * (j + 0.5) / (ny - 1) - 1)
            if kind == "tshirt_flat" and (
                t > 0.61 and (s < 0.53 + 0.12 * t or s > 1 - 0.09 * t) or s > 0.90 + 0.10 * min(1, t / 0.27)
            ):
                continue
            corners = []
            for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                if (a, b) not in ids:
                    ids[a, b] = len(vertices)
                    vertices.append([0.524 + length * a / (nx - 1), width * (b / (ny - 1) - 0.5), 0.757])
                corners.append(ids[a, b])
            a, b, c, d = corners
            faces.extend([[a, b, c], [a, c, d]])
    return np.array(vertices, np.float32), np.array(faces, np.int32)


def bake():
    lines = ["#usda 1.0", '(defaultPrim = "Garments")', 'def Scope "Garments" {']
    for kind in ("towel_rect", "tshirt_flat"):
        p, f = geometry(kind)
        # Face colours retain the weave and corner markers when the mesh folds.
        centers = p[f].reshape(-1, 6, 3).mean(axis=1)
        colors = []
        for x, y, _ in centers:
            warp = int((x - 0.50) * 75) % 4 == 0
            weft = int((y + 0.20) * 80) % 4 == 0
            hem = np.min(np.abs(p[:, 1].max() - abs(y))) < 0.01
            color = (
                "(0.69,0.35,0.12)"
                if hem
                else "(0.88,0.72,0.44)"
                if warp and weft
                else "(0.32,0.55,0.57)"
                if warp or weft
                else "(0.06,0.22,0.36)"
            )
            colors.extend([color, color])
        pts = ",".join("(" + ",".join(f"{v:.6f}" for v in row) + ")" for row in p)
        lines.append(f'''def Mesh "{kind}" {{
            point3f[] points = [{pts}]
            int[] faceVertexCounts = {([3] * len(f))}
            int[] faceVertexIndices = {f.ravel().tolist()}
            color3f[] primvars:displayColor = [{",".join(colors)}] (interpolation = "uniform")
            uniform token subdivisionScheme = "none"
            bool doubleSided = true
        }}''')
    (ROOT / "scenes/cloth_folding_scene.usda").write_text("\n".join(lines + ["}"]), encoding="utf8")


class Cloth:
    def __init__(self, stage, kind):
        from omni.physx.scripts import deformableUtils as deform
        from omni.physx.scripts import physicsUtils
        from pxr import PhysxSchema, UsdPhysics

        self.initial, self.faces = geometry(kind)
        prim = stage.DefinePrim(PATH, "Mesh")
        prim.GetReferences().AddReference(str(ROOT / "scenes/cloth_folding_scene.usda"), "/Garments/" + kind)
        if not deform.set_physics_surface_deformable_body(stage, prim.GetPath()):
            raise RuntimeError("PhysX surface schema application failed")
        prim.ApplyAPI("PhysxSurfaceDeformableBodyAPI")
        for key, val in {
            "selfCollision": True,
            "enableSpeculativeCCD": True,
            "solverPositionIterationCount": 12,
            "collisionPairUpdateFrequency": 2,
            "collisionIterationMultiplier": 1,
        }.items():
            prim.GetAttribute("physxDeformableBody:" + key).Set(val)
        api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateRestOffsetAttr(0.001)
        api.CreateContactOffsetAttr(0.003)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.026)
        mat = "/World/TextilePhysics"
        deform.add_surface_deformable_material(
            stage,
            mat,
            dynamic_friction=0.7,
            static_friction=0.9,
            surface_thickness=0.0016,
            surface_stretch_stiffness=250,
            surface_shear_stiffness=95,
            surface_bend_stiffness=0.000025,
        )
        physicsUtils.add_physics_material_to_prim(stage, prim, mat)
        mp = stage.GetPrimAtPath(mat)
        mp.ApplyAPI("PhysxSurfaceDeformableMaterialAPI")
        mp.GetAttribute("physxDeformableMaterial:elasticityDamping").Set(0.025)
        mp.GetAttribute("physxDeformableMaterial:bendDamping").Set(0.002)
        self.corner_ids = [
            int(np.argmin(np.linalg.norm(self.initial[:, :2] - xy, axis=1)))
            for xy in ((0.524, 0.18), (0.524, -0.18), (0.854, 0.18), (0.854, -0.18))
        ]
        self.area0 = self.area(self.initial)

    def bind(self):
        from isaacsim.core.simulation_manager import SimulationManager

        self.sim = SimulationManager.get_physics_simulation_view()
        self.view = self.sim.create_surface_deformable_body_view(PATH)
        if self.view.count != 1:
            raise RuntimeError("GPU surface solver did not instantiate garment")

    def points(self):
        return self.view.get_simulation_nodal_positions().numpy()[0, : len(self.initial)].copy()

    def reset(self):
        import warp as wp

        p = self.view.get_simulation_nodal_positions()
        idx = wp.array([0], device=p.device, dtype=wp.uint32)
        self.view.set_simulation_nodal_positions(wp.array(self.initial[None], device=p.device), idx)
        self.view.set_simulation_nodal_velocities(wp.zeros_like(p), idx)

    def area(self, p):
        from PIL import Image, ImageDraw

        # Union of projected triangles at 0.5 mm/pixel, including overlaps and holes.
        pts = np.rint((p[:, :2] - p[:, :2].min(axis=0)) * 2000).astype(np.int32)
        w, h = pts.max(axis=0) + 2
        if w * h > 8_000_000:
            raise ValueError("Deformable vertex bounds diverged")
        mask = Image.new("L", (int(w), int(h)))
        draw = ImageDraw.Draw(mask)
        for tri in pts[self.faces].reshape(-1, 6).tolist():
            draw.polygon(tri, fill=1)
        return mask.histogram()[1] / 4e6

    def metrics(self):
        p = self.points()
        area = self.area(p)
        lo, hi = p.min(axis=0), p.max(axis=0)
        return {
            "area_ratio": area / self.area0,
            "projected_area_m2": area,
            "centroid": p.mean(axis=0).tolist(),
            "on_table": bool(
                lo[0] >= 0.499
                and hi[0] <= 1.201
                and lo[1] >= -0.601
                and hi[1] <= 0.601
                and lo[2] >= 0.747
                and np.median(p[:, 2]) < 0.78
            ),
            "corners": p[self.corner_ids].tolist(),
            "min_z": float(lo[2]),
            "max_z": float(hi[2]),
        }


if __name__ == "__main__":
    bake()

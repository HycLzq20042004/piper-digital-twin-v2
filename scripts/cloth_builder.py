"""Generate indexed towel / shirt assets and bind the native PhysX 6.2 surface solver."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATH = "/World/Garment"


@dataclass(frozen=True)
class Fabric:
    thickness_mm: float
    mass_g: float
    stretch: float
    shear: float
    bend: float
    rest_mm: float = 1.0
    contact_mm: float = 3.0
    elasticity_damping: float = 0.025
    bend_damping: float = 0.002


# Simulation presets for the same cut. Keep the mesh and landmark IDs
# identical so that paired trials differ only in material properties.
SHIRT_FABRICS = {
    "standard": Fabric(1.6, 43, 320, 120, 0.00010),
    # Keep the heavy knit's bending stiffness, with less mass and bulk.
    "medium": Fabric(2.2, 56, 398, 147, 0.00045, rest_mm=1.1, contact_mm=3.1,
                     elasticity_damping=0.031, bend_damping=0.0032),
    "heavy": Fabric(2.6, 65, 450, 165, 0.00045, rest_mm=1.3, contact_mm=3.3,
                    elasticity_damping=0.035, bend_damping=0.004),
}
TOWEL = Fabric(1.6, 26, 250, 95, 0.000025)


def shirt_vertex(i, j):
    """Cut a curved neck and sloping sleeves from a continuous structured mesh."""
    side = (j - 20) / 12
    y = abs(side) * 0.108
    if i < 21:
        # Near-straight side seams with a small waist taper.
        return 0.524 + i * 0.009, side * (0.108 - 0.003 * np.sin(i * np.pi / 21)), 0.757
    u = (i - 21) / 13
    sleeve = max(0, (y - 0.108) / 0.072)
    underarm = 0.713 + 0.004 * sleeve - 0.010 * np.sin(np.pi * sleeve)
    neck = 0.029 * np.sqrt(max(0, 1 - (y / 0.044) ** 2))
    shoulder = 0.844 - neck - max(0, y - 0.056) * 0.23
    y -= 0.014 * sleeve * (1 - u)
    return (1 - u) * underarm + u * shoulder, np.copysign(y, side), 0.757


def geometry(kind):
    if kind == "towel_rect":
        nx, ny = 19, 25
    elif kind == "tshirt_flat":
        nx, ny = 35, 41
    else:
        raise ValueError("Unknown garment")
    vertices, faces, ids = [], [], {}
    for i in range(nx - 1):
        for j in range(ny - 1):
            if kind == "tshirt_flat" and i < 21 and not 8 <= j < 32:
                continue
            corners = []
            for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                if (a, b) not in ids:
                    ids[a, b] = len(vertices)
                    if kind == "tshirt_flat":
                        vertices.append(shirt_vertex(a, b))
                    else:
                        vertices.append((0.524 + 0.22 * a / (nx - 1), 0.30 * (b / (ny - 1) - 0.5), 0.757))
                corners.append(ids[a, b])
            a, b, c, d = corners
            # Mirror the bias of the triangle diagonals across the centreline.
            if kind == "tshirt_flat" and j < (ny - 1) // 2:
                faces.extend([[a, b, d], [b, c, d]])
            else:
                faces.extend([[a, b, c], [a, c, d]])
    return np.array(vertices, np.float32), np.array(faces, np.int32)


def cotton_texture():
    """Fabric coordinates in metres. All trim travels with the same deformable surface."""
    from PIL import Image, ImageDraw

    size = 1024
    rng = np.random.default_rng(411)
    row, col = np.mgrid[:size, :size].astype(np.float32)
    x, y = 0.85 - row * 0.34 / size, abs(0.19 - col * 0.38 / size)
    neck = np.hypot(y / 0.044, (0.844 - x) / 0.029)
    cuff = 0.166 + 0.014 * (x - 0.717) / 0.099 - y
    yarn = rng.normal(0, 5, x.shape) + rng.normal(0, 1.6, (size, 1))
    yarn += 2.4 * np.sin(col * 2 + 0.6 * np.sin(row * 1.3))
    fabric = np.full((*x.shape, 3), (55, 126, 148), dtype=np.float32)
    edge = ((neck < 1.26) & (x > 0.80)) | ((cuff < 0.008) & (x > 0.69))
    fabric[edge] = (24, 65, 86)
    fabric[(neck < 1.12) & (x > 0.80) | ((cuff < 0.003) & (x > 0.69))] = (232, 223, 194)
    fabric[x < 0.534] *= 0.90
    # Close double needle stitches and raglan shoulder seams.
    seam = np.abs(y - (0.108 - (x - 0.713) * 0.49))
    stitches = (np.abs(x - 0.533) < 0.00055) | (np.abs(x - 0.531) < 0.00045)
    fabric[stitches & (col % 6 < 4)] *= 1.33
    fabric[(x > 0.713) & (seam < 0.001)] *= 0.78
    fabric[(x > 0.713) & (np.abs(seam - 0.002) < 0.00045)] *= 1.20
    cloth = Image.fromarray(np.clip(fabric + yarn[..., None], 0, 255).astype("uint8"))
    pen = ImageDraw.Draw(cloth)
    # Small woven sun / mountain chest badge and a folded side label.
    pen.ellipse((631, 225, 698, 292), fill=(30, 77, 91), outline=(245, 229, 183), width=4)
    pen.ellipse((666, 236, 682, 252), fill=(251, 169, 72))
    pen.polygon([(639, 268), (656, 245), (667, 261), (675, 254), (690, 270)], fill=(243, 233, 202))
    pen.rounded_rectangle((232, 924, 255, 961), radius=3, fill=(233, 161, 79))
    pen.line((237, 933, 250, 933), fill=(45, 65, 70), width=3)
    dest = ROOT / "assets/textures/Cotton.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cloth.save(dest)


def bake():
    if __package__:
        from .material_atlas import atlas_uv, bake_atlas
    else:
        from material_atlas import atlas_uv, bake_atlas
    cotton_texture()
    bake_atlas()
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
            if kind == "tshirt_flat":
                cuff = abs(y) > 0.169 or x < 0.535
                color = "(0.045,0.145,0.235)" if cuff else "(0.070,0.235,0.380)"
            colors.extend([color, color])
        pts = ",".join("(" + ",".join(f"{v:.6f}" for v in row) + ")" for row in p)
        binding = ' (prepend apiSchemas = ["MaterialBindingAPI"])' if kind == "tshirt_flat" else ""
        fabric = ""
        if kind == "tshirt_flat":
            coords = (atlas_uv("Cotton", (0.19 - y) / 0.38, (x - 0.51) / 0.34) for x, y, _ in p)
            uv = ", ".join(f"({s:.6f}, {t:.6f})" for s, t in coords)
            fabric = f"""
            texCoord2f[] primvars:st = [{uv}] (interpolation = "vertex")
            rel material:binding = </Garments/{kind}/Cotton>
            def Material "Cotton" {{
                token outputs:surface.connect = </Garments/{kind}/Cotton/Finish.outputs:surface>
                def Shader "Finish" {{
                    uniform token info:id = "UsdPreviewSurface"
                    color3f inputs:diffuseColor.connect = </Garments/{kind}/Cotton/Weave.outputs:rgb>
                    float inputs:roughness = 0.94
                    float inputs:ior = 1.34
                    token outputs:surface
                }}
                def Shader "Weave" {{
                    uniform token info:id = "UsdUVTexture"
                    asset inputs:file = @../assets/textures/StudioAtlas.png@
                    token inputs:sourceColorSpace = "sRGB"
                    float2 inputs:st.connect = </Garments/{kind}/Cotton/UV.outputs:result>
                    float3 outputs:rgb
                }}
                def Shader "UV" {{
                    uniform token info:id = "UsdPrimvarReader_float2"
                    token inputs:varname = "st"
                    float2 outputs:result
                }}
            }}"""
        lines.append(f'''def Mesh "{kind}"{binding} {{
            point3f[] points = [{pts}]
            int[] faceVertexCounts = {([3] * len(f))}
            int[] faceVertexIndices = {f.ravel().tolist()}
            color3f[] primvars:displayColor = [{",".join(colors)}] (interpolation = "uniform")
            uniform token subdivisionScheme = "none"
            bool doubleSided = true{fabric}
        }}''')
    (ROOT / "scenes/cloth_folding_scene.usda").write_text("\n".join(lines + ["}"]), encoding="utf8")


class Cloth:
    def __init__(self, stage, kind, shirt_material="standard"):
        from omni.physx.scripts import deformableUtils as deform
        from omni.physx.scripts import physicsUtils
        from pxr import PhysxSchema, UsdPhysics

        self.is_shirt = kind == "tshirt_flat"
        fabric = SHIRT_FABRICS[shirt_material] if self.is_shirt else TOWEL
        self.fabric = {"name": shirt_material if self.is_shirt else "towel", **asdict(fabric)}
        self.initial, self.faces = geometry(kind)
        prim = stage.DefinePrim(PATH, "Mesh")
        prim.GetReferences().AddReference(str(ROOT / "scenes/cloth_folding_scene.usda"), "/Garments/" + kind)
        if not deform.set_physics_surface_deformable_body(stage, prim.GetPath()):
            raise RuntimeError("PhysX surface schema application failed")
        prim.ApplyAPI("PhysxSurfaceDeformableBodyAPI")
        for key, val in {
            "selfCollision": True,
            "enableSpeculativeCCD": True,
            "solverPositionIterationCount": 18 if kind == "tshirt_flat" else 12,
            "collisionPairUpdateFrequency": 2,
            "collisionIterationMultiplier": 1,
        }.items():
            prim.GetAttribute("physxDeformableBody:" + key).Set(val)
        api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateRestOffsetAttr(fabric.rest_mm / 1000)
        api.CreateContactOffsetAttr(fabric.contact_mm / 1000)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(fabric.mass_g / 1000)
        mat = "/World/TextilePhysics"
        if not deform.add_surface_deformable_material(
            stage,
            mat,
            dynamic_friction=0.7,
            static_friction=0.9,
            surface_thickness=fabric.thickness_mm / 1000,
            # Reinforce the knit against diagonal stretch at the underarm.
            surface_stretch_stiffness=fabric.stretch,
            surface_shear_stiffness=fabric.shear,
            surface_bend_stiffness=fabric.bend,
        ):
            raise RuntimeError("PhysX fabric material could not be applied")
        physicsUtils.add_physics_material_to_prim(stage, prim, mat)
        mp = stage.GetPrimAtPath(mat)
        mp.ApplyAPI("PhysxSurfaceDeformableMaterialAPI")
        mp.GetAttribute("physxDeformableMaterial:elasticityDamping").Set(fabric.elasticity_damping)
        mp.GetAttribute("physxDeformableMaterial:bendDamping").Set(fabric.bend_damping)
        self.corner_ids = [
            int(np.argmin(np.linalg.norm(self.initial[:, :2] - xy, axis=1)))
            for xy in ((0.524, 0.18), (0.524, -0.18), (0.854, 0.18), (0.854, -0.18))
        ]
        self.area0 = self.area(self.initial)
        self.hem = np.flatnonzero(self.initial[:, 0] < 0.525)
        hem_y = self.initial[self.hem, 1]
        self.hem_left = self.hem[hem_y >= hem_y.max() - 0.042]
        self.hem_right = self.hem[hem_y <= hem_y.min() + 0.042]
        self.cuffs = np.flatnonzero(abs(self.initial[:, 1]) > 0.163)
        self.shoulders = [
            np.flatnonzero((self.initial[:, 0] > 0.830) & (self.initial[:, 1] * sign > 0.052))
            for sign in (1, -1)
        ]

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

        # Union of projected triangles at 1 mm/pixel, including overlaps and holes.
        pts = np.rint((p[:, :2] - p[:, :2].min(axis=0)) * 1000).astype(np.int32)
        w, h = int(pts[:, 0].max()) + 2, int(pts[:, 1].max()) + 2
        if w * h > 4_000_000:
            raise ValueError("Deformable vertex bounds diverged")
        mask = Image.new("L", (w, h))
        draw = ImageDraw.Draw(mask)
        for tri in pts[self.faces].reshape(-1, 6).tolist():
            draw.polygon(tri, fill=1)
        return mask.histogram()[1] / 1e6

    def metrics(self, points=None):
        from shirt_corners import corner_heights_mm

        p = self.points() if points is None else points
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
            "height_p95_mm": float((np.percentile(p[:, 2], 95) - 0.75) * 1000),
            "hem_skew_mm": float(
                abs(np.median(p[self.hem_left, 0]) - np.median(p[self.hem_right, 0])) * 1000
                if self.is_shirt
                else abs(p[self.corner_ids[0], 0] - p[self.corner_ids[1], 0]) * 1000
            ),
            "hem_lift_mm": float((p[self.hem, 2].max() - 0.75) * 1000),
            "cuff_offset_mm": float(np.max(abs(p[self.cuffs, 1] - np.median(p[:, 1])), initial=0) * 1000),
            "peak_xyz": p[p[:, 2].argmax()].tolist(),
            "corner_heights_mm": corner_heights_mm(p, 0.75) if self.is_shirt and area < self.area0 * 0.6 else None,
        }


if __name__ == "__main__":
    bake()

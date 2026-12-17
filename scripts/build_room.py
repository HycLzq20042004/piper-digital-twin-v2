"""Bake periodic studio materials and an entirely visual USD room."""

import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def build():
    if __package__:
        from .material_atlas import atlas_uv, bake_atlas
    else:
        from material_atlas import atlas_uv, bake_atlas

    tex = ROOT / "assets/textures"
    tex.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(612)
    y, x = np.mgrid[:1024, :1024] * (2 * np.pi / 1024)

    def noise(rows, cols):
        # Periodic, band-limited irregularities avoid moire and visible tile seams.
        grid = rng.standard_normal((rows, cols)).astype("float32")
        padded = Image.fromarray(np.pad(grid, 1, mode="wrap"))
        return np.asarray(
            padded.resize((1024, 1024), Image.Resampling.BICUBIC, box=(1, 1, cols + 1, rows + 1))
        )

    fine = noise(1024, 1024)
    grain = noise(85, 4) * 4 + noise(324, 11) * 2 + noise(9, 5) * 3
    grain += 1.8 * np.sin(70 * y + 2 * noise(8, 6) + np.sin(3 * x))
    linen = fine * 3 + noise(6, 8) * 1.4 + noise(480, 480) * 2
    concrete = noise(9, 9) * 2 + noise(70, 70) * 1.5 + fine * 3
    materials = {
        "Oak": ([183, 145, 106], grain, 0.62),
        "Linen": ([171, 175, 165], linen, 0.91),
        "Wall": ([224, 222, 214], fine * 1.4 + noise(6, 6), 0.87),
        "Floor": ([149, 154, 153], concrete, 0.55),
    }
    lines = ["#usda 1.0", '(defaultPrim = "Room")', 'def Xform "Room"', "{"]
    for name, (base, variation, rough) in materials.items():
        # Keep fine detail on the table. The larger distant surfaces need less texture memory.
        size = {"Oak": (1024, 1024), "Linen": (1024, 768), "Wall": (384, 384), "Floor": (768, 768)}[name]
        color_map = np.clip(np.array(base) + variation[..., None], 0, 255).astype("uint8")
        Image.fromarray(color_map).resize(size, Image.Resampling.LANCZOS).save(
            tex / f"{name}.jpg", quality=92, comment=name.encode("ascii")
        )
        rough_map = np.clip(rough - variation * 0.002, 0.55, 0.99)
        Image.fromarray(np.rint(rough_map * 255).astype("uint8")).resize(size).save(
            tex / f"{name}_roughness.png"
        )
        # Give RTX neutral surfaces their own base pigment. Keep the woven/resin
        # variation in the roughness map and full albedo maps for USD Preview.
        albedo = (
            "asset inputs:diffuse_texture = @../assets/textures/StudioAtlas.png@" if name == "Oak" else ""
        )
        lines.append(f'''def Material "{name}" {{
            token outputs:mdl:surface.connect = </Room/{name}/PBR.outputs:out>
            def Shader "PBR" {{
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
                color3f inputs:diffuse_color_constant = {tuple(round((v / 255) ** 2.2, 4) for v in base)}
                float inputs:reflection_roughness_constant = {rough}
                float inputs:reflection_roughness_texture_influence = 1
                asset inputs:reflectionroughness_texture = @../assets/textures/{name}_roughness.png@
                {albedo or "float inputs:metallic_constant = 0"}
                token outputs:out
            }}
            token outputs:surface.connect = </Room/{name}/Surface.outputs:surface>
            def Shader "Surface" {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Room/{name}/Color.outputs:rgb>
                float inputs:roughness.connect = </Room/{name}/Roughness.outputs:r>
                token outputs:surface
            }}
            def Shader "Color" {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @../assets/textures/{"StudioAtlas.png" if name == "Oak" else name + ".jpg"}@
                token inputs:sourceColorSpace = "sRGB"
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float2 inputs:st.connect = </Room/{name}/UV.outputs:result>
                float3 outputs:rgb
            }}
            def Shader "Roughness" {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @../assets/textures/{name}_roughness.png@
                token inputs:sourceColorSpace = "raw"
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float2 inputs:st.connect = </Room/{name}/UV.outputs:result>
                float outputs:r
            }}
            def Shader "UV" {{
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }}
        }}''')

    def panel(name, pts, material, u, v):
        st = [(0, 0), (u, 0), (u, v), (0, v)]
        if material in ("Oak", "Sky"):
            st = [atlas_uv(material, s / u, t / v) for s, t in st]
        lines.append(f'''def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            point3f[] points = {pts}
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0,1,2,3]
            bool doubleSided = true
            uniform token subdivisionScheme = "none"
            texCoord2f[] primvars:st = {st} (interpolation = "vertex")
            rel material:binding = </Room/{material}>
        }}''')

    panel("ResinFloor", [(-4, -4, 0.0006), (4, -4, 0.0006), (4, 4, 0.0006), (-4, 4, 0.0006)], "Floor", 8, 8)
    panel("BackWall", [(3, -4, 0), (3, 4, 0), (3, 4, 3), (3, -4, 3)], "Wall", 8, 3)
    panel("SideWall", [(-4, 3, 0), (3, 3, 0), (3, 3, 3), (-4, 3, 3)], "Wall", 7, 3)
    panel(
        "WorkSurface",
        [(0.5, -0.6, 0.7502), (1.2, -0.6, 0.7502), (1.2, 0.6, 0.7502), (0.5, 0.6, 0.7502)],
        "Oak",
        1,
        2,
    )
    # Round the mat corners, keeping the surface below the garment rest offset.
    rim = []
    for corner, (xc, yc) in enumerate(((0.966, 0.456), (0.529, 0.456), (0.529, -0.456), (0.966, -0.456))):
        for step in range(9):
            a = math.pi * (corner + step / 8) / 2
            rim.append((round(xc + 0.024 * math.cos(a), 6), round(yc + 0.024 * math.sin(a), 6), 0.7505))
    st = [(round((px - 0.505) / 0.485, 6), round((py + 0.48) / 0.48, 6)) for px, py, _ in rim]
    lines.append(f"""def Mesh "Mat" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
        point3f[] points = {rim}
        int[] faceVertexCounts = [{len(rim)}]
        int[] faceVertexIndices = {list(range(len(rim)))}
        uniform token subdivisionScheme = "none"
        texCoord2f[] primvars:st = {st} (interpolation = "vertex")
        rel material:binding = </Room/Linen>
    }}""")
    # Three walls surround the cameras. The near wall is open for the overview.
    panel("WestWall", [(-3, -4, 0), (-3, -4, 3), (-3, 3, 3), (-3, 3, 0)], "Wall", 7, 3)

    def box(name, pos, size, color):
        lines.append(f'''def Cube "{name}" {{
            double size = 1
            color3f[] primvars:displayColor = [{color}]
            double3 xformOp:translate = {pos}
            double3 xformOp:scale = {size}
            uniform token[] xformOpOrder = ["xformOp:translate","xformOp:scale"]
        }}''')

    # Continuous resin floor, a wall of diffuse daylight and a separate electronics bench.
    white = (0.78, 0.79, 0.75)
    porcelain = (0.64, 0.70, 0.70)
    slate = (0.096, 0.167, 0.184)
    graphite = (0.028, 0.037, 0.046)
    alloy = (0.32, 0.39, 0.41)
    ash = (0.55, 0.345, 0.18)
    box("SkirtingRear", (2.98, -0.5, 0.045), (0.025, 7, 0.09), alloy)
    box("SkirtingSide", (0, 2.98, 0.045), (6, 0.025, 0.09), alloy)

    def shape(name, kind, pos, scale, color, rotation=(0, 0, 0)):
        props = {
            "Sphere": "double radius = 1",
            "Cube": "double size = 2",
            "Cylinder": "double radius = 1\n double height = 2",
        }[kind]
        lines.append(f'''def {kind} "{name}" {{
            {props}
            color3f[] primvars:displayColor = [{color}]
            double3 xformOp:translate = {pos}
            float3 xformOp:rotateXYZ = {rotation}
            double3 xformOp:scale = {scale}
            uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateXYZ","xformOp:scale"]
        }}''')

    def luminous(name, rgb):
        lines.append(f'''def Material "{name}" {{
            token outputs:surface.connect = </Room/{name}/Glow.outputs:surface>
            def Shader "Glow" {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:emissiveColor = {rgb}
                color3f inputs:diffuseColor = (0.08,0.09,0.1)
                token outputs:surface
            }}
        }}''')

    # Vary transmitted daylight across the opal window. Low frequencies give
    # soft tree silhouettes without placing any objects in the camera workspace.
    u, v = x / (2 * np.pi), y / (2 * np.pi)
    sky = np.array([202, 223, 240]) + 32 * np.sin(np.pi * v)[..., None]
    canopy = 0.64 + 0.09 * np.sin(13 * u) + 0.05 * noise(5, 11) + 0.013 * noise(16, 38)
    coverage = (0.5 + 0.5 * np.tanh((v - canopy) * 12))[..., None]
    glow = sky * (1 - coverage) + coverage * (np.array([147, 177, 160]) + 11 * noise(5, 10)[..., None])
    Image.fromarray(np.clip(glow, 0, 255).astype("uint8")).resize((1024, 448)).save(
        tex / "Daylight.jpg", quality=94, comment=b"Daylight"
    )
    lines.append("""def Material "Sky" {
        token outputs:surface.connect = </Room/Sky/Glow.outputs:surface>
        def Shader "Glow" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.09,0.11,0.13)
            color3f inputs:emissiveColor.connect = </Room/Sky/Daylight.outputs:rgb>
            float inputs:roughness = 0.95
            token outputs:surface
        }
        def Shader "Daylight" {
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @../assets/textures/StudioAtlas.png@
            token inputs:sourceColorSpace = "sRGB"
            float2 inputs:st.connect = </Room/Sky/UV.outputs:result>
            float3 outputs:rgb
        }
        def Shader "UV" {
            uniform token info:id = "UsdPrimvarReader_float2"
            token inputs:varname = "st"
            float2 outputs:result
        }
    }""")
    luminous("Strip", (6, 5.2, 4.1))
    luminous("LCD", (0.06, 0.42, 0.47))
    box("WindowReveal", (-0.47, 2.96, 1.76), (3.76, 0.11, 1.63), alloy)
    panel(
        "OpalGlass",
        [(-2.30, 2.89, 0.98), (1.36, 2.89, 0.98), (1.36, 2.89, 2.53), (-2.30, 2.89, 2.53)],
        "Sky",
        1,
        1,
    )
    for i, xpos in enumerate((-2.30, -1.08, 0.14, 1.36)):
        box(f"Post{i}", (xpos, 2.84, 1.76), (0.047, 0.1, 1.58), white)
    box("Sill", (-0.47, 2.81, 0.95), (3.84, 0.34, 0.055), ash)
    box("Shade", (-0.47, 2.78, 2.38), (3.78, 0.052, 0.39), porcelain)

    # Full-depth storage, finger pulls, recessed toe kicks and instrument countertop.
    box("Plinth", (0.10, 2.69, 0.054), (3.86, 0.46, 0.108), slate)
    box("Bench", (0.10, 2.66, 0.475), (3.9, 0.58, 0.77), graphite)
    box("Counter", (0.10, 2.635, 0.888), (4.0, 0.69, 0.063), ash)
    panel(
        "CounterGrain",
        [(-1.90, 2.29, 0.921), (2.1, 2.29, 0.921), (2.1, 2.98, 0.921), (-1.9, 2.98, 0.921)],
        "Oak",
        3,
        1,
    )
    for i in range(7):
        x0 = -1.57 + i * 0.556
        levels = 3 if i in (0, 1, 5) else 1
        for j in range(levels):
            h = 0.75 / levels
            z = 0.104 + h * (j + 0.5)
            box(f"Drawer{i}_{j}", (x0, 2.346, z), (0.550, 0.049, h - 0.006), slate if i < 2 else porcelain)
            box(f"Pull{i}_{j}", (x0, 2.31, z + h / 2 - 0.054), (0.17, 0.028, 0.014), graphite)
    # Wall cupboards and a warm under-cabinet task light on the rear return.
    box("ReturnBase", (2.67, 0.27, 0.431), (0.57, 3.20, 0.82), slate)
    box("ReturnTop", (2.64, 0.27, 0.868), (0.69, 3.26, 0.055), ash)
    for i in range(6):
        y0 = -1.05 + i * 0.53
        box(f"UpperDoor{i}", (2.808, y0, 1.925), (0.36, 0.522, 0.68), porcelain)
        box(f"LowerDoor{i}", (2.36, y0, 0.484), (0.044, 0.52, 0.69), slate)
        box(f"ReturnHandle{i}", (2.321, y0, 0.763), (0.03, 0.18, 0.018), alloy)
    panel(
        "TaskStrip",
        [(2.637, -1.31, 1.58), (2.637, 1.87, 1.58), (2.72, 1.87, 1.58), (2.72, -1.31, 1.58)],
        "Strip",
        1,
        1,
    )

    def scope(name, x0, y0, z):
        box(name + "Housing", (x0, y0, z + 0.103), (0.35, 0.213, 0.206), porcelain)
        box(name + "Bezel", (x0 - 0.05, y0 - 0.11, z + 0.106), (0.213, 0.018, 0.152), graphite)
        box(name + "Screen", (x0 - 0.05, y0 - 0.121, z + 0.106), (0.192, 0.006, 0.128), (0.012, 0.058, 0.086))
        for k in range(3):
            shape(
                name + "Dial" + str(k),
                "Cylinder",
                (x0 + 0.116, y0 - 0.125, z + 0.05 + k * 0.052),
                (0.017, 0.017, 0.016),
                alloy,
                (90, 0, 0),
            )
        for k in range(2):
            box(
                name + "Signal" + str(k),
                (x0 - 0.073, y0 - 0.126, z + 0.128 - 0.044 * k),
                (0.124 - 0.025 * k, 0.004, 0.009),
                (0.05, 0.69, 0.70) if k == 0 else (0.88, 0.55, 0.08),
            )

    scope("Analyzer", 1.48, 2.56, 0.922)
    scope("Supply", 1.48, 2.56, 1.13)
    scope("Scope", -1.51, 2.54, 0.922)
    for i, x0 in enumerate((-0.64, 0.87)):
        box(f"MonitorFoot{i}", (x0, 2.6, 0.936), (0.265, 0.188, 0.025), graphite)
        box(f"MonitorNeck{i}", (x0, 2.62, 1.05), (0.055, 0.06, 0.23), alloy)
        box(f"Monitor{i}", (x0, 2.585, 1.25), (0.625, 0.045, 0.364), graphite)
        box(f"Display{i}", (x0, 2.56, 1.255), (0.602, 0.007, 0.332), (0.014, 0.027, 0.042))
        box(f"Keyboard{i}", (x0, 2.393, 0.938), (0.415, 0.155, 0.024), graphite)
        shape(f"Mouse{i}", "Sphere", (x0 + 0.277, 2.404, 0.945), (0.036, 0.056, 0.023), graphite)
        if i == 0:
            for j in range(13):
                width = (0.25, 0.17, 0.36, 0.21, 0.32)[j % 5]
                box(
                    f"Readout{j}",
                    (x0 - 0.24 + width / 2, 2.552, 1.33 - j * 0.017),
                    (width, 0.004, 0.006),
                    slate if j % 3 else (0.12, 0.47, 0.39),
                )
        else:
            for j in range(48):
                t = (j - 23) / 10
                h = 0.018 + 0.165 * math.exp(-2 * t * t) + 0.048 * math.exp(-6 * (t - 1.6) ** 2)
                box(
                    f"Spectrum{j}",
                    (x0 - 0.24 + 0.01 * j, 2.552, 1.13 + h / 2),
                    (0.01, 0.004, h),
                    (0.064, 0.30, 0.45),
                )
        panel(
            f"Status{i}",
            [
                (x0 - 0.245, 2.55, 1.369),
                (x0 + 0.063, 2.55, 1.369),
                (x0 + 0.063, 2.55, 1.383),
                (x0 - 0.245, 2.55, 1.383),
            ],
            "LCD",
            1,
            1,
        )

    # Rolling lab stool with five castors.
    shape("Seat", "Sphere", (1.43, 1.836, 0.585), (0.22, 0.22, 0.053), (0.085, 0.166, 0.178))
    shape("Post", "Cylinder", (1.43, 1.836, 0.323), (0.032, 0.032, 0.225), alloy)
    for j in range(5):
        a = j * 2 * np.pi / 5
        dx, dy = map(float, (np.cos(a), np.sin(a)))
        shape(
            f"Spoke{j}",
            "Sphere",
            (1.43 + 0.11 * dx, 1.836 + 0.11 * dy, 0.102),
            (0.15, 0.019, 0.02),
            alloy,
            (0, 0, j * 72),
        )
        shape(
            f"Wheel{j}",
            "Cylinder",
            (1.43 + 0.234 * dx, 1.836 + 0.234 * dy, 0.049),
            (0.047, 0.047, 0.026),
            graphite,
            (90, 0, j * 72),
        )

    # Curved broad leaves in ceramic pots at different heights.
    def plant(name, x0, y0, z, scale):
        shape(
            name + "Pot",
            "Cylinder",
            (x0, y0, z + 0.135 * scale),
            (0.142 * scale, 0.142 * scale, 0.135 * scale),
            (0.65, 0.47, 0.31),
        )
        shape(
            name + "Soil",
            "Cylinder",
            (x0, y0, z + 0.271 * scale),
            (0.134 * scale, 0.134 * scale, 0.005 * scale),
            (0.049, 0.031, 0.019),
        )
        for i in range(22):
            a = 2.40 * i
            dx, dy = math.cos(a), math.sin(a)
            length = scale * (0.35 + 0.38 * i / 22)
            radius = scale * (0.36 - 0.23 * i / 22)
            pts = []
            for t in np.linspace(0, 1, 10):
                r = radius * t**1.55
                height = z + 0.263 * scale + length * (1.48 * t - 0.58 * t**3)
                width = scale * (0.004 * t + 0.067 * math.sin(math.pi * t**2) ** 0.75)
                for side in (-1, 0, 1):
                    pts.append(
                        tuple(
                            round(float(v), 5)
                            for v in (
                                x0 + dx * r + side * dy * width,
                                y0 + dy * r - side * dx * width,
                                height - 0.22 * abs(side) * width,
                            )
                        )
                    )
            idx = [k + d for j in range(9) for k in (3 * j, 3 * j + 1) for d in (0, 1, 4, 3)]
            lines.append(f'''def Mesh "{name}Leaf{i}" {{
                point3f[] points = {pts}
                int[] faceVertexCounts = {[4] * 18}
                int[] faceVertexIndices = {idx}
                color3f[] primvars:displayColor = [(0.049,{0.13 + 0.035 * (i % 5)},0.062)]
                bool doubleSided = true
                uniform token subdivisionScheme = "none"
            }}''')

    plant("RubberFig", -2.10, 1.97, 0.001, 1.5)
    plant("DeskPlant", -0.095, 2.65, 0.923, 0.54)
    plant("Palm", 2.19, 2.18, 0.001, 1.45)
    for i, col in enumerate((slate, white, (0.44, 0.22, 0.08), porcelain)):
        box(f"Case{i}", (2.60, 0.49 + 0.34 * i, 1.003), (0.407, 0.315, 0.20), col)
        box(f"Label{i}", (2.394, 0.49 + 0.34 * i, 1.005), (0.008, 0.125, 0.046), white)
    # The instrument bench has a dedicated textile sampling station.
    clay = (0.63, 0.244, 0.122)
    denim = (0.066, 0.23, 0.30)
    sand = (0.72, 0.54, 0.33)
    box("SampleShelf", (-2.81, 1.13, 0.438), (0.36, 1.56, 0.872), slate)
    box("SampleShelfTop", (-2.793, 1.13, 0.893), (0.40, 1.59, 0.041), ash)
    for i in range(3):
        y0 = 0.62 + 0.51 * i
        box(f"SampleFront{i}", (-2.612, y0, 0.46), (0.039, 0.502, 0.784), porcelain)
        box(f"SampleGrip{i}", (-2.58, y0, 0.78), (0.028, 0.18, 0.017), graphite)
    # Bolts of cloth, rolled around hollow cardboard cores.
    for i, color in enumerate((denim, sand, white, clay, slate, porcelain)):
        y0 = 0.89 + 0.163 * i
        h = (0.34, 0.45, 0.36, 0.42, 0.48, 0.30)[i]
        shape(f"Roll{i}", "Cylinder", (-2.80, y0, 0.914 + h / 2), (0.078, 0.078, h / 2), color)
        shape(f"Core{i}", "Cylinder", (-2.80, y0, 0.926 + h / 2), (0.035, 0.035, h / 2), ash)
        shape(f"Hole{i}", "Cylinder", (-2.80, y0, 0.927 + h), (0.028, 0.028, 0.001), graphite)
    # A compact task lamp above the fabric inspection pad.
    shape("BasePlate", "Cylinder", (0.32, 2.68, 0.934), (0.098, 0.098, 0.013), graphite)
    shape("LampStem", "Cylinder", (0.32, 2.68, 1.126), (0.012, 0.012, 0.19), alloy)
    shape("LampJoint", "Sphere", (0.32, 2.68, 1.316), (0.024, 0.024, 0.024), graphite)
    shape("LampArm", "Cylinder", (0.32, 2.55, 1.39), (0.010, 0.010, 0.151), graphite, (60, 0, 0))
    shape("ShadeTop", "Cylinder", (0.32, 2.42, 1.455), (0.041, 0.041, 0.03), clay)
    shape("LampHood", "Sphere", (0.32, 2.42, 1.419), (0.109, 0.109, 0.065), clay)
    shape("ShadeRim", "Cylinder", (0.32, 2.42, 1.396), (0.108, 0.108, 0.015), clay)
    shape("LampDisc", "Cylinder", (0.32, 2.42, 1.38), (0.097, 0.097, 0.004), white)
    for i, color in enumerate((denim, white, sand, slate)):
        shape(
            f"Swatch{i}",
            "Cube",
            (0.25 + 0.007 * i, 2.49, 0.935 + i * 0.025),
            (0.155, 0.109, 0.012),
            color,
            (0, 0, -6 + 3 * i),
        )
    lines.append("""def DiskLight "InspectionLight" {
        float inputs:intensity = 14000
        float inputs:radius = 0.092
        color3f inputs:color = (1.0,0.72,0.43)
        double3 xformOp:translate = (0.32,2.42,1.346)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }""")
    # Small articulated inspection lamp, warm reflected light at the sample cabinet.
    lines.append("""def RectLight "ShelfWash" {
        float inputs:intensity = 1050
        float inputs:width = 0.68
        float inputs:height = 1.05
        color3f inputs:color = (1,0.87,0.68)
        double3 xformOp:translate = (-2.13,1.19,2.48)
        float xformOp:rotateY = 26
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateY"]
    }""")
    # Light axes point down local -Z. The window casts inward and the bench gets a narrow fill.
    lines.append("""def RectLight "Window" {
        float inputs:intensity = 1800
        float inputs:width = 3.4
        float inputs:height = 1.52
        bool inputs:enableColorTemperature = true
        float inputs:colorTemperature = 5600
        double3 xformOp:translate = (-0.47,2.71,1.98)
        float xformOp:rotateX = -67
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateX"]
    }
    def RectLight "Bounce" {
        float inputs:intensity = 680
        float inputs:width = 1.52
        float inputs:height = 1.1
        color3f inputs:color = (1,0.94,0.85)
        double3 xformOp:translate = (0.54,-1.38,2.24)
        float xformOp:rotateX = 38
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateX"]
    }
    def RectLight "BenchLight" {
        float inputs:intensity = 850
        float inputs:width = 0.19
        float inputs:height = 3.1
        color3f inputs:color = (1,0.81,0.59)
        double3 xformOp:translate = (2.66,0.26,1.55)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
}""")
    bake_atlas()
    (ROOT / "scenes/realistic_room_env.usda").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    build()

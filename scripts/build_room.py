"""Bake periodic studio materials and an entirely visual USD room."""

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def build():
    tex = ROOT / "assets/textures"
    tex.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[:1024, :1024] * (2 * np.pi / 1024)
    weave = np.sin(202 * x) * np.cos(198 * y)
    grain = np.sin(21 * y + 1.7 * np.sin(2 * x) + 0.3 * np.cos(7 * x + 3 * y))
    tile = np.minimum(np.abs(np.sin(x)), np.abs(np.sin(y)))
    materials = {
        "Oak": ([200, 177, 145], 9 * grain + 4 * np.sin(95 * y + grain), 0.79),
        "Linen": ([136, 157, 155], 11 * weave + 3 * np.cos(4 * x + 7 * y), 0.94),
        "Wall": ([209, 213, 209], 2 * np.sin(113 * x + 64 * y) + 2 * weave, 0.91),
        "Floor": ([144, 152, 155], 3 * weave - 27 * np.exp(-tile * 100), 0.86),
    }
    lines = ["#usda 1.0", '(defaultPrim = "Room")', 'def Xform "Room"', "{"]
    for name, (base, noise, rough) in materials.items():
        Image.fromarray(np.clip(np.array(base) + noise[..., None], 0, 255).astype("uint8")).save(
            tex / f"{name}.jpg", quality=90
        )
        rough_map = np.clip(rough - noise * 0.002, 0.55, 0.99)
        Image.fromarray(np.rint(rough_map * 255).astype("uint8")).save(tex / f"{name}_roughness.png")
        lines.append(f'''def Material "{name}" {{
            token outputs:surface.connect = </Room/{name}/Surface.outputs:surface>
            def Shader "Surface" {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </Room/{name}/Color.outputs:rgb>
                float inputs:roughness.connect = </Room/{name}/Roughness.outputs:r>
                token outputs:surface
            }}
            def Shader "Color" {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @../assets/textures/{name}.jpg@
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
        lines.append(f'''def Mesh "{name}" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            point3f[] points = {pts}
            int[] faceVertexCounts = [4]
            int[] faceVertexIndices = [0,1,2,3]
            bool doubleSided = true
            uniform token subdivisionScheme = "none"
            texCoord2f[] primvars:st = [(0,0),({u},0),({u},{v}),(0,{v})] (interpolation = "vertex")
            rel material:binding = </Room/{material}>
        }}''')

    panel("FloorTiles", [(-4, -4, 0.0006), (4, -4, 0.0006), (4, 4, 0.0006), (-4, 4, 0.0006)], "Floor", 8, 8)
    panel("BackWall", [(3, -4, 0), (3, 4, 0), (3, 4, 3), (3, -4, 3)], "Wall", 8, 3)
    panel("SideWall", [(-4, 3, 0), (3, 3, 0), (3, 3, 3), (-4, 3, 3)], "Wall", 7, 3)
    panel(
        "WorkSurface",
        [(0.5, -0.6, 0.7502), (1.2, -0.6, 0.7502), (1.2, 0.6, 0.7502), (0.5, 0.6, 0.7502)],
        "Oak",
        1,
        2,
    )
    panel(
        "Mat",
        [(0.505, -0.48, 0.7505), (0.99, -0.48, 0.7505), (0.99, 0.48, 0.7505), (0.505, 0.48, 0.7505)],
        "Linen",
        2,
        4,
    )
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

    box("SkirtingRear", (2.98, -0.5, 0.055), (0.035, 7, 0.11), (0.29, 0.33, 0.32))
    box("SkirtingSide", (0, 2.98, 0.055), (6, 0.035, 0.11), (0.29, 0.33, 0.32))
    box("WindowReveal", (-0.35, 2.94, 1.65), (2.38, 0.12, 1.38), (0.20, 0.24, 0.23))
    box("WindowGlass", (-0.35, 2.86, 1.65), (2.26, 0.035, 1.26), (0.78, 0.89, 0.93))
    for j, xpos in enumerate((-1.47, -0.72, 0.02, 0.77)):
        box("Mullion" + str(j), (xpos, 2.83, 1.65), (0.026, 0.05, 1.26), (0.77, 0.78, 0.72))
    box("Sash", (-0.35, 2.83, 1.75), (2.26, 0.04, 0.027), (0.74, 0.76, 0.71))
    box("Sill", (-0.35, 2.79, 0.95), (2.45, 0.27, 0.055), (0.54, 0.47, 0.36))
    lines.append("""def RectLight "Window" {
        float inputs:intensity = 1400
        float inputs:width = 1.8
        float inputs:height = 1.2
        bool inputs:enableColorTemperature = true
        float inputs:colorTemperature = 5400
        double3 xformOp:translate = (1.2,1.5,2.2)
        float xformOp:rotateX = -32
        uniform token[] xformOpOrder = ["xformOp:translate","xformOp:rotateX"]
    }
}""")
    (ROOT / "scenes/realistic_room_env.usda").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    build()

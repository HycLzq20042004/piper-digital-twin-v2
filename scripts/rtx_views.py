"""Four native RTX render products at the world, mast and wrist mounts."""

import numpy as np
import omni.replicator.core as rep
from pxr import Gf, UsdGeom

PRESETS = {
    "full_rig": (-0.15, -2.24, 2.48),
    "table_close": (1.48, -0.85, 1.52),
    "iso": (-0.85, -1.35, 1.75),
    "front": (2.5, 0, 1.40),
    "side": (0.55, -2.3, 1.35),
    "top": (0.35, 0, 2.85),
}


class Views:
    def __init__(self, stage, config):
        self.overview = UsdGeom.Camera(stage.GetPrimAtPath("/World/OverviewCamera"))
        paths = {"overview": "/World/OverviewCamera"}
        for key, cfg in config.items():
            path = f"{cfg['parent_prim_path']}/{cfg['mount_prim_name']}/Camera"
            camera = UsdGeom.Camera.Define(stage, path)
            intr = cfg["intrinsics"]["rgb"]
            w, h = intr["resolution_wh"]
            camera.CreateFocalLengthAttr(10.0)
            camera.CreateHorizontalApertureAttr(10 * w / intr["fx"])
            camera.CreateVerticalApertureAttr(10 * h / intr["fy"])
            camera.CreateClippingRangeAttr(Gf.Vec2f(*intr["clipping_range_m"]))
            prim = camera.GetPrim()
            prim.ApplyAPI("OmniLensDistortionOpenCvPinholeAPI")
            prim.GetAttribute("omni:lensdistortion:model").Set("opencvPinhole")
            attrs = {k: intr[k] for k in ("fx", "fy", "cx", "cy")}
            attrs.update(zip(("k1", "k2", "p1", "p2", "k3"), intr["distortion_k1_k2_p1_p2_k3"]))
            attrs["imageSize"] = Gf.Vec2i(w, h)
            for k, value in attrs.items():
                prim.GetAttribute("omni:lensdistortion:opencvPinhole:" + k).Set(value)
            paths[key.removesuffix("_camera")] = path
        self.products = {k: rep.create.render_product(path, (640, 480)) for k, path in paths.items()}
        self.mode = None
        self.annotators = {}
        self.set_mode("rgb")
        self.set_preset("full_rig")

    def set_preset(self, value):
        if value not in PRESETS:
            raise ValueError("Unknown overview preset")
        up = (1, 0, 0) if value == "top" else (0, 0, 1)
        self.overview.GetFocalLengthAttr().Set(31.0 if value == "full_rig" else 24.0)
        target = (0.72, 0, 0.79) if value == "table_close" else (0.35, 0, 0.62)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*PRESETS[value]), Gf.Vec3d(*target), Gf.Vec3d(*up))
        self.overview.GetPrim().GetAttribute("xformOp:transform").Set(view.GetInverse())
        self.preset = value

    def set_mode(self, value):
        if value not in ("rgb", "depth"):
            raise ValueError("Unknown stream mode")
        if self.mode == value:
            return
        for name, rp in self.products.items():
            if name in self.annotators:
                self.annotators[name].detach([rp.path])
            annotator = rep.AnnotatorRegistry.get_annotator(
                "rgb" if value == "rgb" else "distance_to_image_plane"
            )
            annotator.attach([rp.path])
            self.annotators[name] = annotator
        self.mode = value

    def capture(self, bridge):
        if bridge.raw.full():
            return
        images = {}
        for name, annotator in self.annotators.items():
            raw = annotator.get_data()
            if not isinstance(raw, np.ndarray) or raw.shape[:2] != (480, 640):
                return
            images[name] = (raw[..., :3] if self.mode == "rgb" else raw.reshape(480, 640)).copy()
        bridge.raw.put_nowait((self.mode, images))

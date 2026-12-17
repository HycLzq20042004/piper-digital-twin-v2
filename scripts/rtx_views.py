"""Four native RTX render products at the world, mast and wrist mounts."""

import numpy as np
import omni.replicator.core as rep
from pxr import Gf, UsdGeom

PRESETS = {
    "full_rig": (1.60, -2.20, 1.94),
    "table_close": (1.48, -0.68, 1.52),
    "iso": (-0.85, -1.35, 1.75),
    "front": (2.5, 0, 1.40),
    "side": (0.55, -2.3, 1.35),
    "top": (0.70, 0, 1.68),
}


class Views:
    def __init__(self, stage, config):
        self.overview = UsdGeom.Camera(stage.GetPrimAtPath("/World/OverviewCamera"))
        self.overview.CreateProjectionAttr(UsdGeom.Tokens.perspective)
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
        self.intr = config["head_camera"]["intrinsics"]["rgb"]
        self.depth, self.params, self.rgb = {}, {}, {}
        for name, rp in self.products.items():
            for channels, annot in (
                (self.rgb, "rgb"),
                (self.depth, "distance_to_image_plane"),
                (self.params, "CameraParams"),
            ):
                if channels is self.params and name not in ("head", "overview"):
                    continue
                channels[name] = rep.AnnotatorRegistry.get_annotator(annot)
                channels[name].attach([rp.path])
        self.latest = {}
        self.calibration = {}
        self.replaying = False
        self.sequence = 0
        self.mode = None
        self.set_mode("rgb")
        self.set_preset("full_rig")

    def set_preset(self, value):
        if value not in PRESETS:
            raise ValueError("Unknown overview preset")
        up = (1, 0, 0) if value == "top" else (0, 0, 1)
        focal_mm = {"full_rig": 36.0, "table_close": 40.0, "top": 48.0}
        self.overview.GetFocalLengthAttr().Set(focal_mm.get(value, 24.0))
        target = {"table_close": (0.71, 0, 0.88), "top": (0.70, 0, 0.75)}.get(value, (0.38, 0, 0.76))
        if value == "full_rig":
            target = (0.31, 0, 0.77)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*PRESETS[value]), Gf.Vec3d(*target), Gf.Vec3d(*up))
        self.overview.GetPrim().GetAttribute("xformOp:transform").Set(view.GetInverse())
        self.preset = value

    def for_replay(self, enabled):
        if self.replaying == enabled:
            return
        self.replaying = enabled
        # Legacy replay only needs the selected camera channel. Detaching unused
        # products also removes their RTX host-transfer graphs.
        other = self.depth if self.mode == "rgb" else self.rgb
        for group in (other, self.params):
            for name, anno in group.items():
                if enabled:
                    anno.detach([self.products[name].path])
                else:
                    anno.attach([self.products[name].path])
        self.calibration.clear()

    def set_mode(self, value):
        if value not in ("rgb", "depth"):
            raise ValueError("Unknown stream mode")
        replay = self.replaying
        if replay:
            self.for_replay(False)
        self.mode = value
        if replay:
            self.for_replay(True)

    def pixel(self, camera, u, v):
        if camera not in self.calibration or not (0 <= u < 640 and 0 <= v < 480):
            raise ValueError("Pixel outside a calibrated frame")
        z = float(self.latest[camera + "_depth"][v, u])
        if not np.isfinite(z) or not 0.01 < z < 10:
            raise ValueError("No usable depth at selected pixel")
        pose, fx, fy, cx, cy = self.calibration[camera]
        xd, yd = (u - cx) / fx, (v - cy) / fy
        x, y = xd, yd
        if camera == "head":
            k1, k2, p1, p2, k3 = self.intr["distortion_k1_k2_p1_p2_k3"]
            for _ in range(8):
                r2 = x * x + y * y
                scale = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
                x, y = (
                    (xd - 2 * p1 * x * y - p2 * (r2 + 2 * x * x)) / scale,
                    (yd - p1 * (r2 + 2 * y * y) - 2 * p2 * x * y) / scale,
                )
        return (np.array([x * z, -y * z, -z, 1]) @ pose)[:3]

    def project_head(self, point):
        if "head" not in self.calibration:
            return None
        pose, fx, fy, cx, cy = self.calibration["head"]
        p = np.r_[point, 1.0] @ np.linalg.inv(pose)
        if p[2] >= 0:
            return None
        x, y = -p[0] / p[2], p[1] / p[2]
        k1, k2, a, b, k3 = self.intr["distortion_k1_k2_p1_p2_k3"]
        rr = x * x + y * y
        scale = 1 + rr * (k1 + rr * (k2 + rr * k3))
        return [
            round(float(cx + fx * (x * scale + 2 * a * x * y + b * (rr + 2 * x * x)))),
            round(float(cy + fy * (y * scale + a * (rr + 2 * y * y) + 2 * b * x * y))),
        ]

    def capture(self, bridge):
        if self.replaying:
            if bridge.raw.full():
                return
            group = self.rgb if self.mode == "rgb" else self.depth
            raw = {k: a.get_data() for k, a in group.items()}
            if all(isinstance(v, np.ndarray) and v.shape[:2] == (480, 640) for v in raw.values()):
                # Copy native contiguous RGBA here. Strip alpha in the JPEG worker.
                pics = {
                    k: v.copy() if self.mode == "rgb" else v.reshape(480, 640).copy() for k, v in raw.items()
                }
                bridge.raw.put_nowait((self.mode, pics))
            return
        image, stream = {}, {}
        for name in self.products:
            rgb, depth = self.rgb[name].get_data(), self.depth[name].get_data()
            if not all(isinstance(a, np.ndarray) and a.shape[:2] == (480, 640) for a in (rgb, depth)):
                self.latest = {}
                self.calibration = {}
                return
            # Copy the native buffer before RTX reuses it. The JPEG worker
            # handles RGBA. Dataset and pixel clients retain RGB-D views.
            color = rgb.copy()
            image[name + "_rgb"] = color[..., :3]
            image[name + "_depth"] = depth.reshape(480, 640).copy()
            stream[name] = color if self.mode == "rgb" else image[name + "_depth"]
        self.latest = image
        for name, annot in self.params.items():
            data = annot.get_data()
            if not data or "cameraViewTransform" not in data:
                self.calibration.pop(name, None)
                continue
            mat = np.asarray(data["cameraViewTransform"]).reshape(4, 4)
            if name == "head":
                fx, fy, cx, cy = (self.intr[k] for k in ("fx", "fy", "cx", "cy"))
            else:
                proj = np.asarray(data["cameraProjection"]).reshape(4, 4)
                fx, fy, cx, cy = abs(proj[0, 0]) * 320, abs(proj[1, 1]) * 240, 319.5, 239.5
            self.calibration[name] = np.linalg.inv(mat), fx, fy, cx, cy
        self.sequence += 1
        if not bridge.raw.full():
            bridge.raw.put_nowait((self.mode, stream))

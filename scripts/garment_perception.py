"""Decoupled garment state estimation for unfolding, flattening, and alignment.

Provides a unified observation schema consumed by manipulation primitives:
- ``SimTeacherPerception``: privileged top-surface mesh landmark estimator for
  reliable scripted expert demonstrations (Teacher / dataset collection).
- ``RgbdVisionPerception``: camera-only RGB-D estimator stub/baseline using the
  calibrated head camera, ready to swap in a learned keypoint or VLA model.
"""

import math

import numpy as np


class GarmentPerception:
    """Base interface returning a normalized garment observation dictionary."""

    source = "base"

    def observe(self, **kwargs):
        raise NotImplementedError


def _pick_surface_anchor(points, indices, table_z):
    """Return a graspable point and representative vertex id on a landmark group."""
    pts = points[indices]
    # Prefer vertices exposed near the top of the local pile rather than buried underneath.
    top_z = float(pts[:, 2].max())
    exposed = pts[:, 2] >= top_z - 0.006
    pool = indices[exposed] if np.any(exposed) else indices
    med = np.median(points[pool], axis=0)
    pick = int(pool[int(np.argmin(np.linalg.norm(points[pool] - med, axis=1)))])
    p = points[pick].copy()
    p[2] = max(float(p[2]), table_z + 0.001)
    return p, pick


def _flat_checks(area_ratio, yaw_rad, peak_mm, cuff_inward_sides, center_xy):
    return {
        "spread": bool(area_ratio >= 0.82 and peak_mm <= 22.0),
        "aligned": abs(math.degrees(yaw_rad)) <= 12.0,
        "centered": bool(0.59 <= center_xy[0] <= 0.79 and abs(center_xy[1]) <= 0.075),
        "sleeves_open": not cuff_inward_sides,
    }


class SimTeacherPerception(GarmentPerception):
    """Simulation Teacher estimator backed by the deformable T-shirt mesh."""

    source = "sim_teacher"

    def __init__(self, cloth, table_z=0.75):
        self.cloth = cloth
        self.table_z = float(table_z)
        init = cloth.initial
        self.torso_ids = np.flatnonzero(abs(init[:, 1]) <= 0.109)
        self.cuff_left_ids = np.flatnonzero(init[:, 1] > 0.163)
        self.cuff_right_ids = np.flatnonzero(init[:, 1] < -0.163)
        # Top-outer sleeve corners (FlingBot wide-span grasp right on outer cuff rim -> zero flap curl).
        self.top_cuff_left_ids = np.flatnonzero((init[:, 0] >= 0.785) & (init[:, 1] >= 0.166))
        self.top_cuff_right_ids = np.flatnonzero((init[:, 0] >= 0.785) & (init[:, 1] <= -0.166))
        self.collar_ids = np.flatnonzero((init[:, 0] >= 0.790) & (np.abs(init[:, 1]) <= 0.036))
        # Outer-shoulder and outer-hem grasp patches so opposing stretches tension ~95% of the torso.
        self.shoulder_grasp_left = np.flatnonzero(
            (init[:, 0] >= 0.812) & (init[:, 1] >= 0.068) & (init[:, 1] <= 0.108)
        )
        self.shoulder_grasp_right = np.flatnonzero(
            (init[:, 0] >= 0.812) & (init[:, 1] <= -0.068) & (init[:, 1] >= -0.108)
        )
        self.hem_grasp_left = np.flatnonzero(
            (init[:, 0] <= 0.538) & (init[:, 1] >= 0.082) & (init[:, 1] <= 0.109)
        )
        self.hem_grasp_right = np.flatnonzero(
            (init[:, 0] <= 0.538) & (init[:, 1] <= -0.082) & (init[:, 1] >= -0.109)
        )
        self.side_left_ids = np.flatnonzero(
            (init[:, 0] >= 0.610) & (init[:, 0] <= 0.665) & (init[:, 1] >= 0.082) & (init[:, 1] <= 0.109)
        )
        self.side_right_ids = np.flatnonzero(
            (init[:, 0] >= 0.610) & (init[:, 0] <= 0.665) & (init[:, 1] <= -0.082) & (init[:, 1] >= -0.109)
        )
        # Rest-frame canonical reference offsets relative to torso centre.
        torso_center0 = init[self.torso_ids, :2].mean(axis=0)
        self.rest_torso_center = torso_center0
        self.rest_cuff_left_offset = init[self.cuff_left_ids, :2].mean(axis=0) - torso_center0
        self.rest_cuff_right_offset = init[self.cuff_right_ids, :2].mean(axis=0) - torso_center0
        self.rest_hem_left_offset = init[self.hem_grasp_left, :2].mean(axis=0) - torso_center0
        self.rest_hem_right_offset = init[self.hem_grasp_right, :2].mean(axis=0) - torso_center0

    def observe(self, points=None, metrics=None):
        cloth = self.cloth
        p = cloth.points() if points is None else points
        m = cloth.metrics(points=p) if metrics is None else metrics

        # Compute area-weighted mean triangle normal Z across the torso to detect upside-down flips.
        tris = p[cloth.faces]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        nz = float(cross[:, 2].sum())
        norm_sum = float(np.linalg.norm(cross, axis=1).sum()) + 1e-9
        face_up_score = nz / norm_sum
        face_up = face_up_score >= -0.10

        sh_l, sh_l_id = _pick_surface_anchor(p, self.shoulder_grasp_left, self.table_z)
        sh_r, sh_r_id = _pick_surface_anchor(p, self.shoulder_grasp_right, self.table_z)
        hem_l, hem_l_id = _pick_surface_anchor(p, self.hem_grasp_left, self.table_z)
        hem_r, hem_r_id = _pick_surface_anchor(p, self.hem_grasp_right, self.table_z)
        cuff_l, cuff_l_id = _pick_surface_anchor(p, self.cuff_left_ids, self.table_z)
        cuff_r, cuff_r_id = _pick_surface_anchor(p, self.cuff_right_ids, self.table_z)
        top_cuff_l, top_cuff_l_id = _pick_surface_anchor(p, self.top_cuff_left_ids, self.table_z)
        top_cuff_r, top_cuff_r_id = _pick_surface_anchor(p, self.top_cuff_right_ids, self.table_z)
        collar, collar_id = _pick_surface_anchor(p, self.collar_ids, self.table_z)
        side_l, side_l_id = _pick_surface_anchor(p, self.side_left_ids, self.table_z)
        side_r, side_r_id = _pick_surface_anchor(p, self.side_right_ids, self.table_z)

        sh_mid = 0.5 * (sh_l[:2] + sh_r[:2])
        hem_mid = 0.5 * (hem_l[:2] + hem_r[:2])
        forward = sh_mid - hem_mid
        if np.linalg.norm(forward) < 0.03:
            # Degenerate folded/crumpled case: fall back to shoulder left-to-right perpendicular.
            lr = sh_l[:2] - sh_r[:2]
            forward = np.array([lr[1], -lr[0]]) if np.linalg.norm(lr) > 0.02 else np.array([1.0, 0.0])
        yaw_rad = float(math.atan2(forward[1], forward[0]))

        torso_pts = p[self.torso_ids]
        center_xy = np.median(torso_pts[:, :2], axis=0)
        c, s = math.cos(-yaw_rad), math.sin(-yaw_rad)
        rot_inv = np.array([[c, -s], [s, c]])

        # Detect cuffs folded inward / tucked under relative to the local torso frame.
        cuff_inward = []
        cuff_local_l = rot_inv @ (cuff_l[:2] - center_xy)
        cuff_local_r = rot_inv @ (cuff_r[:2] - center_xy)
        # A flipped shirt exchanges the material IDs of the two cuffs.
        # Test the *physical sides* in torso coordinates, keeping the
        # landmark/vertex correspondence for grasp planning.
        if not face_up:
            cuff_local_l, cuff_local_r = cuff_local_r, cuff_local_l
            cuff_l, cuff_r = cuff_r, cuff_l
            cuff_l_id, cuff_r_id = cuff_r_id, cuff_l_id
            sh_l, sh_r, sh_l_id, sh_r_id = sh_r, sh_l, sh_r_id, sh_l_id
            hem_l, hem_r, hem_l_id, hem_r_id = hem_r, hem_l, hem_r_id, hem_l_id
            top_cuff_l, top_cuff_r = top_cuff_r, top_cuff_l
            top_cuff_l_id, top_cuff_r_id = top_cuff_r_id, top_cuff_l_id
            side_l, side_r, side_l_id, side_r_id = side_r, side_l, side_r_id, side_l_id
        if cuff_local_l[1] < 0.145 or (cuff_l[2] - self.table_z) > 0.022:
            cuff_inward.append("left")
        if cuff_local_r[1] > -0.145 or (cuff_r[2] - self.table_z) > 0.022:
            cuff_inward.append("right")

        hem_tucked = []
        hem_local_l = rot_inv @ (hem_l[:2] - center_xy)
        hem_local_r = rot_inv @ (hem_r[:2] - center_xy)
        if hem_local_l[0] > -0.125 or (hem_l[2] - self.table_z) > 0.011:
            hem_tucked.append("left")
        if hem_local_r[0] > -0.125 or (hem_r[2] - self.table_z) > 0.011:
            hem_tucked.append("right")

        peak_idx = int(p[:, 2].argmax())
        peak_xyz = p[peak_idx]
        peak_mm = float((peak_xyz[2] - self.table_z) * 1000.0)
        area_ratio = float(m["area_ratio"])
        on_table = bool(m["on_table"])
        flat_checks = _flat_checks(area_ratio, yaw_rad, peak_mm, cuff_inward, center_xy)
        canonical = on_table and all(flat_checks.values())

        # Estimate whether each landmark is exposed near the top of the local pile.
        def exposed(pt):
            near = np.linalg.norm(p[:, :2] - pt[:2], axis=1) < 0.025
            return bool(not np.any(near) or pt[2] >= float(p[near, 2].max()) - 0.008)

        return {
            "source": self.source,
            "area_ratio": area_ratio,
            "on_table": on_table,
            "center_xy": center_xy.tolist(),
            "yaw_rad": yaw_rad,
            "yaw_deg": math.degrees(yaw_rad),
            "face_up": face_up,
            "face_up_score": round(face_up_score, 3),
            "peak_mm": peak_mm,
            "peak_xyz": peak_xyz.tolist(),
            "peak_vertex": peak_idx,
            "canonical": canonical,
            "flat_checks": flat_checks,
            "edge_clearance_mm": round(float(p[:, 0].min() - 0.5) * 1000, 2),
            "shoulders_exposed": exposed(sh_l) and exposed(sh_r),
            "shoulder_span_m": float(np.linalg.norm(sh_l[:2] - sh_r[:2])),
            "cuff_inward_sides": cuff_inward,
            "hem_tucked_sides": hem_tucked,
            "landmarks": {
                "shoulder_left": {"xyz": sh_l.tolist(), "vertex": sh_l_id},
                "shoulder_right": {"xyz": sh_r.tolist(), "vertex": sh_r_id},
                "hem_left": {"xyz": hem_l.tolist(), "vertex": hem_l_id},
                "hem_right": {"xyz": hem_r.tolist(), "vertex": hem_r_id},
                "cuff_left": {"xyz": cuff_l.tolist(), "vertex": cuff_l_id},
                "cuff_right": {"xyz": cuff_r.tolist(), "vertex": cuff_r_id},
                "top_cuff_left": {"xyz": top_cuff_l.tolist(), "vertex": top_cuff_l_id},
                "top_cuff_right": {"xyz": top_cuff_r.tolist(), "vertex": top_cuff_r_id},
                "collar": {"xyz": collar.tolist(), "vertex": collar_id},
                "side_left": {"xyz": side_l.tolist(), "vertex": side_l_id},
                "side_right": {"xyz": side_r.tolist(), "vertex": side_r_id},
            },
        }


class RgbdVisionPerception(GarmentPerception):
    """Camera-only RGB-D garment perception baseline (head camera).

    Segments the teal cotton shirt on the light folding mat via colour + depth,
    back-projects foreground pixels into the REP-103 table frame, and estimates
    centroid, highest pile peak, and principal axis. This diagnostic does
    not provide the mesh vertex identifiers used by the motion controller.
    """

    source = "rgbd_vision"

    def __init__(self, views, table_z=0.75, area0=0.081):
        self.views = views
        self.table_z = float(table_z)
        self.area0 = float(area0)

    def observe(self, **kwargs):
        latest = self.views.latest
        if "head_rgb" not in latest or "head_depth" not in latest or "head" not in self.views.calibration:
            raise ValueError("Head RGB-D frame or calibration unavailable")
        rgb = latest["head_rgb"].astype(np.float32)
        depth = latest["head_depth"]
        # Teal cotton shirt mask: blue/green significantly stronger than red.
        mask = (
            (rgb[..., 2] > rgb[..., 0] + 18)
            & (rgb[..., 1] > rgb[..., 0] + 12)
            & np.isfinite(depth)
            & (depth > 0.25)
            & (depth < 1.5)
        )
        ys, xs = np.nonzero(mask)
        if len(xs) < 80:
            raise ValueError("Garment not visible in head camera")
        # Subsample for fast back-projection through the calibrated pinhole model.
        step = max(1, len(xs) // 800)
        pts = np.array([self.views.pixel("head", int(u), int(v)) for u, v in zip(xs[::step], ys[::step])])
        pts = pts[(pts[:, 2] >= self.table_z - 0.01) & (pts[:, 2] <= self.table_z + 0.35)]
        if len(pts) < 30:
            raise ValueError("Insufficient valid garment depth samples")
        center_xy = np.median(pts[:, :2], axis=0)
        peak_xyz = pts[int(pts[:, 2].argmax())]
        centered = pts[:, :2] - center_xy
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, int(np.argmax(eigvals))]
        if major[0] < 0:
            major = -major
        yaw_rad = float(math.atan2(major[1], major[0]))
        span = np.ptp(pts[:, :2], axis=0)
        area_est = float(span[0] * span[1] * 0.72)
        area_ratio = min(1.05, area_est / max(self.area0, 1e-6))
        peak_mm = float((peak_xyz[2] - self.table_z) * 1000.0)
        # Approximate shoulder/hem endpoints along major/minor axes.
        minor = np.array([-major[1], major[0]])
        sh_l = np.array([*(center_xy + 0.14 * major + 0.09 * minor), self.table_z + 0.004])
        sh_r = np.array([*(center_xy + 0.14 * major - 0.09 * minor), self.table_z + 0.004])
        hem_l = np.array([*(center_xy - 0.14 * major + 0.09 * minor), self.table_z + 0.004])
        hem_r = np.array([*(center_xy - 0.14 * major - 0.09 * minor), self.table_z + 0.004])
        cuff_l = np.array([*(center_xy + 0.09 * major + 0.17 * minor), self.table_z + 0.004])
        cuff_r = np.array([*(center_xy + 0.09 * major - 0.17 * minor), self.table_z + 0.004])
        side_l = np.array([*(center_xy + 0.09 * minor), self.table_z + 0.004])
        side_r = np.array([*(center_xy - 0.09 * minor), self.table_z + 0.004])
        on_table = bool(0.50 <= center_xy[0] <= 1.15 and abs(center_xy[1]) <= 0.50)
        flat_checks = _flat_checks(area_ratio, yaw_rad, peak_mm, [], center_xy)
        canonical = bool(on_table and all(flat_checks.values()))
        return {
            "source": self.source,
            "area_ratio": area_ratio,
            "on_table": on_table,
            "center_xy": center_xy.tolist(),
            "yaw_rad": yaw_rad,
            "yaw_deg": math.degrees(yaw_rad),
            "face_up": True,
            "face_up_score": 1.0,
            "peak_mm": peak_mm,
            "peak_xyz": peak_xyz.tolist(),
            "peak_vertex": None,
            "canonical": canonical,
            "flat_checks": flat_checks,
            "edge_clearance_mm": round(float(pts[:, 0].min() - 0.5) * 1000, 2),
            "shoulders_exposed": True,
            "shoulder_span_m": float(np.linalg.norm(sh_l[:2] - sh_r[:2])),
            "cuff_inward_sides": [],
            "hem_tucked_sides": [],
            "landmarks": {
                "shoulder_left": {"xyz": sh_l.tolist(), "vertex": None},
                "shoulder_right": {"xyz": sh_r.tolist(), "vertex": None},
                "hem_left": {"xyz": hem_l.tolist(), "vertex": None},
                "hem_right": {"xyz": hem_r.tolist(), "vertex": None},
                "cuff_left": {"xyz": cuff_l.tolist(), "vertex": None},
                "cuff_right": {"xyz": cuff_r.tolist(), "vertex": None},
                "top_cuff_left": {"xyz": (cuff_l + np.array([0.02, 0.0, 0.0])).tolist(), "vertex": None},
                "top_cuff_right": {"xyz": (cuff_r + np.array([0.02, 0.0, 0.0])).tolist(), "vertex": None},
                "collar": {"xyz": np.array([*(center_xy + 0.12 * major), self.table_z + 0.004]).tolist(), "vertex": None},
                "side_left": {"xyz": side_l.tolist(), "vertex": None},
                "side_right": {"xyz": side_r.tolist(), "vertex": None},
            },
        }

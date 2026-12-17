"""Evaluate measured simulation state at the telemetry sampling instant."""

import numpy as np


def shirt_checks(cloth, table_z):
    """Shared by the motion planner and the final, timed acceptance test."""
    return {
        "outline": 0.37 <= cloth["area_ratio"] <= 0.49,
        "sleeves": cloth["cuff_offset_mm"] <= 90,
        "hem": cloth["hem_skew_mm"] <= 14,
        "flat": (cloth["max_z"] - table_z) * 1000 <= 20 and cloth["height_p95_mm"] <= 12,
    }


class Judge:
    def __init__(self):
        self.label = None
        self.since = 0.0
        self.quarter_requested = False
        self.shirt_requested = False
        self.unfold_requested = False

    def evaluate(self, now, cloth, q, tcp, props, velocity, cfg, bucket_rotation, obs=None):
        top = cfg["work_table"]["top_z_m"]
        label = None
        if cloth:
            r = cloth["area_ratio"]
            clear = bool(np.all(q[:, 6] - q[:, 7] >= 0.045) and np.all(tcp[:, 2] >= top + 0.08))
            if self.unfold_requested and obs is not None:
                height = (cloth["max_z"] - top) * 1000
                cx, cy = obs["center_xy"]
                unfold_checks = {
                    "spread": r >= 0.82 and height <= 22,
                    "aligned": abs(obs["yaw_deg"]) <= 12.0,
                    "centered": 0.59 <= cx <= 0.79 and abs(cy) <= 0.075,
                    "sleeves_open": not obs["cuff_inward_sides"],
                }
                metrics = {
                    "area_ratio": r,
                    "on_table": cloth["on_table"],
                    "retracted": clear,
                    "unfold_checks": unfold_checks,
                    "peak_height_mm": height,
                }
                label = "unfolded" if cloth["on_table"] and clear and all(unfold_checks.values()) else None
                progress = min(1.0, max(0.0, r / 0.92))
                if not label:
                    progress = min(progress, 0.95)
            else:
                if cloth["on_table"] and clear:
                    label = "quarter" if r <= 0.38 else "half" if r <= 0.62 else None
                metrics = {"area_ratio": r, "on_table": cloth["on_table"], "retracted": clear}
                progress = min(1.0, max(0.0, (1 - r) / (0.62 if self.quarter_requested else 0.38)))
                shirt_mode = (
                    self.shirt_requested or (cfg.get("cloth_asset") == "tshirt_flat" and label is not None)
                ) and not self.quarter_requested
                if shirt_mode:
                    height = (cloth["max_z"] - top) * 1000
                    # A bunched shirt can project to a smaller area than a neat half fold.
                    quality = shirt_checks(cloth, top)
                    metrics.update(
                        shirt_checks=quality,
                        peak_height_mm=height,
                        hem_skew_mm=cloth["hem_skew_mm"],
                        height_p95_mm=cloth["height_p95_mm"],
                    )
                    label = "half" if label and all(quality.values()) else None
                    if not label:
                        progress = min(progress, 0.95)
        else:
            bucket = cfg["props"]["green_bucket"]
            inside = []
            for i, name in enumerate(("RedCube", "TestBall")):
                delta = bucket_rotation.inv().apply(props[i] - props[2])
                if (
                    np.linalg.norm(delta[:2]) < bucket["outer_radius_m"] - bucket["wall_thickness_m"]
                    and bucket["wall_thickness_m"] <= delta[2] <= bucket["height_m"]
                    and np.linalg.norm(velocity[i]) < 0.015
                ):
                    inside.append(name)
            label = inside[0] if inside else None
            metrics = {"in_bucket": inside}
            progress = float(bool(inside))
        if label != self.label:
            self.label, self.since = label, now
        hold_s = 0.75 if self.unfold_requested else (1.25 if self.shirt_requested else 0.5)
        return dict(
            task_progress=progress,
            task_success=bool(
                label
                and (not self.quarter_requested or label == "quarter")
                and now - self.since >= hold_s
            ),
            result=label,
            **metrics,
        )

"""Evaluate measured simulation state at the telemetry sampling instant."""

import numpy as np


class Judge:
    def __init__(self):
        self.label = None
        self.since = 0.0
        self.quarter_requested = False

    def evaluate(self, now, cloth, q, tcp, props, velocity, cfg, bucket_rotation):
        top = cfg["work_table"]["top_z_m"]
        label = None
        if cloth:
            r = cloth["area_ratio"]
            clear = bool(np.all(q[:, 6] - q[:, 7] >= 0.045) and np.all(tcp[:, 2] >= top + 0.08))
            if cloth["on_table"] and clear:
                label = "quarter" if r <= 0.38 else "half" if r <= 0.62 else None
            metrics = {"area_ratio": r, "on_table": cloth["on_table"], "retracted": clear}
            progress = min(1.0, max(0.0, (1 - r) / (0.62 if self.quarter_requested else 0.38)))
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
        return dict(
            task_progress=progress,
            task_success=bool(
                label and (not self.quarter_requested or label == "quarter") and now - self.since >= 0.5
            ),
            result=label,
            **metrics,
        )

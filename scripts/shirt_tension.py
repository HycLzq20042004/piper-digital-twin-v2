"""Geometry feedback for a simultaneous two-wrist hem turn. SI units."""

import numpy as np


def fold_geometry(cloth, p, starts, table):
    """Reflect the rim about one transverse crease fitted in the shirt frame.

    A curl at a single tip should not rotate the whole fold. Blend the
    shoulder/hem bisector with the live mid-body row, then register the
    final two grips on a common axis in the table frame.
    """
    rest = cloth.initial
    hem_x = float(np.median(p[cloth.hem, 0]))
    back = np.mean([p[ids, :2].mean(axis=0) for ids in cloth.shoulders], axis=0)
    middle = p[(abs(rest[:, 0] - 0.680) < 0.012) & (abs(rest[:, 1]) < 0.085)]
    row = float(np.median(middle[:, 0]))
    crease = (back[0] + hem_x) / 2
    crease += np.clip(0.5 * (row - crease), -0.004, 0.004)
    reflected = 2 * crease - hem_x
    # Two layers round the crease before touching the shoulder. Include
    # the wrist-to-rim offset, but don't drive a short panel past its reach.
    x = np.clip(reflected + np.clip(starts[:, 0].mean() - hem_x, -0.004, 0.008), 0.78, 0.86)
    travel = np.clip(x - starts[:, 0].mean(), 0.298, 0.318)
    landing = min(starts[:, 0].mean() + travel, 0.86)
    ridge = np.percentile(middle[:, 2], 90) - table
    # A nearly half-span apex leaves less slack at mid-turn. Retain the
    # clearance reduction for ridges and cap the height in the IK workspace.
    lift = np.clip(travel * 0.49 - np.clip(ridge - 0.004, 0, 0.009), 0.131, 0.148)
    return float(landing), float(lift), float(crease)


def arc_samples(count):
    """Shared phase for a quadratic Bézier, easing at both ends.

    Arc-length spacing keeps the middle of the two synchronized strokes
    within reach of the PD controller. Blend minimum jerk with uniform
    progress because each waypoint already incurs a short settling time.
    """
    u = np.linspace(0, 1, 129)
    ds = np.hypot(np.diff(u), np.diff(1.84 * u * (1 - u)))
    length = np.r_[0.0, np.cumsum(ds)]
    time = np.linspace(0, 1, count + 1)[1:]
    eased = time**3 * (10 - 15 * time + 6 * time**2)
    return np.interp(0.62 * time + 0.38 * eased, length / length[-1], u)


class HemControl:
    """Use material distances as strain proxies, without prescribing node poses."""

    def __init__(self, motion, sides):
        self.motion = motion
        c = motion.c
        self.cloth = c.cloth
        self.heavy = self.cloth.fabric["name"] == "heavy"
        self.table = c.config["work_table"]["top_z_m"]
        self.sides = sides
        self.ids = [motion.held_anchor[i] for i in range(2)]
        rest = self.cloth.initial
        self.width = float(abs(np.diff(rest[self.ids, 1])[0]))
        if self.width < 0.135:
            raise ValueError("下摆两抓点距离不足，请重新展开")
        # Each material strip runs from a held point towards the fold
        # line. The arclength distinguishes stretching from mere rotation.
        self.strips = []
        for anchor in self.ids:
            x, y = rest[anchor, :2]
            path = np.column_stack((np.linspace(x, 0.68, 17), np.full(17, y)))
            self.strips.append(np.argmin(np.linalg.norm(rest[:, None, :2] - path, axis=2), axis=0))
        self.lengths = self.length(rest)
        # Track the span of the turned panel across its whole width.
        # Local lift at a single point need not indicate a trapped fold.
        self.ribbons = []
        for y in np.linspace(-0.09, 0.09, 5):
            path = np.column_stack((np.linspace(0.524, 0.686, 19), np.full(19, y)))
            self.ribbons.append(np.argmin(np.linalg.norm(rest[:, None, :2] - path, axis=2), axis=0))
        self.spread = 0.0
        self.lead = 0.0
        self.draw = 0.0
        self.in_air = 0.0
        self.origin = None
        self.log = motion.fold_control
        self.log["grip_inset_mm"] = np.round((rest[self.ids, 0] - rest[:, 0].min()) * 1000, 1).tolist()
        self.log["rest_span_mm"] = round(self.width * 1000, 1)
        self.log["samples"] = []
        self.middle_ids = self.cloth.hem[abs(rest[self.cloth.hem, 1]) < 0.024]
        self.last_sag = None
        self.sag_still = 0
        self.extra_span = 0.0
        self.seat_lead = 0.0

    def length(self, p):
        return np.linalg.norm(np.diff(p[self.strips], axis=1), axis=2).sum(axis=1)

    def read(self, label=None):
        p = self.cloth.points()
        ends = np.array([np.median(p[ids], axis=0) for ids in self.sides])
        grips = p[self.ids]
        strain = self.length(p) / self.lengths - 1
        width = float(grips[0, 1] - grips[1, 1])
        if label:
            sample = {
                "phase": label, "step": self.motion.c.steps,
                "span_mm": round(width * 1000, 2),
                "strain_pct": np.round(100 * strain.astype(float), 2).tolist(),
                "lead_mm": round(float(ends[0, 0] - ends[1, 0]) * 1000, 2),
                "height_mm": np.round(1000 * (grips[:, 2].astype(float) - self.table), 1).tolist(),
                "peak_mm": round(float(p[:, 2].max() - self.table) * 1000, 2),
            }
            if label == "unclamp":
                self.origin = ends
            elif self.origin is not None:
                shift = (ends - self.origin) * 1000
                # Separate a normal drop onto the stack from in-plane slip.
                # Maxima are independent, possibly on different sides.
                recoil = {
                    "recoil_mm": round(float(np.linalg.norm(shift, axis=1).max()), 2),
                    "slip_mm": round(float(np.linalg.norm(shift[:, :2], axis=1).max()), 2),
                    "vertical_mm": round(float(np.max(abs(shift[:, 2]))), 2),
                }
                sample.update(recoil)
                self.log.update(recoil)
            self.log["samples"].append(sample)
        # A sagging midpoint follows the hem upward as the wrists open.
        # Stop adding width once that response saturates.
        self.sag = float(grips[:, 2].mean() - np.median(p[self.middle_ids, 2]))
        return ends, grips, width, strain

    def guide(self, t, label=None):
        """Small bilateral corrections while airborne, fading out before contact."""
        ends, _, span, strain = self.read(label)
        error = self.width - span
        # Avoid pulling a highly loaded panel any tighter. Limit changes
        # per waypoint as well as total travel, including on a missed row.
        target = np.clip(0.35 * error, -0.005, 0.006)
        if strain.max() > 0.035:
            target = min(target, 0.0)
        self.spread += np.clip(target - self.spread, -0.0015, 0.0015)
        if 0.1 < t < 0.68:
            if self.last_sag is not None:
                self.sag_still = self.sag_still + 1 if abs(self.sag - self.last_sag) < 0.0015 else 0
            self.last_sag = self.sag
            if self.sag_still < 2 and self.sag > 0.012 and strain.max() < 0.02 and error > -0.006:
                self.extra_span = min(0.004, self.extra_span + 0.001)
            self.log["mid_sag_mm"] = round(self.sag * 1000, 1)
            self.log["spread_mm"] = round(self.extra_span * 1000, 1)
        if t >= 0.48:
            # Account for a persistent offset between the two grasp rows.
            # Remove the accumulated lead before the descending cloth
            # touches the sleeves, instead of dragging one seated corner.
            delta = np.clip(0.18 * (ends[0, 0] - ends[1, 0]), -0.0015, 0.0015)
            self.lead = float(np.clip(self.lead + delta, -0.006, 0.006))
        if t > 0.72:
            # A slack underside can stop at the fold line and buckle.
            # Take up slack in the air, limiting extra travel on the way down.
            limit = 0.005 * np.clip((t - 0.72) / 0.20, 0, 1)
            if strain.max() > 0.012:
                limit = 0.0
            if self.heavy:
                # Feed the panel over the hinge while there is still air
                # below it. Ease the extra reach out during the last drop.
                limit = min(limit, 0.002) + 0.006 * np.sin(np.pi * (t - 0.72) / 0.28)
                limit *= np.clip(1 - strain.max() / 0.015, 0, 1)
            self.draw += np.clip(limit - self.draw, -0.0015, 0.0015)
        width = self.spread + self.extra_span * np.clip((0.90 - t) / 0.22, 0, 1)
        dx = self.draw + self.in_air
        return np.array([[dx - self.lead, width], [dx + self.lead, -width]])

    def panel_slack(self, p):
        lines = p[self.ribbons]
        arc = np.linalg.norm(np.diff(lines, axis=1), axis=2).sum(axis=1)
        chord = np.linalg.norm(lines[:, 0] - lines[:, -1], axis=1)
        return float(np.median(arc - chord))

    def approach(self, xy, z):
        """Compensate slack while the free panel can slide over the fold."""
        p = self.cloth.points()
        slack = self.panel_slack(p)
        self.log["air_slack_mm"] = round(slack * 1000, 1)
        reach = max(0.0, slack - (0.012 if self.heavy else 0.019))
        advance = min(0.010, 0.55 * reach, 0.869 - xy[:, 0].max())
        if advance > 0.002 and (self.length(p) / self.lengths).max() < 1.018:
            self.in_air = advance
            self.log["air_draw_mm"] = round(float(advance * 1000), 1)
            yield xy + [advance, 0], z

    def take_up(self, xy, z):
        """Remove a broad pocket while the two grips can still tension it."""
        p = self.cloth.points()
        slack = self.panel_slack(p)
        self.log["slack_mm"] = round(slack * 1000, 1)
        # A turn consumes some length even on a smooth garment. Only
        # compensate excess common slack and stop at the shoulder reach.
        budget = min(0.014 - self.in_air, 0.870 - xy[:, 0].max())
        # A stalled fold can stand nearly upright even though the
        # strips of the *top* panel already run straight. Include
        # the rise at the hinge, leaving a flat or isolated tip alone.
        hinge = p[abs(self.cloth.initial[:, 0] - 0.686) <= 0.014, 2]
        ridge = float(np.percentile(hinge, 90) - self.table)
        self.log["hinge_mm"] = round(1000 * ridge, 1)
        draw = min(budget, max(0.75 * (slack - 0.016), 0.8 * (ridge - 0.016)))
        if self.heavy and ridge > 0.016 and budget > 0.003 and (self.length(p) / self.lengths).max() < 1.012:
            # Free both corners from the underlayer before tensioning a
            # stalled fold. Limit the height and preserve reach for retreat.
            lift = min(0.016, ridge - 0.009)
            yield xy, z + lift
            self.log["float_mm"] = round(lift * 1000, 1)
            p = self.cloth.points()
            draw = min(budget, max(draw, min(0.008, ridge - 0.012)))
            if (self.length(p) / self.lengths).max() > 1.016:
                yield xy, z
                return
        if draw < 0.003 or (self.length(p) / self.lengths).max() > 1.016:
            return
        origin = xy.copy()
        for fraction in (0.5, 1.0):
            xy = origin + [fraction * draw, 0.0]
            yield xy, z + (0.012 if "float_mm" in self.log else 0.004) * (1 - fraction)
            p = self.cloth.points()
            if (self.length(p) / self.lengths).max() > 1.016:
                break
        self.log["draw_mm"] = round(float(xy[0, 0] - origin[0, 0]) * 1000, 1)

    def seat(self, xy, z, unload):
        """Square the rim, then let excess transverse strain relax in place."""
        ends, grips, span, strain = self.read("seat" if not unload else "unload")
        skew = np.clip(0.32 * (ends[0, 0] - ends[1, 0]), -0.004, 0.004)
        if self.heavy:
            if not unload:
                self.seat_lead = skew
            elif skew * self.seat_lead < 0:
                # Do not reverse an already completed correction on release.
                skew = 0.0
        pull = np.clip((self.width - span) * 0.35, -0.003, 0.003)
        if unload:
            pull = min(pull, 0.0)
        xy = xy + np.array([[-skew, pull], [skew, -pull]])
        xy[:, 0] += np.clip(0.001 - 0.06 * np.maximum(strain, 0), -0.002, 0.001)
        if self.heavy and unload:
            # Avoid one last forward tug at release. Convert excess length
            # to millimetres of wrist back-off, bounded to protect alignment.
            relief = np.clip(self.lengths * np.maximum(strain, 0) + 0.001, 0, 0.004)
            xy[:, 0] -= relief
            self.log["relief_mm"] = np.round(relief.astype(float) * 1000, 2).tolist()
        # Leave workspace for lifting with the same wrist pitch at
        # the far end of the mat. Shift both wrists equally to keep yaw.
        xy[:, 0] -= max(0.0, xy[:, 0].max() - 0.871)
        # Set down above the existing layers. Never push down to zero height.
        z = z + np.clip(self.table + 0.007 - grips[:, 2], -0.004, 0.002)
        return xy, np.clip(z, self.table + 0.030, self.table + 0.042)

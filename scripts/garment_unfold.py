"""Feedback-based T-shirt spreading with two simulated grippers.

Try a hem draw first when both shoulders stayed on the mat. For a compact
pile, lift by the cuffs, swing and lay the torso down, then remeasure the
material before choosing shoulder tension, corner pulls or local smoothing.
All targets after the initial drop are gripper motions. Inspired by bimanual
fling and pin-and-place methods from FlingBot and Cloth Funnels.
"""

import math

import numpy as np


def _clamp_arm_xy(xy, arm_idx):
    x = float(np.clip(xy[0], 0.512, 0.880))
    if arm_idx == 0:
        y = float(np.clip(xy[1], -0.055, 0.295))
    else:
        y = float(np.clip(xy[1], -0.295, 0.055))
    return np.array([x, y], dtype=float)


def _assign_arms_by_y(lm_a, lm_b):
    """Assign two 3D landmarks to (left_arm +Y, right_arm -Y) without crossing wrists."""
    pa = np.asarray(lm_a["xyz"], dtype=float)
    pb = np.asarray(lm_b["xyz"], dtype=float)
    if pa[1] >= pb[1]:
        return (pa, lm_a.get("vertex"), lm_a), (pb, lm_b.get("vertex"), lm_b)
    return (pb, lm_b.get("vertex"), lm_b), (pa, lm_a.get("vertex"), lm_a)


def rolled_corners(cloth, pts, table):
    """Look for a shortened *and* curled outer seam, even on a wide outline."""
    result = []
    for ids in (cloth.hem_left, cloth.hem_right):
        row = pts[ids]
        length = float(np.ptp(cloth.initial[ids, 1]))
        chord = float(np.linalg.norm(row[np.argmax(cloth.initial[ids, 1]), :2]
                                     - row[np.argmin(cloth.initial[ids, 1]), :2]))
        # A straight but rotated hem keeps its chord. The height test also
        # catches a standing lip that has not doubled all the way under.
        result.append(bool(length - chord > 0.006 and (
            np.ptp(row[:, 0]) > 0.007 or row[:, 2].max() > table + 0.006
        )))
    return result


def unfold_path(motion, perception, *, regrasp=False):
    """Yield closed-loop Cartesian waypoints to unfold, flatten, and square a crumpled T-shirt."""
    table_z = float(motion.c.config["work_table"]["top_z_m"])
    ready_xyz = np.asarray(motion.c.ready_xyz, dtype=float)
    cloth = motion.c.cloth
    init = cloth.initial
    gathered = motion.name == "auto_gather_and_fold"

    def move_both(label, xy, z, width=None, dwell=0.075):
        return label, np.column_stack((xy, np.broadcast_to(z, (2,)))), width, dwell

    def withdraw_pair(xy, seat_z):
        """Open at the seat. Keep the gap narrow until the pads clear the fabric."""
        yield move_both("release", xy, seat_z, 0.018, 0.08)
        yield move_both("retreat", xy, seat_z + 0.016, 0.010, 0.06)
        yield move_both("retreat", xy, table_z + 0.060, 0.032, 0.08)
        yield move_both("retreat", xy, 0.88, 0.07, 0.14)
        if not gathered:
            yield "ready", ready_xyz, 0.07, 0.25

    def move_one(label, arm_idx, xy, z, width=None, dwell=0.075):
        pts = ready_xyz.copy()
        pts[arm_idx] = [float(xy[0]), float(xy[1]), float(z)]
        grip = {arm_idx: width, 1 - arm_idx: 0.07} if width is not None else None
        return label, pts, grip, dwell

    def abort_dual(xy, z):
        yield move_both("release", xy, np.maximum(z, table_z + 0.025) + 0.010, 0.036, 0.08)
        yield move_both("retreat", xy, 0.89, 0.07, 0.14)
        yield "ready", ready_xyz, 0.07, 0.25

    def abort_single(arm_idx, xy, z):
        yield move_one("release", arm_idx, xy, max(z, table_z + 0.025) + 0.010, 0.036, 0.08)
        yield move_one("retreat", arm_idx, xy, 0.89, 0.07, 0.12)
        yield "ready", ready_xyz, 0.07, 0.25

    def shoulder_frame():
        """Current shoulder X, shoulder centerline Y, ordered hem corner IDs, and cuff offsets."""
        pts = cloth.points()
        sh_l_xy = pts[cloth.shoulders[0], :2].mean(axis=0)
        sh_r_xy = pts[cloth.shoulders[1], :2].mean(axis=0)
        sh_x = float(0.5 * (sh_l_xy[0] + sh_r_xy[0]))
        cy_sh = float(np.clip(0.5 * (sh_l_xy[1] + sh_r_xy[1]), -0.055, 0.055))
        cid_l, cid_r = cloth.corner_ids[0], cloth.corner_ids[1]
        if pts[cid_l, 1] < pts[cid_r, 1]:
            cid_l, cid_r = cid_r, cid_l
        cuff_l_ids = np.flatnonzero(init[:, 1] > 0.163)
        cuff_r_ids = np.flatnonzero(init[:, 1] < -0.163)
        if float(np.median(pts[cuff_l_ids, 1])) < float(np.median(pts[cuff_r_ids, 1])):
            cuff_l_ids, cuff_r_ids = cuff_r_ids, cuff_l_ids
        cl_off = float(np.median(pts[cuff_l_ids, 1]) - cy_sh)
        cr_off = float(cy_sh - np.median(pts[cuff_r_ids, 1]))
        hem_span = float(np.linalg.norm(pts[cid_l, :2] - pts[cid_r, :2]))
        tl = float(sh_x - pts[cid_l, 0])
        tr = float(sh_x - pts[cid_r, 0])
        return {
            "pts": pts,
            "sh_x": sh_x,
            "cy_sh": cy_sh,
            "cid_l": int(cid_l),
            "cid_r": int(cid_r),
            "cuff_l_ids": cuff_l_ids,
            "cuff_r_ids": cuff_r_ids,
            "cl_off": cl_off,
            "cr_off": cr_off,
            "hem_span": hem_span,
            "tl": tl,
            "tr": tr,
        }

    def is_ready(obs):
        sf = shoulder_frame()
        m = cloth.metrics(points=sf["pts"])
        cx, cy = obs["center_xy"]
        # Do not tug a square, graspable panel just to reach ideal pattern
        # length. Still reject a curled hem or a hidden cuff before folding.
        if (gathered and obs["canonical"] and obs["area_ratio"] >= 0.91
                and obs["peak_mm"] <= 19.5 and abs(obs["yaw_deg"]) <= 7
                and m["hem_skew_mm"] <= 10 and sf["hem_span"] >= 0.175
                and min(sf["cl_off"], sf["cr_off"]) >= 0.15
                and not any(rolled_corners(cloth, sf["pts"], table_z))):
            return True
        # A straight, already spread panel can have a corner a few mm
        # short. A further pinch in that case can reintroduce wrinkles.
        if (obs["canonical"] and obs["area_ratio"] >= 0.97 and obs["peak_mm"] <= 12
                and m["hem_skew_mm"] <= 12 and abs(obs["yaw_deg"]) <= 5
                and min(sf["cl_off"], sf["cr_off"]) >= 0.155 and sf["hem_span"] >= 0.187):
            return True
        return bool(
            obs["on_table"]
            and obs["area_ratio"] >= 0.91
            and min(sf["tl"], sf["tr"]) >= 0.275
            and sf["hem_span"] >= 0.195
            and min(sf["cl_off"], sf["cr_off"]) >= 0.164
            and abs(obs["yaw_deg"]) <= 8.0
            and obs["peak_mm"] <= 18.0
            and m["hem_skew_mm"] <= 8.5
            and 0.640 <= cx <= 0.740
            and abs(cy) <= 0.055
        )

    def single_shake_fallback(obs):
        """Emergency fallback if top-cuff pinch cannot engage on a heavily knotted heap."""
        peak = np.asarray(obs["peak_xyz"], dtype=float)
        arm_idx = 0 if peak[1] >= 0.0 else 1
        sign = 1.0 if arm_idx == 0 else -1.0
        grasp_xy = _clamp_arm_xy(peak[:2], arm_idx)
        cz = float(np.clip(peak[2] + 0.009, table_z + 0.017, table_z + 0.135))
        motion.pinch_hints.clear()
        motion.pinch_hints[arm_idx] = obs.get("peak_vertex")
        yield move_one("approach", arm_idx, grasp_xy, max(cz + 0.085, 0.88), 0.038, 0.10)
        for m in (0.024, 0.010):
            yield move_one("lower", arm_idx, grasp_xy, cz + m, dwell=0.06)
        yield move_one("lower", arm_idx, grasp_xy, cz, dwell=0.10)
        yield move_one("pinch_soft", arm_idx, grasp_xy, cz, 0.0, 0.15)
        if arm_idx not in motion.held:
            yield from abort_single(arm_idx, grasp_xy, cz)
            return
        s3 = np.array([grasp_xy[0], grasp_xy[1], cz])
        top = np.array([0.56, sign * 0.02, 1.070])
        for u in np.linspace(0.0, 1.0, 9)[1:]:
            pos = (1.0 - u) * s3 + u * top
            yield move_one("shake", arm_idx, pos[:2], pos[2], dwell=0.04)
        yield move_one("shake", arm_idx, np.array([0.56, sign * 0.10]), 1.070, dwell=0.10)
        for u in np.linspace(0.0, 1.0, 14)[1:]:
            lx = 0.55 + 0.285 * u
            lz = 0.930 + (0.780 - 0.930) * (u ** 0.85)
            yield move_one("lay", arm_idx, np.array([lx, 0.0]), lz, dwell=0.045)
        yield move_one("release", arm_idx, np.array([0.835, 0.0]), 0.788, 0.028, 0.08)
        yield move_one("retreat", arm_idx, np.array([0.835, 0.0]), 0.89, 0.07, 0.12)
        yield "ready", ready_xyz, 0.07, 0.30

    def top_cuff_fling(obs, brake_s=0.07):
        """FlingBot Top-Cuff Whip: wide ~340 mm grasp -> dynamic whip -> brake -> concave laydown."""
        lm = obs["landmarks"]
        (p0, v0, _), (p1, v1, _) = _assign_arms_by_y(lm["top_cuff_left"], lm["top_cuff_right"])
        xy0 = _clamp_arm_xy(p0[:2], 0)
        xy1 = _clamp_arm_xy(p1[:2], 1)
        if np.linalg.norm(xy0 - xy1) < 0.095:
            yield from single_shake_fallback(obs)
            return False

        start_xy = np.array([xy0, xy1])
        cz = np.array(
            [
                float(np.clip(p0[2] + 0.009, table_z + 0.020, table_z + 0.115)),
                float(np.clip(p1[2] + 0.009, table_z + 0.020, table_z + 0.115)),
            ]
        )
        motion.pinch_hints.clear()
        motion.pinch_hints[0] = v0
        motion.pinch_hints[1] = v1
        # A single joint-space approach can sweep a wrist through a tall
        # pile, moving the cuffs before the fingers close. Approach high,
        # observe the displaced fabric and then descend vertically.
        clearance = max(float(cz.max()) + 0.085, table_z + obs["peak_mm"] / 1000 + 0.105, 0.88)
        if obs["peak_mm"] > 40 or min(abs(xy0[1]), abs(xy1[1])) < 0.07:
            wide = start_xy.copy()
            wide[0, 1] = max(wide[0, 1], 0.165)
            wide[1, 1] = min(wide[1, 1], -0.165)
            yield move_both("approach", wide, min(0.97, clearance + 0.045), 0.028, 0.10)
        yield move_both("approach", start_xy, min(clearance, 0.97), 0.028, 0.10)
        live = cloth.points()[[v0, v1]]
        start_xy = np.array([_clamp_arm_xy(p[:2], i) for i, p in enumerate(live)])
        if np.linalg.norm(start_xy[0] - start_xy[1]) < 0.095:
            yield "ready", ready_xyz, 0.07, 0.25
            return False
        cz = np.clip(live[:, 2] + 0.013, table_z + 0.020, table_z + 0.135)
        yield move_both("lower", start_xy, cz + 0.055, dwell=0.06)
        for m in (0.024, 0.010):
            yield move_both("lower", start_xy, cz + m, dwell=0.055)
        yield move_both("lower", start_xy, cz, dwell=0.10)
        yield move_both("pinch_soft", start_xy, cz, 0.0, 0.16)
        if 0 not in motion.held or 1 not in motion.held:
            yield from abort_dual(start_xy, cz)
            yield from single_shake_fallback(perception.observe())
            return False

        # Rest-calibrated width and landing X based on the actual pinched anchors.
        a0, a1 = motion.held_anchor.get(0), motion.held_anchor.get(1)
        if a0 is not None and a1 is not None:
            r0, r1 = init[a0, :2], init[a1, :2]
            sign_y = 1.0 if r0[1] >= r1[1] else -1.0
            y0 = float(np.clip(sign_y * r0[1] + 0.005, 0.125, 0.180))
            y1 = float(np.clip(sign_y * r1[1] - 0.005, -0.180, -0.125))
            # Exact vertical cloth length from pinched top-cuff anchor down to hem (0.524).
            drop_len = float(np.clip(0.5 * (r0[0] + r1[0]) - 0.524, 0.255, 0.295))
            end_x0 = float(np.clip(r0[0] + 0.015, 0.785, 0.830))
            end_x1 = float(np.clip(r1[0] + 0.015, 0.785, 0.830))
        else:
            y0, y1 = 0.172, -0.172
            drop_len = 0.280
            end_x0, end_x1 = 0.818, 0.818

        # Leave room for the 320 mm torso to hang without dragging the hem.
        fling_z = 1.120
        fwd_xy = np.array([[0.720, y0], [0.720, y1]])
        s3 = np.column_stack((start_xy, cz))
        f3 = np.column_stack((fwd_xy, [fling_z, fling_z]))
        for u in np.linspace(0.0, 1.0, 10)[1:]:
            s = u * u * (3.0 - 2.0 * u)
            pos = (1.0 - s) * s3 + s * f3
            pos[:, 2] = cz + (fling_z - cz) * min(1.0, u * 1.25)
            yield move_both("stretch", pos[:, :2], pos[:, 2], dwell=0.035)
        yield move_both("stretch", fwd_xy, fling_z, dwell=0.32)

        # Fast FlingBot whip (-X) + short brake: inertia swings the free hem outward (-X), then
        # lower just until the bottom hem kisses the high-friction mat at x=0.515.
        back_x = 0.515
        back_xy = np.array([[back_x, y0], [back_x, y1]])
        yield move_both("fling", back_xy, fling_z, dwell=0.0)
        yield move_both("stretch", back_xy, fling_z, dwell=brake_s)

        # Lower the wrists approximately one metre per metre of forward travel.
        # The final short stroke on the mat removes residual slack.
        kiss_z = float(np.clip(table_z + 0.019 + drop_len + 0.014, 1.035, 1.075))
        yield move_both("lay", back_xy, kiss_z, dwell=0.04)
        mid_x0, mid_x1 = end_x0 - 0.024, end_x1 - 0.024
        for u in np.linspace(0.0, 1.0, 14)[1:]:
            x0 = back_x + (mid_x0 - back_x) * u
            x1 = back_x + (mid_x1 - back_x) * u
            z = kiss_z + (table_z + 0.019 - kiss_z) * u
            yield move_both("lay", np.array([[x0, y0], [x1, y1]]), z, dwell=0.03)
        # Glide 24 mm at constant height before releasing.
        for u in np.linspace(0.0, 1.0, 6)[1:]:
            x0 = mid_x0 + (end_x0 - mid_x0) * u
            x1 = mid_x1 + (end_x1 - mid_x1) * u
            yield move_both(
                "lay",
                np.array([[x0, y0 + 0.006 * u], [x1, y1 - 0.006 * u]]),
                table_z + 0.019,
                dwell=0.045,
            )
        end_xy = np.array([[end_x0, y0 + 0.006], [end_x1, y1 - 0.006]])
        yield move_both("seat", end_xy, table_z + 0.019, dwell=0.20)
        yield move_both("release", end_xy, table_z + 0.044, 0.018, 0.08)
        yield move_both("retreat", end_xy, table_z + 0.072, 0.032, 0.08)
        yield move_both("retreat", end_xy, 0.89, 0.07, 0.14)
        yield "ready", ready_xyz, 0.07, 0.30
        return True

    def pin_and_place_vertex(pin_arm, pin_lm, move_vid, target_xy, lift_m=0.014, label="place", pin_target_xy=None):
        """Cloth Funnels Opposing-End Pin-and-Stretch: lock opposite shoulder while pulling one
        vertex to full rest span so the cloth cannot slide and horizontal pleats unroll flat."""
        move_arm = 1 - pin_arm
        pts = cloth.points()
        p_pin = np.asarray(pin_lm["xyz"], dtype=float)
        p_mov = pts[move_vid].copy()
        p_mov[2] = max(float(p_mov[2]), table_z + 0.001)
        xy_pin = _clamp_arm_xy(p_pin[:2], pin_arm)
        xy_pin_end = _clamp_arm_xy(pin_target_xy, pin_arm) if pin_target_xy is not None else xy_pin
        xy_mov = _clamp_arm_xy(p_mov[:2], move_arm)
        xy_tgt = _clamp_arm_xy(target_xy, move_arm)
        if np.linalg.norm(xy_pin - xy_mov) < 0.095 or np.linalg.norm(xy_pin_end - xy_tgt) < 0.095:
            return False

        start_xy = np.zeros((2, 2))
        start_xy[pin_arm] = xy_pin
        start_xy[move_arm] = xy_mov
        end_xy = np.zeros((2, 2))
        end_xy[pin_arm] = xy_pin_end
        end_xy[move_arm] = xy_tgt
        cz = np.zeros(2)
        cz[pin_arm] = float(np.clip(p_pin[2] + 0.009, table_z + 0.020, table_z + 0.10))
        cz[move_arm] = float(np.clip(p_mov[2] + 0.009, table_z + 0.020, table_z + 0.10))

        motion.pinch_hints.clear()
        motion.pinch_hints[pin_arm] = pin_lm.get("vertex")
        motion.pinch_hints[move_arm] = int(move_vid)
        yield move_both("approach", start_xy, max(float(cz.max()) + 0.085, 0.875), 0.028, 0.10)
        for m in (0.024, 0.010):
            yield move_both("lower", start_xy, cz + m, dwell=0.055)
        yield move_both("lower", start_xy, cz, dwell=0.10)
        yield move_both("pinch_soft", start_xy, cz, 0.0, 0.16)
        if 0 not in motion.held or 1 not in motion.held:
            yield from abort_dual(start_xy, cz)
            return False

        seat_z = table_z + 0.019
        for u in np.linspace(0.0, 1.0, 14)[1:]:
            s = u * u * (3.0 - 2.0 * u)
            xy = (1.0 - s) * start_xy + s * end_xy
            z = np.array([seat_z, seat_z])
            z[pin_arm] = cz[pin_arm] * (1.0 - u) + seat_z * u
            z[move_arm] = cz[move_arm] * (1.0 - u) + seat_z * u + lift_m * math.sin(math.pi * u)
            yield move_both(label, xy, z, dwell=0.045)

        cmd_xy = end_xy.copy()
        for _ in range(3):
            cur = cloth.points()[move_vid, :2]
            err = xy_tgt - cur
            if float(np.linalg.norm(err)) < 0.006:
                break
            cmd_xy[move_arm] = _clamp_arm_xy(cmd_xy[move_arm] + np.clip(err, -0.024, 0.024), move_arm)
            yield move_both(label, cmd_xy, seat_z, dwell=0.10)

        yield move_both("seat", cmd_xy, seat_z, dwell=0.20)
        yield from withdraw_pair(cmd_xy, seat_z)
        return True

    def bimanual_hem_square(use_corners=True, recover=False, recenter=False):
        """Lift a bunched hem into a low arc, or square a nearly flat hem."""
        sf = shoulder_frame()
        pts = sf["pts"]
        if use_corners:
            v0, v1 = sf["cid_l"], sf["cid_r"]
            p0, p1 = pts[v0].copy(), pts[v1].copy()
            p0[2] = max(float(p0[2]), table_z + 0.001)
            p1[2] = max(float(p1[2]), table_z + 0.001)
        else:
            obs_now = perception.observe(points=pts)
            (p0, v0, _), (p1, v1, _) = _assign_arms_by_y(
                obs_now["landmarks"]["hem_left"], obs_now["landmarks"]["hem_right"]
            )
        start_xy = np.array([_clamp_arm_xy(p0[:2], 0), _clamp_arm_xy(p1[:2], 1)])
        if np.linalg.norm(start_xy[0] - start_xy[1]) < 0.095:
            return False

        # Leave room for the fabric between the pinched row and the actual
        # hem. The work surface starts at X = 0.500 m.
        pts_min_x = float(np.percentile(pts[:, 0], 2))
        lip_folded = (float(p0[0]) > pts_min_x + 0.006) or (float(p1[0]) > pts_min_x + 0.006)
        hem_x = float(
            np.clip(
                min(sf["sh_x"] - 0.326, float(p0[0]) - 0.024, float(p1[0]) - 0.024),
                0.522,
                0.538,
            )
        )
        if recenter:
            # Draw the whole garment towards the near edge by its hem.
            # The target is the hem station on the cutting pattern.
            hem_x = float(np.median(init[cloth.hem, 0]))
        cy_sh = sf["cy_sh"]
        end_xy = np.array(
            [
                _clamp_arm_xy([min(float(start_xy[0, 0]), hem_x), cy_sh + 0.114], 0),
                _clamp_arm_xy([min(float(start_xy[1, 0]), hem_x), cy_sh - 0.114], 1),
            ]
        )
        cz = np.array(
            [
                float(np.clip(p0[2] + 0.009, table_z + 0.020, table_z + 0.095)),
                float(np.clip(p1[2] + 0.009, table_z + 0.020, table_z + 0.095)),
            ]
        )
        if recover:
            # Pull on the free seam when exposed. A second-row grasp
            # can trap the lip under an otherwise flat panel.
            for i, (v, p) in enumerate(((v0, p0), (v1, p1))):
                ids = cloth.hem_left if init[v, 1] > 0 else cloth.hem_right
                exposed = ids[(pts[ids, 2] >= p[2] - 0.009) &
                              (np.linalg.norm(pts[ids, :2] - p[:2], axis=1) <= 0.031)]
                if len(exposed):
                    # Catch the furthest accessible corner. A mid-seam
                    # grasp leaves a loose strip folded back under the rim.
                    rim = pts[exposed]
                    near = np.linalg.norm(rim[:, None, :2] - pts[None, :, :2], axis=2) < 0.009
                    cover = np.where(near, pts[None, :, 2], -np.inf).max(axis=1) - rim[:, 2]
                    cost = 3 * np.maximum(cover - 0.005, 0) - abs(init[exposed, 1])
                    vid = int(exposed[np.argmin(cost)])
                    p[:] = pts[vid]
                    start_xy[i] = _clamp_arm_xy(p[:2], i)
                    if i == 0:
                        v0 = vid
                    else:
                        v1 = vid
            # Approach the exposed top layer with the finger tips. Closing
            # through the pile drags both panels back with the hem.
            bases = np.stack([base[:2, 3] for base in motion.c.ik.bases])
            direction = start_xy - bases
            start_xy -= 0.011 * direction / np.linalg.norm(direction, axis=1, keepdims=True)
            cz = np.array([p0[2], p1[2]]) + 0.025
        motion.pinch_hints.clear()
        motion.pinch_hints[0] = int(v0)
        motion.pinch_hints[1] = int(v1)
        yield move_both("approach", start_xy, max(float(cz.max()) + 0.085, 0.875), 0.028, 0.10)
        for m in (0.024, 0.010):
            yield move_both("lower", start_xy, cz + m, dwell=0.055)
        yield move_both("lower", start_xy, cz, dwell=0.10)
        yield move_both("pinch_soft", start_xy, cz, 0.0, 0.16)
        if 0 not in motion.held or 1 not in motion.held:
            yield from abort_dual(start_xy, cz)
            return False

        a0, a1 = motion.held_anchor.get(0), motion.held_anchor.get(1)
        if a0 is not None and a1 is not None:
            r0, r1 = init[a0, :2], init[a1, :2]
            sign_y = 1.0 if r0[1] >= r1[1] else -1.0
            # Compensate for grasping an interior row, keeping the free
            # edge at least 15 mm inside the table even after correction.
            margin = np.maximum(0.0, init[[a0, a1], 0] - 0.524)
            tx0, tx1 = np.maximum(0.515, np.minimum(start_xy[:, 0] - margin, hem_x)) + margin
            ty0 = cy_sh + float(np.clip(sign_y * r0[1] + 0.005, 0.095, 0.116))
            ty1 = cy_sh + float(np.clip(sign_y * r1[1] - 0.005, -0.116, -0.095))
            end_xy = np.array([_clamp_arm_xy([tx0, ty0], 0), _clamp_arm_xy([tx1, ty1], 1)])

        seat_z = table_z + 0.019
        lift_hem = 0.032 if min(sf["tl"], sf["tr"]) < 0.270 else (0.008 if lip_folded else 0.004)
        if recover:
            if a0 is None or a1 is None:
                yield from abort_dual(start_xy, cz)
                return False
            # Clear the lower panel vertically before drawing the hem out.
            for dz in (0.020, 0.046, 0.070):
                yield move_both("align", start_xy, cz + dz, dwell=0.060)
            cz = cz + 0.070
            lift_hem = float(np.clip(0.45 * np.mean(start_xy[:, 0] - end_xy[:, 0]), 0.060, 0.104))
            # Maintain tension up to the measured shoulder width. A long
            # draw with a folded hem needs clearance above the torso first.
            # This grasp starts 25 mm above the measured edge. A fixed
            # 19 mm landing could drive the seam through the surface.
            anchors = [a0, a1]
            target = np.zeros((2, 3))
            # Leave enough travel to roll a full-length panel toward the
            # far edge, including the wrist offset and the final tension draw.
            # Tension the free corners during this draw, while both
            # grips are still loaded. Keep the seam inside the table.
            station = (np.clip(sf["sh_x"] - 0.319, 0.518, 0.535) if gathered
                       else np.clip(sf["sh_x"] - 0.314, 0.522, 0.535))
            if gathered and cloth.fabric["name"] == "heavy":
                # Leave room for the trailing corner to recoil and the
                # following levelling pass to move the edge towards -X.
                station = max(station, 0.524)
            target[:, 0] = station + np.clip(init[anchors, 0] - 0.524, 0.0, 0.017)
            target[:, 1] = cy_sh + np.array([1, -1]) * (np.abs(init[anchors, 1]) + (0.006 if gathered else 0.003))
            target[:, 2] = table_z + 0.006
            shift = cloth.points()[anchors] - np.column_stack((start_xy, cz))
            end_xy = target[:, :2] - np.clip(shift[:, :2], -0.014, 0.014)
            end_xy[:, 0] = np.clip(end_xy[:, 0], 0.512, 0.56)
            seat_z = np.clip(target[:, 2] - shift[:, 2], table_z + 0.025, table_z + 0.038)
        if recenter:
            lift_hem = 0.006
        for u in np.linspace(0.0, 1.0, 23 if recover else 12)[1:]:
            s = u * u * (3.0 - 2.0 * u)
            xy = (1.0 - s) * start_xy + s * end_xy
            if recover:
                # Straighten the seam while it is free of the table.
                # Translating the still-twisted panel in contact with the
                # torso pulls the shorter side under its sleeve.
                v = min(1.0, u / 0.62)
                open_s = v * v * (3.0 - 2.0 * v)
                delta = end_xy - start_xy
                xy += (open_s - s) * (delta - delta.mean(axis=0))
                # Lower on the last part of the pull. Finishing X travel
                # at altitude drags the whole body past its landing line.
                xy[:, 0] += 0.031 * math.sin(math.pi * u)
            z = cz * (1.0 - u) + seat_z * u + lift_hem * math.sin(math.pi * u)
            yield move_both("align", xy, z, dwell=0.045)

        cmd_xy = end_xy.copy()
        if recover:
            for _ in range(2):
                error = target - cloth.points()[anchors]
                if np.max(abs(error)) < 0.003:
                    break
                cmd_xy += np.clip(0.75 * error[:, :2], -0.007, 0.007)
                cmd_xy[:, 0] = np.clip(cmd_xy[:, 0], 0.512, 0.562)
                seat_z = np.clip(seat_z + 0.75 * error[:, 2], table_z + 0.024, table_z + 0.038)
                yield move_both("align", cmd_xy, seat_z, dwell=0.075)
        elif a0 is not None and a1 is not None:
            for _ in range(2):
                cur = cloth.points()[[a0, a1], :2]
                err = end_xy - cur
                if float(np.linalg.norm(err, axis=1).max()) < 0.006:
                    break
                cmd_xy = np.array(
                    [
                        _clamp_arm_xy(cmd_xy[0] + np.clip(err[0], -0.016, 0.016), 0),
                        _clamp_arm_xy(cmd_xy[1] + np.clip(err[1], -0.016, 0.016), 1),
                    ]
                )
                yield move_both("align", cmd_xy, seat_z, dwell=0.10)

        yield move_both("seat", cmd_xy, seat_z, dwell=0.15)
        if recover:
            motion.fold_control["hem_draw"] = {
                "station_mm": round(float(station) * 1000, 1),
                "span_mm": round(float(np.ptp(init[anchors, 1])) * 1000, 1),
                "before_release_mm": round(float(np.ptp(cloth.points()[anchors, 1])) * 1000, 1),
            }
        yield from withdraw_pair(cmd_xy, seat_z)
        return True

    def spread_upper(obs, shoulders=False):
        """Tension both shoulders against the mat, or spread only the cuffs."""
        key = "shoulder" if shoulders else "top_cuff"
        lm = obs["landmarks"]
        (p0, v0, _), (p1, v1, _) = _assign_arms_by_y(lm[key + "_left"], lm[key + "_right"])
        start_xy = np.array([_clamp_arm_xy(p0[:2], 0), _clamp_arm_xy(p1[:2], 1)])
        if np.linalg.norm(start_xy[0] - start_xy[1]) < 0.140:
            return False
        cz = np.array(
            [
                float(np.clip(p0[2] + 0.009, table_z + 0.020, table_z + 0.095)),
                float(np.clip(p1[2] + 0.009, table_z + 0.020, table_z + 0.095)),
            ]
        )
        motion.pinch_hints.clear()
        motion.pinch_hints[0] = v0
        motion.pinch_hints[1] = v1
        yield move_both("approach", start_xy, max(float(cz.max()) + 0.085, 0.875), 0.028, 0.10)
        for m in (0.024, 0.010):
            yield move_both("lower", start_xy, cz + m, dwell=0.055)
        yield move_both("lower", start_xy, cz, dwell=0.10)
        yield move_both("pinch_soft", start_xy, cz, 0.0, 0.16)
        if 0 not in motion.held or 1 not in motion.held:
            yield from abort_dual(start_xy, cz)
            return False

        a0, a1 = motion.held_anchor.get(0), motion.held_anchor.get(1)
        cy_sh = 0.0
        cuff_x = float(np.clip(0.5 * (start_xy[0, 0] + start_xy[1, 0]) + 0.005, 0.790, 0.848))
        if a0 is not None and a1 is not None:
            r0, r1 = init[a0, :2], init[a1, :2]
            sign_y = 1.0 if r0[1] >= r1[1] else -1.0
            ty0 = cy_sh + float(np.clip(sign_y * r0[1] + 0.007, 0.170, 0.184))
            ty1 = cy_sh + float(np.clip(sign_y * r1[1] - 0.007, -0.184, -0.170))
            end_xy = np.array([_clamp_arm_xy([cuff_x, ty0], 0), _clamp_arm_xy([cuff_x, ty1], 1)])
        else:
            end_xy = np.array([_clamp_arm_xy([cuff_x, cy_sh + 0.180], 0), _clamp_arm_xy([cuff_x, cy_sh - 0.180], 1)])

        if shoulders:
            if a0 is None or a1 is None:
                yield from abort_dual(start_xy, cz)
                return False
            # Pull both sides by their individually measured shortfall. The
            # rear seam is usually skewed after laying down a twisted heap.
            hem = cloth.points()[cloth.hem, :2]
            cy = float(np.clip(np.median(hem[:, 1]), -0.035, 0.035))
            x = float(np.median(hem[:, 0]))
            lengths = init[[a0, a1], 0] - np.median(init[cloth.hem, 0])
            end_xy[:, 0] = np.clip(x + lengths + 0.024, 0.823, 0.856)
            end_xy[:, 1] = cy + np.array([1, -1]) * (abs(init[[a0, a1], 1]) + 0.010)
        seat_z = table_z + 0.019
        for u in np.linspace(0.0, 1.0, 12)[1:]:
            s = u * u * (3.0 - 2.0 * u)
            xy = (1.0 - s) * start_xy + s * end_xy
            z = cz * (1.0 - u) + seat_z * u + (0.012 if shoulders else 0.004) * math.sin(math.pi * u)
            yield move_both("align", xy, z, dwell=0.045)
        cmd_xy = end_xy.copy()
        if a0 is not None and a1 is not None:
            for _ in range(2):
                cur = cloth.points()[[a0, a1], :2]
                err = end_xy - cur
                if float(np.linalg.norm(err, axis=1).max()) < 0.006:
                    break
                cmd_xy = np.array(
                    [
                        _clamp_arm_xy(cmd_xy[0] + np.clip(err[0], -0.016, 0.016), 0),
                        _clamp_arm_xy(cmd_xy[1] + np.clip(err[1], -0.016, 0.016), 1),
                    ]
                )
                yield move_both("align", cmd_xy, seat_z, dwell=0.10)
        yield move_both("seat", cmd_xy, seat_z, dwell=0.20)
        yield from withdraw_pair(cmd_xy, seat_z)
        return True

    def diagonal_stretch_side(side):
        """Lock opposite shoulder (+X) while stretching this hem corner (-X, +/-Y) with ~14 mm
        recoil allowance (328 mm target -> settles right at 312 mm factory rest length!)."""
        obs_now = perception.observe()
        sf = shoulder_frame()
        pin_sh_x = float(np.clip(max(sf["sh_x"], 0.840), 0.838, 0.864))
        hem_x = float(np.clip(pin_sh_x - 0.328, 0.514, 0.545))
        if side == "right":
            pin_lm = obs_now["landmarks"]["shoulder_left"]
            pin_tgt = np.array([pin_sh_x, float(pin_lm["xyz"][1])])
            tgt = np.array([hem_x, sf["cy_sh"] - 0.116])
            return (
                yield from pin_and_place_vertex(
                    0, pin_lm, sf["cid_r"], tgt, lift_m=0.014, label="place", pin_target_xy=pin_tgt
                )
            )
        pin_lm = obs_now["landmarks"]["shoulder_right"]
        pin_tgt = np.array([pin_sh_x, float(pin_lm["xyz"][1])])
        tgt = np.array([hem_x, sf["cy_sh"] + 0.116])
        return (
            yield from pin_and_place_vertex(
                1, pin_lm, sf["cid_l"], tgt, lift_m=0.014, label="place", pin_target_xy=pin_tgt
            )
        )

    def smooth_ridge(obs):
        """Roll an isolated ridge toward the closest free edge with closed pads."""
        peak = np.asarray(obs["peak_xyz"])
        side = 0 if peak[1] >= obs["center_xy"][1] else 1
        base = motion.c.ik.bases[side][:2, 3]
        bearing = peak[:2] - base
        # The pad tip extends beyond the wrist TCP, along the gripper axis.
        xy = _clamp_arm_xy(peak[:2] - 0.016 * bearing / np.linalg.norm(bearing), side)
        out = np.array([0.0, 1.0 if side == 0 else -1.0])
        if abs(peak[1] - obs["center_xy"][1]) < 0.075 or peak[0] > 0.8:
            out = np.array([1.0 if peak[0] > obs["center_xy"][0] else -1.0, 0.0])
        end = _clamp_arm_xy(xy + 0.013 * out, side)
        motion.pinch_hints.clear()
        yield move_one("approach", side, xy, 0.89, 0.003, 0.10)
        for dz in (0.055, 0.038, 0.029, 0.025):
            yield move_one("flatten", side, xy, table_z + dz, dwell=0.11)
        for loc in np.linspace(xy, end, 6)[1:]:
            yield move_one("flatten", side, loc, table_z + 0.025, dwell=0.08)
        yield move_one("retreat", side, end, table_z + 0.085, dwell=0.08)
        yield "ready", ready_xyz, 0.07, 0.30

    # The gather already ends above the cloth with the pads open.
    if not gathered:
        yield "ready", ready_xyz, 0.07, 0.25
    obs = perception.observe()
    if (obs["area_ratio"] >= 0.94 and obs["canonical"]) or (is_ready(obs) and not regrasp):
        return

    # An exposed shoulder line is a useful natural anchor. Start by
    # unfolding the hem if it is within reach of both grippers. The cloth
    # is free between gathering and this new grasp.
    sf = shoulder_frame()
    if (not regrasp and sf["sh_x"] > 0.775 and min(sf["cl_off"], sf["cr_off"]) >= 0.144
            and sf["hem_span"] >= 0.095 and min(sf["tl"], sf["tr"]) < 0.245
            and abs(sf["cy_sh"]) < 0.045):
        recovered = yield from bimanual_hem_square(use_corners=False, recover=True)
        obs = perception.observe()
        # A flat hem can conceal a ridge in the shoulder that will be
        # doubled by the sleeve turn. Unload both shoulders together while
        # the hem is still on the table. Avoid a whole-shirt fling when the
        # draw shortened both sides but left the cuffs accessible.
        if recovered and (motion.c.preparation or {}).get("level") == "ARM":
            sf = shoulder_frame()
            # A free tip doubled under an otherwise flat hem can pass
            # the outline check. Square it before covering it with a fold.
            lower = sf["pts"][init[:, 0] <= 0.635]
            lip = float(lower[:, 2].max() - table_z)
            rolled = rolled_corners(cloth, sf["pts"], table_z)
            short = lip >= 0.010 and obs["area_ratio"] < 0.976 and sf["hem_span"] < 0.210
            ready_to_fold = is_ready(obs)
            # Tiny folded tips are already handled by the local hem
            # pickup. Do not regrasp a flat, full-length panel for them.
            if (obs["canonical"] and obs["area_ratio"] >= 0.969 and obs["peak_mm"] <= 10
                    and cloth.metrics(points=sf["pts"])["hem_skew_mm"] <= 6):
                return
            if ready_to_fold and not any(rolled) and (
                    obs["peak_mm"] <= 16 or (not short and obs["peak_mm"] <= 19
                                             and obs["area_ratio"] >= 0.94)):
                return
            if ready_to_fold and (short or any(rolled)):
                motion.fold_control["corner_draw"] = {"before_mm": round(lip * 1000, 1), "rolled": rolled}
                yield from bimanual_hem_square()
                obs = perception.observe()
                sf = shoulder_frame()
                peak = sf["pts"][init[:, 0] <= 0.635, 2].max()
                motion.fold_control["corner_draw"]["after_mm"] = round(float(peak - table_z) * 1000, 1)
                if is_ready(obs):
                    return
            upper = sf["pts"][init[:, 0] >= 0.7]
            high_shoulder = float(upper[:, 2].max() - table_z) > 0.009
            short_body = obs["area_ratio"] < 0.82 or obs["peak_mm"] >= 30
            if (obs["on_table"] and abs(obs["yaw_deg"]) < 10 and sf["hem_span"] >= 0.157
                    and min(sf["cl_off"], sf["cr_off"]) > 0.130
                    and (short_body or (high_shoulder and obs["peak_mm"] <= 18))):
                motion.fold_control["shoulder_draw"] = {
                    "area": obs["area_ratio"], "before_mm": obs["peak_mm"],
                }
                yield from spread_upper(obs, shoulders=True)
                obs = perception.observe()
                motion.fold_control["shoulder_draw"]["after_mm"] = obs["peak_mm"]
                if is_ready(obs):
                    return
        if is_ready(obs):
            return

    # Only lift the entire shirt when dragging the hem cannot restore alignment.
    # A failed spread can still have enough area to look open. Reacquire
    # the two cuffs once and let the torso hang before lowering it again.
    for _ in range(1 if regrasp else 2):
        sf = shoulder_frame()
        # A square, partly shortened panel still has usable table anchors.
        # Prefer the low corner / shoulder pulls below to another toss.
        if (not regrasp and "hem_draw" in motion.fold_control
                and obs["area_ratio"] >= 0.78 and abs(obs["yaw_deg"]) <= 8
                and obs["peak_mm"] < 30 and obs["edge_clearance_mm"] >= -1
                and sf["hem_span"] >= 0.115 and min(sf["cl_off"], sf["cr_off"]) >= 0.125):
            break
        if not regrasp and obs["area_ratio"] > 0.82 and abs(obs["yaw_deg"]) < 10 and obs["peak_mm"] < 30:
            break
        ok = yield from top_cuff_fling(obs, brake_s=0.12 if regrasp else 0.07)
        obs = perception.observe()
        sf = shoulder_frame()
        collar_ok = obs["landmarks"]["collar"]["xyz"][0] >= sf["sh_x"] - 0.045
        if ok and obs["area_ratio"] >= 0.56 and abs(obs["yaw_deg"]) <= 22.0 and obs["peak_mm"] <= 40.0 and collar_ok:
            break
    # L2 can land a complete, flat torso beyond the calibrated folding
    # position. Bring it back with a shallow, two-handed draw first.
    sf = shoulder_frame()
    if ((motion.c.preparation or {}).get("level") == "L2"
            and obs["area_ratio"] > 0.89 and abs(obs["yaw_deg"]) < 10
            and obs["on_table"] and sf["hem_span"] > 0.17
            and np.median(sf["pts"][cloth.hem, 0]) > 0.541):
        yield from bimanual_hem_square(use_corners=False, recenter=True)
        obs = perception.observe()
    if is_ready(obs):
        motion.pinch_hints.clear()
        return

    # A doubled hem often hides under a correctly positioned upper panel.
    # Open both corners together first so the second corner isn't dragged
    # back into the pile by the first diagonal pull.
    sf = shoulder_frame()
    if (not obs["canonical"] and abs(obs["yaw_deg"]) <= 22 and min(sf["cl_off"], sf["cr_off"]) >= 0.135
            and min(sf["tl"], sf["tr"]) < 0.270 and sf["hem_span"] >= 0.115):
        yield from bimanual_hem_square()
        if is_ready(perception.observe()):
            return

    # If both corners are already aligned, pulling diagonally can buckle
    # the far side. Tension the two shoulders together instead.
    obs = perception.observe()
    sf = shoulder_frame()
    both_open = (sf["hem_span"] >= 0.170 and min(sf["cl_off"], sf["cr_off"]) > 0.130
                 and abs(obs["yaw_deg"]) < 14 and obs["area_ratio"] >= 0.73)
    if (both_open and "shoulder_draw" not in motion.fold_control
            and (obs["peak_mm"] > 18 or min(sf["tl"], sf["tr"]) < 0.280)):
        yield from spread_upper(obs, shoulders=True)
        obs = perception.observe()
        if is_ready(obs):
            return
    symmetric = both_open and obs["area_ratio"] >= 0.79 and abs(obs["yaw_deg"]) < 9

    def ready_after_pull():
        # A single pull can align both sides. A short corner on the
        # cutting pattern alone does not justify another grasp.
        current = perception.observe()
        square = (current["canonical"] and current["area_ratio"] >= 0.980
                  and current["peak_mm"] <= 12 and cloth.metrics()["hem_skew_mm"] <= 6)
        return square or (current["canonical"] and is_ready(current))

    # Pin the opposite shoulder to avoid sliding the shirt during a diagonal pull.
    for side in (() if symmetric else ("right", "left")):
        sf = shoulder_frame()
        if side == "right" and (sf["tr"] < 0.302 or sf["pts"][sf["cid_r"], 1] > sf["cy_sh"] - 0.095):
            yield from diagonal_stretch_side("right")
        elif side == "left" and (sf["tl"] < 0.302 or sf["pts"][sf["cid_l"], 1] < sf["cy_sh"] + 0.095):
            yield from diagonal_stretch_side("left")
        else:
            continue
        if ready_after_pull():
            return

    # Stage 3: Conditional Single-Sleeve Un-Tuck ONLY if a sleeve is genuinely tucked inward < 130 mm.
    obs = perception.observe()
    sf = shoulder_frame()
    if sf["cl_off"] < 0.130:
        vid = int(sf["cuff_l_ids"][int(np.argmin(sf["pts"][sf["cuff_l_ids"], 1]))])
        vx = float(np.clip(sf["pts"][vid, 0], 0.720, sf["sh_x"] - 0.025))
        yield from pin_and_place_vertex(
            1,
            obs["landmarks"]["shoulder_right"],
            vid,
            np.array([vx, sf["cy_sh"] + 0.180]),
            lift_m=0.024,
            label="unfurl",
        )
    obs = perception.observe()
    sf = shoulder_frame()
    if sf["cr_off"] < 0.130:
        vid = int(sf["cuff_r_ids"][int(np.argmax(sf["pts"][sf["cuff_r_ids"], 1]))])
        vx = float(np.clip(sf["pts"][vid, 0], 0.720, sf["sh_x"] - 0.025))
        yield from pin_and_place_vertex(
            0,
            obs["landmarks"]["shoulder_left"],
            vid,
            np.array([vx, sf["cy_sh"] - 0.180]),
            lift_m=0.024,
            label="unfurl",
        )

    # Stage 4: Second opposing-end diagonal touch-up ONLY on whichever side is still short (< 300 mm).
    for side, length in (() if symmetric or gathered else (("right", "tr"), ("left", "tl"))):
        if ready_after_pull():
            return
        if shoulder_frame()[length] < 0.300:
            yield from diagonal_stretch_side(side)
    if not symmetric and ready_after_pull():
        return

    # Stage 5: Pure-lateral top-cuff centering & spread AFTER diagonal pulls so both cuffs end
    # mirror-symmetric (+/-170 mm around cy_sh ~ 0) before sleeve folding.
    obs = perception.observe()
    sf = shoulder_frame()
    if (
        min(sf["cl_off"], sf["cr_off"]) < 0.164
        or abs(sf["cl_off"] - sf["cr_off"]) > 0.014
        or abs(sf["cy_sh"]) > 0.020
        or (obs["peak_mm"] > 17.0 and obs["peak_xyz"][0] > 0.72)
    ):
        yield from spread_upper(obs)

    # Stage 6: Final hem unroll & square (up to 2 passes if a folded bottom hem lip or short torso remains).
    for hem_pass in range(1 if gathered else 2):
        obs = perception.observe()
        if is_ready(obs):
            return
        sf = shoulder_frame()
        m = cloth.metrics(points=sf["pts"])
        pts_min_x = float(np.percentile(sf["pts"][:, 0], 2))
        lip_folded = (
            float(sf["pts"][sf["cid_l"], 0]) > pts_min_x + 0.007
            or float(sf["pts"][sf["cid_r"], 0]) > pts_min_x + 0.007
        )
        need_hem = (
            sf["hem_span"] < 0.195
            or m["hem_skew_mm"] > 8.0
            or min(sf["tl"], sf["tr"]) < 0.302
            or lip_folded
            or (hem_pass == 0 and obs["area_ratio"] < 0.945)
        )
        if not need_hem or (hem_pass and m["hem_skew_mm"] < 5 and sf["hem_span"] > 0.192 and not lip_folded):
            break
        yield from bimanual_hem_square(use_corners=True)

    for _ in range(2 if gathered else 4):
        obs = perception.observe()
        # On a spread and square shirt a horizontal stroke can turn a
        # settled edge back under the torso. Leave it for the sleeve pass.
        if (obs["canonical"] and obs["area_ratio"] >= 0.93 and obs["peak_mm"] <= 16
                and cloth.metrics()["hem_skew_mm"] <= 6):
            break
        if obs["area_ratio"] < 0.82 or not 12 < obs["peak_mm"] < 38:
            break
        yield from smooth_ridge(obs)
        after = perception.observe()
        if (after["peak_mm"] >= obs["peak_mm"] - 0.7 or
                after["area_ratio"] < obs["area_ratio"] - 0.01):
            break

    motion.pinch_hints.clear()
    if not gathered:
        yield "ready", ready_xyz, 0.07, 0.40

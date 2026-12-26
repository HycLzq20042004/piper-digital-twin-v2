"""Bilateral sleeve grasp selection and recovery on the measured surface."""

import numpy as np


def _outer_rows(cloth, pts):
    """Identify the two actual cuff edges in left and right wrist order."""
    rest = cloth.initial
    # The cuff slopes from 166 to 180 mm on the pattern. The neighbouring
    # row can lie at the same height when the sleeve is rolled under.
    outer = []
    for sign in (1, -1):
        ids = cloth.cuffs[sign * rest[cloth.cuffs, 1] > 0]
        y = sign * rest[ids, 1]
        expected = 0.166 + 0.014 * (rest[ids, 0] - 0.717) / 0.0985
        outer.append(ids[y >= expected - 0.002])
    return sorted(outer, key=lambda ix: -np.median(pts[ix, 1]))


def sleeve_plan(cloth, pts, table, cy, shoulder_x):
    """Select exposed seam vertices and estimate targets in the local torso frame."""
    rest = cloth.initial
    starts, ends, heights, hints, curl = [], [], [], [], []
    for i, ids in enumerate(_outer_rows(cloth, pts)):
        sign = 1 - 2 * i
        rim = pts[ids]
        # Prefer the middle of the sewn edge. Exclude points underneath
        # another sheet when the underside of the sleeve faces up.
        near = np.linalg.norm(rim[:, None, :2] - pts[None, :, :2], axis=2) < 0.009
        cover = np.where(near, pts[None, :, 2], -np.inf).max(axis=1) - rim[:, 2]
        # Preserve lift on a short, rolled seam without pulling its
        # opposite number across the centreline.
        contracted = float(np.clip(0.093 - np.ptp(rim[:, 0]), 0, 0.040))
        # On the thick sleeve a grip near the collar twists a flat armhole
        # into a ridge, but when the upper rim itself curled under, shift
        # pick_x upward so the rolled corner lifts off the table cleanly.
        pick_x = 0.771 if cloth.fabric["name"] == "heavy" else 0.793
        if cloth.fabric["name"] == "heavy" and contracted > 0.003:
            pick_x += float(np.clip((contracted - 0.003) * 3.0, 0.0, 0.022))
        cost = abs(rest[ids, 0] - pick_x) + 4 * np.maximum(cover - 0.004, 0)
        cost += 0.7 * np.maximum(0, 0.155 - sign * (rim[:, 1] - cy))
        vid = int(ids[np.argmin(cost)])
        hints.append(vid)
        center = pts[vid, :2]
        # The pads point down and forwards. Aim the TCP just behind the rim.
        x = float(np.clip(center[0] - 0.008, shoulder_x - 0.111, shoulder_x - 0.030))
        y = cy + sign * np.clip(sign * (center[1] - cy) - 0.007, 0.124, 0.177)
        starts.append([x, y])
        heights.append(table + 0.022 + np.clip(pts[vid, 2] - table - 0.003, 0, 0.013))
        curl.append(contracted)
        ref = shoulder_x + rest[vid, 0] - 0.836 - 0.008
        ends.append([ref + np.clip((x - ref) * 0.7, -0.012, 0.012), cy + sign * 0.035])
    return np.array(starts), np.array(ends), np.array(heights), hints, np.array(curl)


def cuff_state(cloth, pts, table):
    cy = np.median(pts[:, 1])
    rim = pts[cloth.cuffs]
    reach = [(sign * (rim[:, 1] - cy)).max() for sign in (1, -1)]
    return {"reach_mm": [round(float(x) * 1000, 1) for x in reach],
            "peak_mm": round(float(pts[:, 2].max() - table) * 1000, 1)}


def flatten_sleeves(motion, table):
    """Bring down raised sleeve seams without sweeping a flat torso sideways."""
    cloth = motion.c.cloth
    pts = cloth.points()
    cy = float(np.median(pts[:, 1]))
    # Stay above the tucked sleeves. An inactive hand returning all the
    # way to the lateral ready pose adds a long diagonal transit.
    pose = motion.tcp_goal.copy()
    pose[:, 2] = table + 0.110
    target = pose[:, 2].copy()
    heavy = cloth.fabric["name"] == "heavy"
    min_peak = 0.015 if heavy else 0.016
    max_peak = 0.038 if heavy else 0.048
    peaks = []
    for i, sign in enumerate((1, -1)):
        sleeve = pts[(cloth.initial[:, 0] > 0.684) & ((pts[:, 1] - cy) * sign > 0.038)]
        if not len(sleeve):
            continue
        peak = sleeve[sleeve[:, 2].argmax()]
        if not min_peak < peak[2] - table < max_peak:
            continue
        # The contact surface extends beyond the TCP along its bearing.
        direction = peak[:2] - motion.c.ik.bases[i][:2, 3]
        point = peak[:2] - 0.014 * direction / np.linalg.norm(direction)
        pose[i, 0] = np.clip(point[0], 0.665, 0.846)
        pose[i, 1] = cy + sign * np.clip(sign * (point[1] - cy), 0.045, 0.112)
        target[i] = table + (0.029 if heavy else 0.031)
        peaks.append(i)
    if not peaks:
        return
    initial = np.median(pts[cloth.hem, :2], axis=0)
    log = motion.fold_control["cuffs"]
    log["press_sides"] = peaks
    yield "approach", pose.copy(), 0.036 if heavy else 0.004, 0.09
    drift_limit = 0.005 if heavy else 0.003
    for margin in (0.029, 0.014, 0.007, 0.003, 0.0):
        pose[peaks, 2] = target[peaks] + margin
        yield "tuck", pose.copy(), None, 0.075 if margin else (0.20 if heavy else 0.16)
        drift = np.median(cloth.points()[cloth.hem, :2], axis=0) - initial
        if np.linalg.norm(drift) > drift_limit:
            break
    if heavy:
        pose[:, 2] = np.maximum(pose[:, 2], table + 0.046)
        yield "retreat", pose.copy(), None, 0.06
    pose[:, 2] = table + 0.110
    yield "retreat", pose.copy(), None, 0.12
    log["pressed"] = cuff_state(cloth, cloth.points(), table)


def recover_cuffs(motion, table):
    """Regrasp a protruding tip once, while the sleeve is still exposed."""
    cloth = motion.c.cloth
    pts = cloth.points()
    cy = float(np.median(pts[:, 1]))
    rim = pts[cloth.cuffs]
    pose = np.asarray(motion.c.ready_xyz, dtype=float).copy()
    pose[:, 2] = table + 0.115
    contact = pose[:, 2].copy()
    draw = np.zeros((2, 2))
    hints = {}
    for i, sign in enumerate((1, -1)):
        offset = sign * (rim[:, 1] - cy)
        if offset.max() < 0.088:
            continue
        # Choose an exposed point on the offending tip. Keep the other
        # gripper high unless its own cuff also needs a correction.
        group = cloth.cuffs[offset > offset.max() - 0.013]
        xy = pts[group, :2]
        nearby = np.linalg.norm(xy[:, None] - pts[None, :, :2], axis=2) < 0.008
        cover = np.where(nearby, pts[None, :, 2], -np.inf).max(axis=1) - pts[group, 2]
        score = 2 * cover - sign * (pts[group, 1] - cy)
        k = int(score.argmin())
        if cover[k] > 0.005:
            continue
        vid = int(group[k])
        point = pts[vid]
        hints[i] = vid
        pose[i, :2] = point[:2] + [-0.009, 0.001 * sign]
        contact[i] = np.clip(point[2] + 0.022, table + 0.024, table + 0.065)
        draw[i, 1] = -sign * np.clip(sign * (point[1] - cy) - 0.060, 0.024, 0.116)
    if not hints:
        return
    log = motion.fold_control["cuffs"]
    log["attempted"] = sorted(hints)
    motion.pinch_hints.update(hints)
    yield "approach", pose.copy(), 0.026, 0.075
    for margin in (0.020, 0.008, 0.0):
        pose[:, 2] = contact + margin
        yield "lower", pose.copy(), None, 0.075
    yield "pinch_soft", pose.copy(), {i: 0.0 for i in hints}, 0.10
    moving = [i for i in hints if i in motion.held]
    log["regrasp"] = moving
    if moving:
        # The grasp hinges at the seam. Lift enough to clear tucked fabric
        # and guide the tip inward without pulling a buried torso layer.
        start = pose.copy()
        lift = np.clip(np.abs(draw[:, 1]) * 0.44, 0.014, 0.053)
        for a in np.linspace(0, np.pi, 13)[1:]:
            t = (1 - np.cos(a)) / 2
            pose[moving, :2] = start[moving, :2] + draw[moving] * t
            pose[moving, 2] = contact[moving] * (1 - t) + (table + 0.033) * t + lift[moving] * np.sin(a)
            yield "cuff_draw", pose.copy(), None, 0.05
        yield "seat", pose.copy(), None, 0.10
    yield "release", pose.copy(), 0.018, 0.075
    pose[:, 2] += 0.024
    yield "retreat", pose.copy(), 0.018, 0.075
    pose[:, 2] = table + 0.115
    yield "retreat", pose.copy(), 0.028, 0.10
    motion.pinch_hints.clear()
    log["recovered"] = cuff_state(cloth, cloth.points(), table)

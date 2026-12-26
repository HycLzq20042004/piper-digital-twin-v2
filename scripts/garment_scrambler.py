"""Seeded initial conditions for drop tests. The solver handles gravity and contact."""

import math

import numpy as np


def _rotate_translate(pts, cx, cy, dx, dy, yaw_rad):
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    rel = pts[:, :2] - np.array([cx, cy])
    out = pts.copy()
    out[:, 0] = cx + dx + c * rel[:, 0] - s * rel[:, 1]
    out[:, 1] = cy + dy + s * rel[:, 0] + c * rel[:, 1]
    return out


def _clamp_to_workspace(pts, table_z):
    out = pts.copy()
    # Keep every vertex comfortably inside the folding mat and dual-arm reach.
    lo_x, hi_x = float(out[:, 0].min()), float(out[:, 0].max())
    lo_y, hi_y = float(out[:, 1].min()), float(out[:, 1].max())
    if hi_x - lo_x > 0.360 or hi_y - lo_y > 0.510:
        raise ValueError("Garment exceeds the drop zone")
    shift_x = np.clip(0.0, 0.535 - lo_x, 0.895 - hi_x)
    shift_y = np.clip(0.0, -0.255 - lo_y, 0.255 - hi_y)
    out[:, 0] += shift_x
    out[:, 1] += shift_y
    min_z = float(out[:, 2].min())
    if min_z < table_z + 0.008:
        out[:, 2] += (table_z + 0.008) - min_z
    return out


def scramble_pose(cloth, level="L1", seed=None, table_z=0.75):
    """L1 curls a sleeve or hem. L2 gathers the whole shirt before release."""
    if level not in ("L1", "L2"):
        raise ValueError("Scramble level must be 'L1' or 'L2'")
    rng = np.random.default_rng(seed)
    base = cloth.initial.copy().astype(np.float64)
    center = base[:, :2].mean(axis=0)
    cx, cy = float(center[0]), float(center[1])

    if level == "L1":
        # Smooth offset, yaw, wavy rumple, and one partial fold-over of a sleeve or corner.
        yaw = float(rng.uniform(-0.55, 0.55))  # +/- 31 deg
        dx = float(rng.uniform(-0.045, 0.045))
        dy = float(rng.uniform(-0.065, 0.065))
        pts = base.copy()
        # Smooth gentle wave so the fabric settles with real wrinkles instead of flat.
        phase_x = float(rng.uniform(0, 2 * math.pi))
        phase_y = float(rng.uniform(0, 2 * math.pi))
        wave = (
            0.016
            * np.sin((pts[:, 0] - cx) * 28.0 + phase_x)
            * np.cos((pts[:, 1] - cy) * 22.0 + phase_y)
        )
        pts[:, 2] = table_z + 0.028 + wave
        # Smoothly curl one random sleeve or hem corner up and inward (injective arc, zero self-intersection).
        side = float(rng.choice([-1.0, 1.0]))
        mode = int(rng.integers(0, 2))
        if mode == 0:
            # Curl one sleeve inward & slightly up so it lands tucked/rumpled.
            dist = np.maximum(0.0, pts[:, 1] * side - 0.095)
            angle = np.clip(dist / 0.085, 0.0, 1.0) * float(rng.uniform(1.5, 2.2))
            # Apply displacement only. Absolute assignment collapses the untouched
            # panel onto the hinge when dist == 0.
            pts[:, 1] += side * dist * (np.cos(angle) - 1.0)
            pts[:, 2] += dist * np.sin(angle)
        else:
            # Curl one hem corner diagonally upward & inward.
            u = (0.64 - pts[:, 0]) * 0.75 + (pts[:, 1] * side - 0.02) * 0.65
            dist = np.maximum(0.0, u)
            angle = np.clip(dist / 0.14, 0.0, 1.0) * float(rng.uniform(1.4, 2.1))
            pts[:, 0] += 0.55 * dist * (1.0 - np.cos(angle))
            pts[:, 1] -= side * 0.45 * dist * (1.0 - np.cos(angle))
            pts[:, 2] += dist * np.sin(angle)
        # A translated, rotated shirt can be wider than the drop zone.
        # Reduce yaw before translating. Never clip or scale individual vertices.
        for fraction in np.linspace(1.0, 0.0, 21):
            trial = _rotate_translate(pts, cx, cy, dx, dy, yaw * fraction)
            if np.ptp(trial[:, 0]) < 0.3599:
                pts = trial
                break
        pts = _clamp_to_workspace(pts, table_z)
        vel = np.zeros_like(pts, dtype=np.float32)
        settle_steps = 72
    else:
        # Gather the fabric around a hand-held point. Map the polar angle to
        # arc length on a fluted unit cone. Its circumference is 2*pi, so
        # both radial and tangential material lengths are preserved, unlike
        # shrinking the whole shirt in XY before enabling self-collision.
        yaw = float(rng.uniform(-1.85, 1.85))
        dx, dy = rng.uniform([-0.04, -0.06], [0.05, 0.06])
        pick = np.array([cx, cy]) + rng.uniform([-0.045, -0.04], [0.045, 0.04])
        rel = base[:, :2] - pick
        r = np.linalg.norm(rel, axis=1)
        theta = np.arctan2(rel[:, 1], rel[:, 0]) % math.tau
        az = np.linspace(0, math.tau, 513)
        folds = int(rng.integers(4, 7))
        phase = float(rng.uniform(0, math.tau))
        wave = np.sin(folds * az + phase)
        angle = float(rng.uniform(0.56, 0.71))
        low, high = 0.0, 0.46
        for _ in range(14):
            amp = 0.5 * (low + high)
            tilt = angle + amp * wave
            dc = np.hypot(np.diff(tilt), np.diff(az) * np.sin((tilt[:-1] + tilt[1:]) / 2))
            if dc.sum() < math.tau:
                low = amp
            else:
                high = amp
        arc = np.r_[0, dc.cumsum()] * math.tau / dc.sum()
        phi = np.interp(theta, arc, az)
        beta = angle + amp * np.sin(folds * phi + phase)
        pts = base.copy()
        pts[:, 2] = -r * np.cos(beta)
        pts[:, 2] += table_z + 0.025 - pts[:, 2].min()
        radius = r * np.sin(beta)
        pts[:, :2] = pick + radius[:, None] * np.column_stack((np.cos(phi), np.sin(phi)))
        for fraction in np.linspace(1.0, 0.0, 21):
            trial = _rotate_translate(pts, cx, cy, dx, dy, yaw * fraction)
            if np.ptp(trial[:, 0]) <= 0.3599:
                pts = trial
                break
        pts = _clamp_to_workspace(pts, table_z)
        # Small lateral drift velocity as it falls so the cone collapses asymmetrically into realistic folds.
        drift = rng.uniform(-0.18, 0.18, size=2)
        vel = np.zeros_like(pts, dtype=np.float32)
        vel[:, 0] = drift[0] * np.clip((pts[:, 2] - table_z) / 0.14, 0.0, 1.0)
        vel[:, 1] = drift[1] * np.clip((pts[:, 2] - table_z) / 0.14, 0.0, 1.0)
        settle_steps = 96

    return pts.astype(np.float32), vel, settle_steps


def gather_path(motion, seed):
    """Physically gather a flat shirt with both grippers, then release and withdraw.

    The solver owns the cloth throughout. Pinch points refer to the live body
    panel, leaving both cuffs free to be acquired again after the drop.
    """
    c = motion.c
    table_z = c.config["work_table"]["top_z_m"]
    ready = np.array(c.ready_xyz)
    rng = np.random.default_rng(seed)
    yield "ready", ready, 0.07, 0.25
    garment = c.cloth
    p = garment.points()
    # Leave the shoulder seam on the mat while bunching the body. Grabbing
    # too near the armpits drags one sleeve across the other on the lift.
    x = rng.uniform(0.543, 0.558)
    ids = [
        int(np.argmin(np.linalg.norm(garment.initial[:, :2] - [x, y], axis=1)))
        for y in (0.084, -0.084)
    ]
    ids.sort(key=lambda i: -p[i, 1])
    xy = p[ids, :2].copy()
    if xy[0, 1] - xy[1, 1] < 0.135 or p[ids, 2].max() > table_z + 0.015:
        raise ValueError("衣身抓点未铺开，请先展开平铺或重置 T 恤")

    def pose(pair, height):
        return np.column_stack((pair, np.full(2, table_z + height)))

    motion.pinch_hints.update(enumerate(ids))
    yield "approach", pose(xy, 0.128), 0.028, 0.12
    for margin in (0.048, 0.031, 0.021):
        yield "lower", pose(xy, margin), None, 0.09
    yield "pinch", pose(xy, 0.021), 0.0, 0.16
    # Raise the body, bring the two handfuls together along a skewed
    # diagonal and lower them over the centre. Keep open wrists apart.
    twist = rng.choice((-1, 1)) * rng.uniform(0.016, 0.033)
    cx = rng.uniform(0.692, 0.719)
    end = np.array([[cx + twist, 0.061], [cx - twist, -0.061]])
    for u in np.linspace(0, 1, 19)[1:]:
        blend = (1 - np.cos(np.pi * u)) / 2
        contact = xy * (1 - blend) + end * blend
        z = 0.021 + 0.048 * blend + 0.082 * np.sin(np.pi * u)
        yield "gather", pose(contact, z), None, 0.045
    yield "release", pose(end, 0.085), 0.024, 0.12
    # Stay clear above the pile instead of crossing to the lateral
    # ready pose and immediately coming back to the same pair of edges.
    hover = pose(end, 0.165)
    yield "retreat", hover, 0.05, 0.15
    yield "settle", hover, 0.036, 0.10
    before = garment.points()
    for _ in range(5):
        yield "settle", hover, None, 0.10
        after = garment.points()
        if np.percentile(np.linalg.norm(after - before, axis=1), 95) < 0.0015:
            break
        before = after
    obs = c.perception.observe()
    if not obs["on_table"] or obs["area_ratio"] > 0.83:
        raise ValueError("双臂未能将衣物收拢在桌面，请检查抓点")


def apply_scramble(cloth, level="L1", seed=None, table_z=0.75):
    """Apply a generated scramble pose & velocity directly to the GPU deformable cloth view."""
    import warp as wp

    if seed is None:
        from secrets import randbits

        seed = randbits(31)
    pts, vel, settle_steps = scramble_pose(
        cloth, level=level, seed=seed, table_z=table_z
    )
    p = cloth.view.get_simulation_nodal_positions()
    idx = wp.array([0], device=p.device, dtype=wp.uint32)
    cloth.view.set_simulation_nodal_positions(wp.array(pts[None], device=p.device), idx)
    cloth.view.set_simulation_nodal_velocities(
        wp.array(vel[None], device=p.device), idx
    )
    return {
        "level": level,
        "seed": seed,
        "settle_steps": settle_steps,
    }

"""Local surface measurements for the folded T-shirt, in the table frame."""

import numpy as np

# Camera top view has +X up and +Y to the left. The hem is on the far side.
CORNERS = ("hem_left", "hem_right", "fold_left", "fold_right")


def corner_peaks(points):
    """Return the highest cloth vertex within each 42 mm corner patch.

    The four original cut-pattern landmarks include cuffs tucked inside the
    shirt. Use the projected outline of the stack instead. Trim outliers
    before measuring, so one loose thread cannot displace a whole patch.
    """
    xy = points[:, :2]
    lo, hi = np.percentile(xy, (2, 98), axis=0)
    left = xy[:, 1] >= hi[1] - 0.042
    right = xy[:, 1] <= lo[1] + 0.042
    hem = xy[:, 0] >= hi[0] - 0.042
    fold = xy[:, 0] <= lo[0] + 0.042
    masks = np.stack((hem & left, hem & right, fold & left, fold & right))
    if not masks.any(axis=1).all():
        return None
    indices = np.where(masks, points[:, 2], -np.inf).argmax(axis=1)
    return points[indices]


def corner_heights_mm(points, table_z):
    peaks = corner_peaks(points)
    if peaks is None:
        return None
    return dict(zip(CORNERS, ((peaks[:, 2] - table_z) * 1000).tolist()))


def finishing_stroke(points, table_z, previous=None, hem_skew_signed_m=0.0):
    """Plan independent, short strokes on the two sides of the stack.

    Return one start XY, end XY and TCP height per wrist. The wrist on a
    flat side travels above the fabric so it cannot shear a finished seam.
    """
    peaks = corner_peaks(points)
    if peaks is None or points[:, 2].max() > table_z + 0.039:
        return None
    xy = points[:, :2]
    lo_xy, hi_xy = np.percentile(xy, (2, 98), axis=0)
    center = float(np.clip(np.median(xy[:, 1]), -0.065, 0.065))
    x_min = float(np.clip(lo_xy[0] + 0.012, 0.620, 0.740))
    x_max = float(np.clip(hi_xy[0] - 0.015, x_min + 0.04, 0.875))
    x_mid = 0.5 * (lo_xy[0] + hi_xy[0])
    starts, ends, heights, targets = [], [], [], []
    for i, sign in enumerate((1, -1)):
        # Include an interior ridge when it rises above both corner patches.
        side = points[(points[:, 1] - center) * sign >= 0.018]
        if not len(side):
            return None
        peak = side[side[:, 2].argmax()]
        corners = peaks[i::2]
        corner = corners[corners[:, 2].argmax()]
        if corner[2] >= peak[2] - 0.002:
            peak = corner
        height = peak[2] - table_z
        # Don't keep dragging the same material after a non-improving pass.
        retry = previous is not None and previous[i] is not None
        stalled = (
            retry and np.linalg.norm(previous[i][:2] - peak[:2]) < 0.022 and previous[i][2] - peak[2] < 0.001
        )
        # Once the stack is level, another contact can hook a free edge.
        # Require a larger residual ridge to justify a second stroke.
        threshold = 0.018 if retry else 0.016
        if height <= threshold or stalled:
            starts.append([x_mid, center + sign * 0.120])
            ends.append(starts[-1])
            heights.append(table_z + 0.075)
            targets.append(None)
            continue
        # The outboard pad lies beyond the TCP in X and towards the seam.
        # Keep the contact patch inboard and avoid pushing an already-leading hem further forward.
        x = np.clip(peak[0] - 0.014, x_min, x_max)
        y = np.clip(abs(peak[1] - center) - 0.012, 0.051, 0.086)
        side_leads = (hem_skew_signed_m * sign) > 0.003
        side_lags = (hem_skew_signed_m * sign) < -0.003
        if peak[0] < x_mid:
            dx = 0.0 if side_lags else -0.004
        elif side_leads:
            dx = -0.002
        else:
            dx = 0.003
        if abs(hem_skew_signed_m) > 0.009:
            # When the hem is already close to the skew limit, press vertically without lateral shear.
            starts.append([x, center + sign * y])
            ends.append([x, center + sign * y])
        else:
            # Never sweep outward in Y (which can push tucked sleeve cuffs past the 90 mm spec).
            starts.append([x - dx, center + sign * y])
            ends.append([x + dx, center + sign * y])
        heights.append(table_z + np.clip(0.034 + 0.17 * height, 0.036, 0.040))
        targets.append(peak.copy())
    if all(target is None for target in targets):
        return None
    return np.array(starts), np.array(ends), np.array(heights), targets

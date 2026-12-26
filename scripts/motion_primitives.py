"""Feedback-gated Cartesian waypoints for the PiPER arms (SI units)."""

import time
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation


class Motion:
    def __init__(self, c):
        self.c = c
        self.queue = deque()
        self.phase = self.name = self.error = None
        self.shirt = None
        self.shirt_finishes = 0
        self.repair = None
        self.fold_control = {}
        self.tension = None
        self.phase_epoch = 0
        self.inspection_passed = False
        self.descending_hem = False
        self.shirt_stage = None
        self.jog = None
        self.held = set()
        self.held_anchor = {}
        self.pinch_hints = {}
        self.manual_closures = {}
        self.last_pinch = {}
        self.elapsed = 0.0

    def release(self, i):
        if i in self.held:
            self.pinch_hints.pop(i, None)
            self.held_anchor.pop(i, None)
            self.c.stage.RemovePrim("/World/Pinch" + str(i))
            self.held.remove(i)

    def pinch(self, i):
        # Only material within the closed pad patch can be constrained. Anchor
        # at its measured position relative to the moving gripper rigid body.
        from pxr import Gf

        c = self.c
        if not c.cloth or i in self.held:
            return
        tcp, rot = c.ik.measured()
        gap = np.diff(c.measured()[i, 6:])[0]
        root = tcp[i] - rot[i].apply(c.ik.offset)
        pts = c.cloth.points()
        local = rot[i].inv().apply(pts - root)
        hint = self.pinch_hints.get(i)
        if hint is not None:
            patch = (
                (np.abs(local[:, 0]) < 0.022)
                & (np.abs(local[:, 1]) < 0.016)
                & (local[:, 2] > 0.105)
                & (local[:, 2] < 0.156)
            )
        else:
            patch = (
                (np.abs(local[:, 0]) < 0.014)
                & (np.abs(local[:, 1]) < 0.009)
                & (local[:, 2] > 0.11)
                & (local[:, 2] < 0.145)
            )
        hits = np.flatnonzero(patch)
        anchor = None
        if len(hits) and hint is not None:
            # Select the single sheet closest in rest coordinates to the target landmark so
            # multi-layer crumpled piles beneath the pads are never stapled together.
            rest = c.cloth.initial[:, :2]
            distances = np.linalg.norm(rest[hits] - rest[hint], axis=1)
            anchor = int(hits[distances.argmin()])
            # A nearby point in space can belong to the opposite panel. Do
            # not drag a torso layer when the intended edge slipped away.
            if float(distances.min()) > 0.033:
                hits = hits[:0]
                anchor = None
            else:
                hits = hits[np.linalg.norm(rest[hits] - rest[anchor], axis=1) <= 0.014]
                if self.shirt_stage == "sleeves":
                    # Constrain a short hinge on the actual cuff. Even
                    # when the lip doubles back, never pin the torso below it.
                    hits = hits[np.abs(rest[hits, 1]) > 0.160]
                    if len(hits):
                        y = abs(rest[hits, 1])
                        hits = hits[y >= y.max() - 0.004]
                        order = np.argsort(np.linalg.norm(rest[hits] - rest[hint], axis=1))
                        hits = hits[order[:2]]
                        anchor = int(hits[0])
                    else:
                        anchor = None
                elif rest[hint, 0] <= 0.54:
                    # A line grasp hinges freely as the hem turns over. A rigid
                    # rectangle here forces a second fold back under the hand.
                    hits = hits[rest[hits, 0] <= rest[hits, 0].min() + 0.003]
                    anchor = int(hits[np.argmin(np.linalg.norm(rest[hits] - rest[hint], axis=1))])
                    if self.shirt_stage == "unfold" and abs(rest[hint, 1]) >= 0.097:
                        # A turned corner must rotate around both axes as
                        # it comes out of the heap. Hinge at the tip.
                        hits = np.array([anchor])
        if self.shirt is not None and hint is None and len(hits) and float(np.abs(c.cloth.initial[hits, 1]).max()) > 0.145:
            # A cuff turns over about the seam. Constraining an entire
            # rectangle to the wrist resists this rotation and twists the
            # shoulder. Keep only the outer row actually between the pads.
            edge = np.abs(c.cloth.initial[hits, 1])
            hits = hits[edge >= edge.max() - 0.004]
            if len(hits) > 2:
                # When the cuff lip rolled under, several material rows
                # can occupy the same pad area. Hinge at a single exposed
                # point to let the rim rotate freely during the sleeve arc.
                tip = hits[np.argmax(pts[hits, 2])]
                hits = np.array([tip])
            if self.shirt_stage == "sleeves":
                hits = hits[np.abs(c.cloth.initial[hits, 1]) > 0.145]
                if len(hits):
                    anchor = int(hits[np.argmax(pts[hits, 2])])
        elif self.shirt_stage == "hem" and hint is None and len(hits):
            # Constrain the outermost row only. Constraining a rectangle to
            # the wrist prevents the free edge rotating through the half turn.
            edge = c.cloth.initial[hits, 0]
            hits = hits[edge <= edge.min() + 0.003]
        if self.shirt_stage == "sleeves" and anchor is None:
            # The cuff left the narrow gap. Do not pin a torso patch.
            hits = hits[:0]
        if self.shirt_stage == "hem" and len(hits) and anchor is None:
            anchor = int(hits[np.argmin(np.linalg.norm(pts[hits] - tcp[i], axis=1))])
        nearest = local[np.argmin(np.linalg.norm(local - [0, 0, 0.132], axis=1))]
        self.last_pinch[c.sides[i]] = {
            "gap_m": abs(float(gap)),
            "vertices": len(hits),
            "landmark_error_mm": round(float(distances.min()) * 1000, 1) if hint is not None and anchor is not None else None,
            "nearest_local_m": nearest.tolist(),
        }
        if abs(gap) > 0.023 or not len(hits):
            return
        prim = c.stage.DefinePrim("/World/Pinch" + str(i), "OmniPhysicsVtxXformAttachment")
        prim.GetRelationship("omniphysics:src0").SetTargets(["/World/Garment"])
        prim.GetRelationship("omniphysics:src1").SetTargets(
            [c.config["arms"][c.sides[i]]["prim_path"] + "/gripper_base"]
        )
        prim.GetAttribute("omniphysics:vtxIndicesSrc0").Set(hits.tolist())
        prim.GetAttribute("omniphysics:localPositionsSrc1").Set(
            [Gf.Vec3f(*map(float, p)) for p in local[hits]]
        )
        self.held.add(i)
        self.held_anchor[i] = anchor

    def manual_grip(self, indices):
        if not self.c.cloth:
            return
        for i in indices:
            opening = self.c.goal[i, 6] - self.c.goal[i, 7]
            self.manual_closures.pop(i, None)
            if opening > 0.03:
                self.release(i)
            elif opening <= 0.023 and i not in self.held:
                # Allow the pads to travel their full 35 mm at the limited drive rate.
                self.manual_closures[i] = self.c.steps + 240

    def stop(self, release=False):
        self.queue.clear()
        self.shirt = None
        self.shirt_stage = None
        self.tension = None
        self.pinch_hints.clear()
        self.jog = self.name = self.phase = None
        self.c.goal[:, :6] = self.c.target[:, :6]
        if release:
            self.c.goal[:, 6:] = self.c.target[:, 6:]
            self.manual_closures.clear()
            for i in tuple(self.held):
                self.release(i)

    def solve(self, i, p, q, pitches=(165, 150, 135, 120)):
        base = self.c.ik.bases[i][:3, 3]
        bearing = np.arctan2(p[1] - base[1], p[0] - base[0])
        for pitch in pitches:
            r = Rotation.from_euler("z", bearing) * Rotation.from_euler("y", pitch, degrees=True)
            try:
                return self.c.ik.solve(i, p, r, q)
            except ValueError:
                pass
        raise ValueError(f"Unreachable {self.c.sides[i]} TCP at {np.round(p, 3).tolist()}")

    def start(self, name, strokes, kind):
        # Each item is (index, start_xyz, end_xyz). Plan before claiming control.
        moves = deque()
        seed = self.c.measured()

        def add(label, points, grip=None):
            goal = {}
            for (i, _, _), p in zip(strokes, points):
                seed[i, :6] = self.solve(i, p, seed[i, :6])
                goal[i] = (seed[i, :6].copy(), grip.get(i) if isinstance(grip, dict) else grip, p.copy())
            moves.append((label, goal))

        start = np.array([s[1] for s in strokes])
        end = np.array([s[2] for s in strokes])
        dz = np.array([0, 0, 1.0])
        # Target the pad face; the fingertips extend 16 mm beyond the TCP.
        contact = start.copy()
        if self.c.cloth is not None:
            contact[:, 2] = np.maximum(contact[:, 2] + 0.017, 0.768)
        if kind == "hover":
            add("hover", start + 0.08 * dz)
        elif kind == "place":
            add("approach", start + 0.08 * dz)
            add("lower", contact)
            add("release", contact, 0.07)
            add("retreat", start + 0.095 * dz, 0.07)
        else:
            opening = 0.040 if name == "auto_fold_quarter" else 0.070
            if name == "auto_fold_quarter":
                contact[:, 2] = 0.768
            add("approach", start + 0.085 * dz, opening)
            add("lower", contact, opening)
            add("pinch", contact, 0.0)
            if kind == "pick":
                add("lift", start + 0.08 * dz, 0.0)
            else:
                dest = end.copy()
                if self.c.cloth:
                    dest[:, 2] = np.maximum(end[:, 2] + 0.030, 0.781)
                for u in np.linspace(0, 1, 13)[1:]:
                    pos = contact * (1 - u) + dest * u
                    pos[:, 2] += (
                        4
                        * u
                        * (1 - u)
                        * max(0.09, np.linalg.norm(end[:, :2] - start[:, :2], axis=1).max() * 0.47)
                    )
                    grip = 0.0
                    if name == "auto_fold_quarter":
                        # The receiving hand holds the far hem through the first part
                        # of the arc, then opens and clears the arriving wrist.
                        releasing = u >= 0.16
                        pos[0] = contact[0] + np.array([0, 0.070, 0.115]) if releasing else contact[0]
                        grip = {0: 0.07 if releasing else 0.0, 1: 0.0}
                        if u == 1:
                            dest[0] = pos[0]
                    add("fold" if self.c.cloth else "transfer", pos, grip)
                add("release", dest, 0.07)
                add("retreat", dest + 0.10 * dz, 0.07)
        self.stop()
        self.c.enter_manual()
        self.manual_closures.clear()
        self.phase_epoch = 0
        self.queue, self.name, self.error = moves, name, None
        self.next()

    def shirt_path(self):
        """Yield pairs of TCP waypoints, sampling the hem only after the sleeves settle."""

        from shirt_corners import finishing_stroke
        from shirt_repair import finish
        from shirt_sleeves import (
            cuff_state,
            flatten_sleeves,
            recover_cuffs,
            sleeve_plan,
        )
        from shirt_tension import HemControl, arc_samples, fold_geometry

        self.seat_spread_mm = [0.0, 0.0]

        table_z = self.c.config["work_table"]["top_z_m"]

        cloth = self.c.cloth
        heavy = cloth.fabric["name"] == "heavy"

        def hem_ends(points):
            # Inverted shirts swap the material IDs, but the left wrist
            # always handles the positive Y end of the seam.
            ends = [np.median(points[ids, :2], axis=0) for ids in (cloth.hem_left, cloth.hem_right)]
            return np.asarray(sorted(ends, key=lambda pos: -pos[1]))

        def pair(x, y):
            return np.array([[x, y], [x, -y]])

        def move(label, xy, z, width=None, dwell=0.075):
            return label, np.column_stack((xy, np.broadcast_to(z, (2,)))), width, dwell

        def fold(label, start, end, contact, landing, lift, count, spread=0.0):
            yield move("approach", start, 0.866, 0.026, 0.12)
            # Settle the wrist above the cloth before making contact. A single
            # rate-limited joint move from approach can rake the seam sideways.
            for margin in (0.022, 0.007):
                yield move("lower", start, contact + margin, dwell=0.075)
            yield move("lower", start, contact, dwell=0.12)
            if label == "hem":
                # A rolled hem can cover another sheet at the pick. Prefer
                # the outer material row on that side at the measured grip.
                p = cloth.points()
                for i, ids in enumerate(sides):
                    rim = p[ids]
                    if np.max(rim[:, 2]) > table_z + 0.007 or np.ptp(rim[:, 0]) > 0.012:
                        self.pinch_hints[i] = int(ids[np.argmin(np.linalg.norm(rim[:, :2] - start[i], axis=1))])
            elif label == "sleeves":
                # On an open sleeve use the closest contact in the narrow
                # pad patch. Hint the exposed rim only when it folds back.
                curl_thresh = 0.004 if heavy else 0.009
                for i, vid in enumerate(cuff_hints):
                    if curl[i] > curl_thresh or contact[i] > table_z + 0.026:
                        self.pinch_hints[i] = vid
            yield move("pinch_soft" if label == "sleeves" else "pinch", start, contact, 0.0, 0.15)
            if label == "sleeves" and not {0, 1}.issubset(self.held):
                # Do not launch a one-sided turn. Free the other wrist,
                # reacquire both edges from the new shape and try once.
                cuffs["pickup_retry"] = sorted({0, 1} - self.held)
                yield move("release", start, contact, 0.018, 0.08)
                yield move("retreat", start, contact + 0.043, 0.026, 0.09)
                self.pinch_hints.clear()
                updated = cloth.points()
                start, end, contact, hints, short = sleeve_plan(cloth, updated, table_z, cy0, sh_x)
                curl[:] = short
                self.pinch_hints.update(enumerate(hints))
                for margin in (0.029, 0.011, 0.0):
                    yield move("lower", start, contact + margin, dwell=0.09)
                yield move("pinch", start, contact, 0.0, 0.15)
            tension = HemControl(self, sides) if label == "hem" else None
            self.tension = tension
            seam_shift = np.zeros(2)
            if tension:
                phases = arc_samples(count)
            else:
                # Apply this to the *actual* pickup plan, including a retry.
                end[:, 0] += bias
                end[:, 1] -= np.array([1, -1]) * (0.5 * bias)
                phases = (1 - np.cos(np.linspace(0, np.pi, count + 1)[1:])) / 2
            for step, t in enumerate(phases, 1):
                if label == "sleeves" and step == count - 3:
                    # Estimate where each gripping seam will land from its
                    # measured offset while still clear of the torso. Ease
                    # a flared edge in before contact, never across its mate.
                    sign = np.array([1, -1])
                    grasp = cloth.points()[[self.held_anchor[i] for i in range(2)]]
                    remaining = (1 - phases[step - 2]) * (end[:, 1] - start[:, 1])
                    projected = (grasp[:, 1] + remaining - cy0) * sign
                    limit = np.maximum((end[:, 1] - cy0) * sign - 0.028, 0.0)
                    inward = np.clip(0.65 * (projected - 0.039), 0.0, limit)
                    cuffs["inward_mm"] = np.round(inward * 1000, 1).tolist()
                    seam_shift = sign * inward
                xy = (1 - t) * start + t * end
                if tension:
                    mark = {1: "pickup", count // 2 + 1: "apex", count - 2: "descent"}.get(step)
                    xy += tension.guide(t, mark)
                    # The transient correction persists during lowering.
                    # Cap common reach without changing the relative lead.
                    xy[:, 0] -= max(0.0, xy[:, 0].max() - 0.870)
                    arch = 4 * t * (1 - t)
                    if heavy and t > 0.5:
                        # Roll the free panel over the fold line before
                        # lowering it onto the already turned sleeves.
                        arch += 0.11 * np.sin(2 * np.pi * (t - 0.5)) ** 2
                    xy[:, 1] += np.array([1, -1]) * spread * arch
                else:
                    # Spread the correction across four waypoints; bring
                    # the release pose along with the last one.
                    xy[:, 1] -= seam_shift * max(0.0, 1 - (count - step) / 4)
                    if step == count:
                        end = xy
                    angle = step * np.pi / count
                    arch = np.sin(angle)
                    # Unroll a shortened edge on the initial lift. Remove
                    # the outward bias by the middle of the turn.
                    xy[:, 1] += np.array([1, -1]) * curl * 0.25 * max(0.0, np.sin(2 * angle)) * (t < 0.5)
                z = contact + (landing - contact) * t + lift * arch
                # A shared progress parameter switches both wrists back to
                # contact speed at the apex, regardless of shirt position.
                self.descending_hem = label == "hem" and t >= 0.5
                yield move(label, xy, z, dwell=0.05)
                if tension and step == count - 2:
                    for target, height in tension.approach(xy, z):
                        yield move("guide_fold", target, height, dwell=0.075)
            if tension:
                end = xy
                for end, height in tension.take_up(xy, z):
                    yield move("panel_draw", end, height, dwell=0.075)
                for unload in (False, True):
                    end, z = tension.seat(end, z, unload)
                    yield move("seat", end, z, dwell=0.10 if heavy else 0.125)
                self.seat_spread_mm = np.round((end[:, 1] - xy[:, 1]) * [1000, -1000], 2).tolist()
                # Open in place. Both pins come off on the same measured
                # opening in step(), before either wrist may rise.
                yield move("release", end, z, 0.018, 0.10)
                # Hold a narrow gap until both sets of fingers clear the
                # surface. A wide opening here pulls on a curled corner.
                if heavy:
                    # Keep the pads nearly closed until the rolled edge is clear.
                    yield move("retreat", end, z + 0.008, 0.005, 0.05)
                yield move("retreat", end, z + 0.018, 0.006, 0.075)
                tension.read("free")
                yield move("retreat", end, z + 0.041, 0.012, 0.08)
                yield move("retreat", end, 0.86, 0.036, 0.12)
                tension.read("clear")
                self.tension = None
            elif label == "sleeves":
                # Level both held rims over the torso before release.
                p = cloth.points()
                anchors = [self.held_anchor[i] for i in range(2)]
                height = p[anchors, 2] - table_z
                seat_z = np.clip(landing + np.clip(0.006 - height, -0.004, 0.003),
                                 table_z + 0.031, table_z + 0.041)
                yield move("seat", end, seat_z, dwell=0.10)
                # Keep a corrected landing while both fingers open. The
                # previous inward command must not be reissued on release.
                if "seat_relief_mm" in cuffs:
                    end = self.tcp_goal[:, :2].copy()
                yield move("release", end, seat_z, 0.018, 0.06)
                # The inward correction is for the loaded pinches only.
                # Restore the original wrist spacing as soon as both pins
                # release. Otherwise the bases can bind during the lift.
                clear = end.copy()
                clear[:, 1] += seam_shift
                if heavy:
                    # The bases may be deflected apart over the centreline.
                    # Lift from the *measured* spacing, never back towards
                    # the pinched target as the jaws come off the cuff.
                    sign = np.array([1, -1])
                    actual = self.c.ik.measured()[0][:, 1]
                    clear[:, 1] = sign * np.maximum(clear[:, 1] * sign, actual * sign)
                yield move("retreat", clear, seat_z + 0.022, 0.008, 0.075)
                yield move("retreat", clear + pair(0, 0.018), 0.86, 0.028, 0.12)
            else:
                yield move("release", end, landing, 0.034, 0.14)
                yield move("retreat", end, 0.86, dwell=0.42)

        def press(label, start, end, z, gap):
            # A returning wrist may have been waiting at the side of the
            # table. Use synchronized joint travel above both panels.
            yield move("approach", start, table_z + 0.112, gap)
            initial = hem_ends(cloth.points())
            initial_skew = abs(initial[0, 0] - initial[1, 0])
            skew_limit = max(0.010, initial_skew + 0.0015)
            if label == "smooth" and initial_skew > 0.008:
                skew_limit = min(0.0125, initial_skew + 0.0012)
            elif label == "corners" and initial_skew > 0.011:
                skew_limit = initial_skew + 0.001

            if label == "tuck":
                # A tucked rim is free to move. The central panel and the
                # two hem corners should stay put while clearing the cuff.
                panel = np.abs(cloth.initial[:, 1]) < 0.054
                panel_start = np.median(cloth.points()[panel, :2], axis=0)

            def slipped():
                pts = cloth.points()
                if label == "tuck":
                    shift = np.median(pts[panel, :2], axis=0) - panel_start
                    if np.linalg.norm(shift) > 0.004:
                        return True
                actual = hem_ends(pts)
                drift = np.linalg.norm(actual - initial, axis=1).max()
                limit = 0.002 if label == "smooth" else 0.0045
                return drift > limit or abs(actual[0, 0] - actual[1, 0]) > skew_limit

            xy = start
            margins = (0.016, 0.009, 0.006, 0.003, 0.0) if label == "smooth" else (0.016, 0.006, 0.0)
            for margin in margins:
                yield move(label, start, z + margin, dwell=0.075 if margin else 0.10)
                if slipped():
                    break
            else:
                for xy in np.linspace(start, end, 9)[1:]:
                    yield move(label, xy, z, dwell=0.05)
                    if slipped():
                        break
            yield move(label, xy, z + 0.026)
            yield move("retreat", xy, 0.86, dwell=0.35)

        self.shirt_stage = "sleeves"
        if self.name == "auto_fold_half":
            yield "ready", np.asarray(self.c.ready_xyz), 0.07, 0.35
        measured = cloth.points()
        hem = measured[cloth.hem, 0]
        self.fold_control["lip_mm"] = round(float(np.median(hem) - measured[:, 0].min()) * 1000, 2)
        torso_ids = np.flatnonzero(abs(cloth.initial[:, 1]) <= 0.109)
        cy0 = float(np.clip(np.median(measured[torso_ids, 1]), -0.060, 0.060))
        sh_x = float(np.clip(np.mean([measured[ids, 0].mean() for ids in cloth.shoulders]), 0.780, 0.875))
        sleeve_starts, sleeve_ends, z_pick, cuff_hints, curl = sleeve_plan(
            cloth, measured, table_z, cy0, sh_x
        )
        cuffs = self.fold_control["cuffs"] = {"shortening_mm": (curl * 1000).round(1).tolist()}
        # Leave a taut, straight panel alone. For a shortened torso carry
        # both free cuffs slightly towards the collar as they turn inward.
        # This compensates longitudinal slack before it sits under the hem.
        reach = sh_x - float(np.median(hem))
        bias = float(np.clip(0.55 * (0.312 - reach), 0, 0.004))
        cuffs["bias_mm"] = round(1000 * bias, 1)
        sleeve_lift = 0.049 - 0.5 * bias + (min(0.014, 0.35 * float(curl.max())) if heavy else 0.0)
        yield from fold("sleeves", sleeve_starts, sleeve_ends, z_pick, table_z + 0.038,
                        sleeve_lift, 18 if bias > 0.002 else 19)

        # The two cuffs must both have turned before the hem may cover
        # them. Avoid dragging an open sleeve across a finished panel.
        measured = cloth.points()
        cuffs["released"] = cuff_state(cloth, measured, table_z)
        if max(cuffs["released"]["reach_mm"]) >= 99:
            yield from recover_cuffs(self, table_z)
            measured = cloth.points()
        # On heavy fabric, collapse a tall (> 36 mm) sleeve loop strictly from
        # above its apex first; approaching from the side with a bearing offset
        # can hook inside the loop and pull it higher.
        if heavy:
            med_y = float(np.median(measured[:, 1]))
            for _ in range(2):
                cur_max = float(measured[:, 2].max())
                if not (table_z + 0.036 < cur_max <= table_z + 0.078):
                    break
                peak = measured[measured[:, 2].argmax()]
                arm_i = 0 if peak[1] >= med_y else 1
                px = float(np.clip(peak[0] - 0.002, 0.680, 0.855))
                py = float(np.clip(peak[1], -0.055 if arm_i == 0 else -0.240, 0.240 if arm_i == 0 else 0.055))
                ready_p = np.asarray(self.c.ready_xyz, dtype=float)
                for pz in (0.865, 0.825, 0.802, 0.786, 0.779):
                    pts_cmd = ready_p.copy()
                    pts_cmd[arm_i] = [px, py, pz]
                    yield "tuck", pts_cmd, {arm_i: 0.002, 1 - arm_i: 0.07}, 0.08 if pz > 0.780 else 0.20
                pts_cmd = ready_p.copy()
                pts_cmd[arm_i] = [px, py, 0.865]
                yield "retreat", pts_cmd, 0.07, 0.15
                measured = cloth.points()
                if float(measured[:, 2].max()) >= cur_max - 0.003:
                    break
        # A stamp helps a local peak on a flat base. On heavy fabric, flatten
        # sleeve bumps vertically BEFORE any lateral tuck sweep so the rim does
        # not collapse outward.
        flat_base = np.percentile(measured[:, 2], 95) < table_z + 0.008
        press_limit = 0.015 if heavy else (0.016 if flat_base else 0.019)
        cuff_cap = 96 if heavy else 88
        for flatten_pass in range(2 if heavy else 1):
            cur_peak = float(measured[:, 2].max())
            need_peak = table_z + (press_limit if flatten_pass == 0 else 0.018)
            if not (cur_peak > need_peak and cloth.metrics(points=measured)["cuff_offset_mm"] < cuff_cap):
                break
            yield from flatten_sleeves(self, table_z)
            measured = cloth.points()
            if float(measured[:, 2].max()) >= cur_peak - 0.0015:
                break
        # Closed-loop symmetric cuff tuck: sweep any slightly protruding cuff inboard without dragging torso.
        for tuck_pass in range(3):
            if heavy and float(measured[:, 2].max()) > table_z + 0.030:
                break
            cuff_pts = measured[cloth.cuffs]
            med_y = float(np.median(measured[:, 1]))
            cuff_off = np.abs(cuff_pts[:, 1] - med_y)
            # Leave clearance for the body to shift during the half turn.
            # It is much easier to move the cuff before it is covered.
            cuff_thresh = 0.082 if tuck_pass == 0 else 0.084
            if not (len(cuff_off) and float(cuff_off.max()) > cuff_thresh):
                break
            # When the front tip flares out, a wide gripper straddles
            # the exposed lip. Start a closed pad just outboard of the
            # actual tip while it is still on top, before the hem covers it.
            if float(cuff_off.max()) >= 0.088:
                starts = pair(sh_x - 0.070, 0.071) + [0, med_y]
                ends = starts.copy()
                heights = np.full(2, table_z + 0.066)
                for i, sign in enumerate((1, -1)):
                    offsets = (cuff_pts[:, 1] - med_y) * sign
                    k = offsets.argmax()
                    if offsets[k] < 0.084:
                        continue
                    distance = float(np.clip(offsets[k] - 0.070, 0.016, 0.031))
                    starts[i] = cuff_pts[k, :2] + [-0.015, 0.014 * sign]
                    starts[i, 0] = np.clip(starts[i, 0], 0.670, 0.834)
                    ends[i] = starts[i] + [-0.002, -distance * sign]
                    heights[i] = table_z + 0.032
                yield from press("tuck", starts, ends, heights, 0.006)
            else:
                active = int(cuff_pts[cuff_off.argmax(), 1] < med_y)
                sign = 1 - 2 * active
                x = np.clip(cuff_pts[cuff_off.argmax(), 0] - 0.010, 0.68, 0.85)
                starts = pair(x, 0.068) + [0, med_y]
                ends = starts.copy()
                starts[active, 1] = med_y + sign * (cuff_off.max() + 0.009)
                ends[active, 1] = med_y + sign * 0.065
                heights = np.array([0.788 if i == active else 0.83 for i in range(2)])
                yield from press("tuck", starts, ends, heights, 0.034)
            measured = cloth.points()
            if cloth.metrics(points=measured)["cuff_offset_mm"] >= cuff_off.max() * 1000 - 0.5:
                break
        med_y = float(np.median(measured[:, 1]))
        # A seated cuff has no free edge to push inwards. On a raised
        # double layer a second lateral pass can lift the first sleeve.
        # Keep the vertical peak correction available for tall ridges.
        seated = (self.name == "auto_gather_and_fold" and "pressed" in cuffs
                  and cloth.metrics(points=measured)["cuff_offset_mm"] <= 84)
        # Flatten a high underarm fold along -X before it can be trapped under the body.
        peak = measured[measured[:, 2].argmax()]
        if not seated and table_z + 0.020 < peak[2] < table_z + 0.033 and peak[0] >= 0.69:
            x = np.clip(peak[0] - 0.012, 0.720, 0.805)
            y = np.clip(abs(peak[1] - med_y), 0.058, 0.087)
            active = int(peak[1] < med_y)
            heights = np.full(2, table_z + 0.080)
            heights[active] = table_z + 0.038
            yield from press("tuck", pair(x + 0.008, y - 0.002) + [0, med_y],
                             pair(x - 0.008, y) + [0, med_y], heights, 0.034)
            measured = cloth.points()
        # If a sleeve is still bunched, tuck inward rather than stroking outward.
        peak = measured[measured[:, 2].argmax()]
        if not seated and table_z + 0.020 < peak[2] <= table_z + 0.033 and peak[0] >= 0.69:
            x = np.clip(peak[0] - 0.012, 0.720, 0.805)
            y_hi = np.clip(abs(peak[1] - med_y) + 0.008, 0.062, 0.092)
            y_lo = np.clip(y_hi - 0.020, 0.042, 0.070)
            heights = np.full(2, table_z + 0.080)
            heights[int(peak[1] < med_y)] = table_z + 0.037
            yield from press("tuck", pair(x, y_hi) + [0, med_y], pair(x - 0.004, y_lo) + [0, med_y], heights, 0.033)
            measured = cloth.points()
        # For a post-unfold shoulder/sleeve ear (> 26 mm; fresh shirts stay ~10-14 mm and skip this),
        # press STRICTLY VERTICALLY right onto the peak with CLOSED flat pads (width=0.002, never open
        # jaws that straddle the ridge!) so the ear flattens cleanly before hem folding.
        for _ in range(3):
            cur_max = float(measured[:, 2].max())
            if not (0.776 < cur_max <= 0.820):
                break
            peak = measured[measured[:, 2].argmax()]
            arm_i = 0 if peak[1] >= med_y else 1
            px = float(np.clip(peak[0] - 0.002, 0.680, 0.855))
            py = float(np.clip(peak[1], -0.055 if arm_i == 0 else -0.240, 0.240 if arm_i == 0 else 0.055))
            ready_p = np.asarray(self.c.ready_xyz, dtype=float)
            for pz in (0.858, 0.808, 0.788, 0.777):
                pts_cmd = ready_p.copy()
                pts_cmd[arm_i] = [px, py, pz]
                yield "tuck", pts_cmd, {arm_i: 0.002, 1 - arm_i: 0.07}, 0.09
            pts_cmd = ready_p.copy()
            pts_cmd[arm_i] = [px, py, 0.777]
            yield "tuck", pts_cmd, None, 0.22
            pts_cmd = ready_p.copy()
            pts_cmd[arm_i] = [px, py, 0.860]
            yield "retreat", pts_cmd, 0.07, 0.25
            measured = cloth.points()
            if float(measured[:, 2].max()) >= cur_max - 0.002:
                break
        if ("regrasp" not in cuffs and
                cloth.metrics(points=measured)["cuff_offset_mm"] >= 91):
            yield from recover_cuffs(self, table_z)
            measured = cloth.points()
        cuffs["before_hem"] = cuff_state(cloth, measured, table_z)
        if measured[:, 2].max() > table_z + 0.032:
            yield "settle", self.tcp_goal.copy(), None, 0.25
            measured = cloth.points()
            cuffs["before_hem"] = cuff_state(cloth, measured, table_z)
        if measured[:, 2].max() > table_z + 0.032:
            raise ValueError("肩部褶皱过高，请重新展开平铺后再整叠")
        if cloth.metrics()["cuff_offset_mm"] > 112:
            raise ValueError("袖口滑脱，请重新展开平铺后再整叠")
        # A rolled corner can be 15-25 mm behind the adjacent seam even
        # on a well spread shirt. Fit each pick to its local hem segment.
        left, right = hem_ends(measured)
        span = left - right
        if not 0.148 < np.linalg.norm(span) < 0.216 or span[1] < 0.90 * np.linalg.norm(span):
            raise ValueError("下摆偏斜或卷起，请重置衣物后重试")
        axis = span / np.linalg.norm(span)
        along = np.array([axis[1], -axis[0]])
        sides = sorted(
            (cloth.hem_left, cloth.hem_right), key=lambda ids: -np.median(measured[ids, 1])
        )
        starts = np.array([left, right]) + 0.005 * along
        # Grip closer to the two free tips when the seam lies straight.
        # Preserve at least 10 mm of material outboard of the target, and
        # keep the measured centre pick on a rolled or shortened patch.
        outward = np.array([axis, -axis])
        tip = np.array([np.max((measured[ids, :2] - mid) @ d)
                        for ids, mid, d in zip(sides, (left, right), outward)])
        pick_offset = np.clip(tip - 0.010, 0, 0.007)
        starts += pick_offset[:, None] * outward
        # Square the landing line to the shoulders / table Y axis rather than copying pre-fold tilt.
        shoulders = np.array([measured[ids, :2].mean(axis=0) for ids in cloth.shoulders])
        center = shoulders.mean(axis=0)
        center[0], arc_height, crease = fold_geometry(cloth, measured, starts, table_z)
        self.fold_control["crease_mm"] = round(crease * 1000, 1)
        self.fold_control["arc_height_mm"] = round(arc_height * 1000, 1)
        # The median of each hem patch is 18 mm inboard of the pattern edge.
        half_width = np.clip(np.linalg.norm(span) / 2 + 0.002, 0.089, 0.097)
        ends = np.array([[center[0], center[1] + half_width], [center[0], center[1] - half_width]])
        ends[:, 1] += [pick_offset[0], -pick_offset[1]]
        self.shirt_stage = "hem"
        # Measure only the outer row. A turned-up corner can sit above
        # the adjacent body panel, even with a square projected outline.
        edge_z = np.array([np.median(measured[ids, 2]) for ids in sides])
        hem_contact = table_z + 0.021 + np.clip(edge_z - table_z - 0.002, 0.0, 0.008)
        # Keep both wrists on one arc. Extra tension is only applied if
        # the measured edges have rolled in and narrowed the hem.
        spread = float(np.clip((0.182 - np.linalg.norm(span)) * 0.35, 0.004, 0.009))
        yield from fold("hem", starts, ends, hem_contact, table_z + 0.040, arc_height, 22, spread)

        def bimanual_stamp_iron(target_z, trigger_mm, trigger_p95_mm=99.0):
            """Symmetric bimanual vertical open-pad press ONLY on residual >trigger_mm puffs
            inboard of the free hem (>= 45 mm clearance from hem edge, +/-60 mm inboard of cuffs):
            zero horizontal shear, presses both sides evenly so the opposite corner never tips up,
            and aborts immediately if hem skew grows; completely skipped when already within spec."""
            cur_pts = cloth.points()
            if (
                float((cur_pts[:, 2].max() - table_z) * 1000.0) <= trigger_mm
                and float((np.percentile(cur_pts[:, 2], 95) - table_z) * 1000.0) <= trigger_p95_mm
            ):
                return
            xy = cur_pts[:, :2]
            lo_xy, hi_xy = np.percentile(xy, (2, 98), axis=0)
            cy_s = float(np.clip(np.median(xy[:, 1]), -0.065, 0.065))
            x_back = float(np.clip(hi_xy[0] - 0.045, 0.695, 0.825))
            x_front = float(np.clip(lo_xy[0] + 0.022, 0.650, x_back - 0.015))

            def cur_skew_mm(p_arr):
                return float(
                    abs(np.median(p_arr[cloth.hem_left, 0]) - np.median(p_arr[cloth.hem_right, 0])) * 1000.0
                )

            for _ in range(2):
                cur_pts = cloth.points()
                cur_peak_mm = float((cur_pts[:, 2].max() - table_z) * 1000.0)
                cur_p95_mm = float((np.percentile(cur_pts[:, 2], 95) - table_z) * 1000.0)
                if cur_peak_mm <= 18.2 and cur_p95_mm <= 11.2:
                    break
                skew_before = cur_skew_mm(cur_pts)
                pk = cur_pts[cur_pts[:, 2].argmax()]
                px = float(np.clip(pk[0] - 0.006, x_front, x_back))
                py_off = float(np.clip(abs(pk[1] - cy_s), 0.052, 0.066))
                stamp_xy = pair(px, py_off) + [0, cy_s]
                for pz in (0.858, 0.810, 0.794, target_z):
                    yield move("corners", stamp_xy, pz, 0.036, 0.08)
                yield move("corners", stamp_xy, target_z, None, 0.24)
                # Opening in contact with a folded stack can hook a corner.
                yield move("retreat", stamp_xy, 0.822, None, 0.12)
                yield move("retreat", stamp_xy, 0.860, 0.07, 0.22)
                nxt = cloth.points()
                if cur_skew_mm(nxt) > max(12.2, skew_before + 1.8):
                    break
                if float(nxt[:, 2].max()) >= float(cur_pts[:, 2].max()) - 0.001 and float(
                    np.percentile(nxt[:, 2], 95)
                ) >= float(np.percentile(cur_pts[:, 2], 95)) - 0.0008:
                    break

        self.shirt_stage = "smooth"
        # Press in the direction of the free edge without dragging tucked sleeves outward.
        pts = cloth.points()
        if pts[:, 2].max() > 0.805:
            raise ValueError("翻折后布料隆起过高，请重置衣物后重试")
        # A free edge is still moving after a short retreat. Only a raised
        # stack needs time to relax before deciding whether to press it.
        for _ in range(3):
            if pts[:, 2].max() <= table_z + 0.020 and np.percentile(pts[:, 2], 95) <= table_z + 0.012:
                break
            yield "settle", self.tcp_goal.copy(), None, 0.10
            settled = cloth.points()
            drift = np.linalg.norm(settled - pts, axis=1)
            pts = settled
            if np.percentile(drift, 95) < 0.0005:
                break
        if heavy:
            from shirt_repair import press_layers

            yield from press_layers(self, table_z)
            yield from finish(self)
            return
        # Avoid dragging both hands across a level torso to treat one
        # free lip. The edge routine can work directly on the high patch.
        top = pts[pts[:, 2].argmax()]
        if (top[2] > table_z + 0.020 and top[0] > np.median(pts[:, 0]) + 0.035
                and abs(top[1] - np.median(pts[:, 1])) > 0.065
                and np.percentile(pts[:, 2], 95) <= table_z + 0.012):
            yield from finish(self)
            return
        edge = pts[cloth.hem]
        cx = np.clip(np.median(edge[:, 0]), 0.755, 0.875)
        cy = np.clip(np.median(edge[:, 1]), -0.065, 0.065)
        left_x, right_x = hem_ends(pts)[:, 0]
        if pts[:, 2].max() > table_z + 0.020 or np.percentile(pts[:, 2], 95) > table_z + 0.012:
            start = pair(cx - 0.048, 0.050) + [0, cy]
            end = pair(cx - 0.025, 0.065) + [0, cy]
            if abs(left_x - right_x) > 0.004:
                # A symmetric sweep can push a leading hem further ahead.
                lead = int(left_x < right_x)
                end[lead] = start[lead]
            yield from press("smooth", start, end, 0.7915, 0.034)
        pts = cloth.points()
        previous = None
        for _ in range(1 if self.name == "auto_gather_and_fold" else 2):
            # Leave residual local faults to the measured repair pass.
            p95_mm = float((np.percentile(pts[:, 2], 95) - table_z) * 1000)
            if pts[:, 2].max() <= table_z + 0.020 and p95_mm <= 12:
                break
            left_x, right_x = hem_ends(pts)[:, 0]
            hem_skew_signed = float(left_x - right_x)
            plan = finishing_stroke(pts, table_z, previous, hem_skew_signed)
            if plan is None:
                break
            start, end, height, previous = plan
            yield from press("corners", start, end, height, 0.033)
            pts = cloth.points()
        # Finish only a remaining high spot. Do not disturb a level stack.
        yield from bimanual_stamp_iron(0.784, trigger_mm=20, trigger_p95_mm=12)
        yield from finish(self)

    def _relieve_sleeve_seat(self, tcp, q):
        """Back off persistent inward loading once, with both edges still held."""
        cuffs = self.fold_control.get("cuffs")
        if (self.shirt_stage != "sleeves" or self.phase != "seat"
                or self.elapsed < (0.15 if self.c.cloth.fabric["name"] == "heavy" else 0.5)
                or self.held != {0, 1} or not cuffs or "seat_relief_mm" in cuffs):
            return
        sign = np.array([1, -1])
        residual = (tcp[:, 1] - self.tcp_goal[:, 1]) * sign
        # Both wrists must be close to the tabletop and deflected outwards.
        # A missed grasp or an unreachable vertical target stays a fault.
        top = self.c.config["work_table"]["top_z_m"]
        if (min(residual) < 0.010 or max(residual) < 0.018 or max(residual) > 0.035
                or min(tcp[:, 2]) < top + 0.010 or max(tcp[:, 2]) > top + 0.045
                or max(abs(tcp[:, 0] - self.tcp_goal[:, 0])) > 0.012):
            return
        unload = np.clip(residual - 0.013, 0.002, 0.009)
        target = self.tcp_goal.copy()
        target[:, 1] += sign * unload
        try:
            angles = [self.solve(i, p, q[i, :6], (135, 120, 150, 165)) for i, p in enumerate(target)]
        except ValueError:
            cuffs["seat_relief_mm"] = None
            return
        # Change drive setpoints only. Keep the existing speed, measured
        # arrival criterion, timeout and synchronous release interlock.
        self.c.goal[:, :6] = angles
        self.tcp_goal = target
        cuffs["seat_relief_mm"] = np.round(1000 * unload, 1).tolist()

    @property
    def fast_shirt(self):
        return self.shirt is not None and self.name in (
            "auto_gather_and_fold", "auto_unfold_and_fold", "auto_fold_half"
        )

    @property
    def airborne(self):
        # Let the hem settle around the hinge during the descent. If the
        # wrists outrun the fabric there, a standing crease gets trapped.
        return (self.phase in ("align", "sleeves", "gather", "hem")
                and self.tcp_goal[:, 2].min() > self.c.config["work_table"]["top_z_m"] + 0.050
                and (self.phase != "hem" or not self.descending_hem))

    def _sync_release(self):
        """For a seated seam, wait for both pads to crack open before lifting."""
        return (self.tension is not None or self.shirt_stage == "sleeves"
                or (self.shirt_stage == "unfold" and self.tcp_goal[:, 2].max() <= 0.790))

    def next(self):
        if self.shirt is not None:
            try:
                label, points, gap, self.dwell = next(self.shirt)
                # Keep the pads clear but near the next grasp during
                # free travel. Always open fully for standalone checks
                # and final inspection. Never shorten a contact move.
                if label in ("approach", "retreat", "ready", "verify_flat", "settle") and not self.held:
                    if label != "verify_flat" or self.name != "auto_unfold_flatten":
                        if isinstance(gap, dict):
                            gap = {i: min(w, 0.036) if w is not None else None for i, w in gap.items()}
                        elif gap is not None:
                            gap = min(gap, 0.036)
                    if label in ("ready", "retreat"):
                        self.dwell = min(self.dwell, 0.15)
                if self.fast_shirt:
                    # Dwell begins after measured arrival. Intermediate arc
                    # points need one feedback tick, not a stop at each point.
                    if label in ("ready", "retreat", "approach", "repair_hover", "repair_lift"):
                        self.dwell = min(self.dwell, 0.05)
                    elif label in ("pinch", "pinch_soft", "lower"):
                        self.dwell = min(self.dwell, 0.075 if label != "lower" else 0.05)
                    elif label == "verify_flat":
                        self.dwell = 0.125
                    elif label in ("tuck", "smooth", "corners", "repair_press", "repair_sweep"):
                        # Preserve explicit bottom compression holds (>= 0.15 s)
                        # so damped thick knit relaxes before pad lift.
                        if label in ("tuck", "corners", "repair_press") and self.dwell >= 0.15:
                            self.dwell = min(self.dwell, 0.22)
                        else:
                            self.dwell = min(self.dwell, 0.05)
                q = self.c.measured()
                goals = {
                    i: (
                        self.solve(
                            i,
                            p,
                            q[i, :6],
                            (115, 105, 125, 95, 135, 85) if p[2] > 0.98 else (135, 120, 150, 165),
                        ),
                        gap.get(i) if isinstance(gap, dict) else gap,
                        p,
                    )
                    for i, p in enumerate(points)
                }
                self.queue.append((label, goals))
            except StopIteration:
                if self.name in ("auto_fold_half", "auto_unfold_and_fold", "auto_gather_and_fold"):
                    self.shirt_finishes += 1
                self.shirt = None
                self.shirt_stage = None
            except ValueError as exc:
                if self.name in ("auto_fold_half", "auto_unfold_and_fold", "auto_gather_and_fold"):
                    self.shirt_finishes += 1
                self.error = str(exc)
                self.c.dataset.reset()
                self.stop(True)
                return
        if not self.queue:
            self.phase = self.name = None
            return
        self.phase, goals = self.queue.popleft()
        self.active = list(goals)
        if (
            self.phase == "fold"
            and self.name == "auto_fold_quarter"
            and goals[0][1] == 0.0
            and 0 in self.held
        ):
            # Record the actual pose where the supporting pads seated against
            # the table. Hold that pose until the receiving hand releases.
            q = self.c.target[0, :6].copy()
            tcp = self.c.ik.measured()[0][0]
            goals[0] = (q, 0.0, tcp)
        self.elapsed = self.settled = 0.0
        self.tcp_goal = np.stack([item[2] for item in goals.values()])
        if self.fast_shirt and self.airborne:
            self.dwell = min(self.dwell, 0.025)
        for i, (q, grip, _) in goals.items():
            self.c.goal[i, :6] = q
            if grip is not None:
                self.c.goal[i, 6:] = [grip / 2, -grip / 2]
            deferred = self.phase == "release" and self._sync_release()
            if grip is not None and grip > 0.014 and not deferred:
                self.release(i)

    def command(self, path, d):
        c = self.c
        if path == "/stop_macro":
            self.stop(True)
            return {"ok": True}
        if path == "/velocity_jog":
            i = c.sides.index(d["arm"])
            vel = np.asarray(d["xyz_m_s"], float)
            yaw = float(d.get("yaw_rad_s", 0))
            if (
                vel.shape != (3,)
                or not np.isfinite([*vel, yaw]).all()
                or max(abs(vel)) > 0.16
                or abs(yaw) > 1
            ):
                raise ValueError("Velocity outside limits")
            if not (vel.any() or yaw):
                self.stop()
                c.enter_manual()
                return {"ok": True}
            if self.jog is None or self.jog[0] != i:
                self.stop()
                c.enter_manual()
                p, r = c.ik.measured()
                self.jog_pose = p[i].copy(), r[i]
            self.jog = (i, vel, yaw, time.monotonic() + 0.25)
            return {"ok": True}
        if path == "/pixel_target":
            p = c.views.pixel(d["camera"], d["u"], d["v"])
            i = int(p[1] < 0) if d["arm"] == "auto" else c.sides.index(d["arm"])
            self.start(d["action"], [(i, p, p)], d["action"])
            return {"xyz_m": p.tolist(), "arm": c.sides[i]}
        if path == "/fold_stroke":
            strokes = []
            for row in d["strokes"]:

                def point(key, row=row):
                    if key + "_uv" in row and row[key + "_uv"] is not None:
                        return c.views.pixel(row.get("camera", d.get("camera", "head")), *row[key + "_uv"])
                    return np.asarray(row[key + "_xyz"], float)

                p, end = point("start"), point("end")
                i = int(p[1] < 0) if row["arm"] == "auto" else c.sides.index(row["arm"])
                strokes.append((i, p, end))
            if not c.cloth or not 1 <= len(strokes) <= 2 or len({s[0] for s in strokes}) != len(strokes):
                raise ValueError("Select a separate cloth stroke for each participating arm")
            self.start("fold_stroke", strokes, "fold")
            return {"strokes": [[i, p.tolist(), e.tolist()] for i, p, e in strokes]}
        name = d["name"]
        if name == "auto_pick_cube_to_bucket" and c.props:
            p, _, bin_pos = c.props.get_world_poses()[0].numpy()
            self.start(name, [(1, p + 0.001 * np.eye(3)[2], bin_pos + [0, 0, 0.145])], "transfer")
        elif c.cloth and name in ("auto_unfold_flatten", "auto_unfold_and_fold", "auto_gather_and_fold") and c.cloth.is_shirt:
            import secrets

            from garment_scrambler import gather_path
            from garment_unfold import unfold_path

            perception = c.perception
            if name == "auto_gather_and_fold":
                if not perception.observe()["canonical"]:
                    raise ValueError("双臂揉团需从平铺的衣物开始，请先展开或重置")
                seed = d.get("seed")
                c.preparation = {"level": "ARM", "seed": secrets.randbits(31) if seed is None else seed}
            elif not c.preparation:
                c.preparation = {}
            else:
                c.preparation.pop("flat", None)
                c.preparation.pop("regrasp", None)
            self.stop(True)
            c.enter_manual()
            self.name, self.error = name, None
            self.phase_epoch = c.steps
            self.fold_control = {}

            def pipeline():
                if name == "auto_gather_and_fold":
                    self.shirt_stage = "gather"
                    yield from gather_path(self, c.preparation["seed"])
                self.shirt_stage = "unfold"
                initial = perception.observe()
                c.preparation["initial"] = {"area": initial["area_ratio"], "peak_mm": initial["peak_mm"]}
                for retry in (False, True):
                    self.shirt_stage = "unfold"
                    yield from unfold_path(self, perception, regrasp=retry)
                    self.shirt_stage = "verify_flat"
                    # Inspect from the raised withdrawal pose, then go
                    # directly to the cuffs without a detour via home.
                    above = name == "auto_gather_and_fold" and self.tcp_goal[:, 2].min() >= 0.85
                    pose = self.tcp_goal.copy() if above else np.asarray(c.ready_xyz)
                    yield "verify_flat", pose, 0.07, 0.50 if name == "auto_gather_and_fold" else 0.8
                    obs = perception.observe()
                    if retry or not obs["on_table"] or c.preparation.get("level") != "L2":
                        break
                    # A ridge on a short torso can be trapped under both
                    # sleeves. Build in margin before folding a heavy drop.
                    low_coverage = obs["area_ratio"] < 0.91 and obs["peak_mm"] > 14
                    if not (low_coverage or obs["cuff_inward_sides"] or not obs["flat_checks"]["spread"]):
                        break
                    c.preparation["regrasp"] = {
                        "area": obs["area_ratio"], "peak_mm": obs["peak_mm"],
                        "tucked": obs["cuff_inward_sides"],
                    }
                c.preparation["flat"] = {
                    "area": obs["area_ratio"], "peak_mm": obs["peak_mm"], "yaw_deg": obs["yaw_deg"],
                    "tucked": obs["cuff_inward_sides"], "passed": obs["canonical"],
                    "checks": {"on_table": obs["on_table"], **obs["flat_checks"]},
                    "edge_clearance_mm": obs["edge_clearance_mm"],
                }
                if not obs["canonical"]:
                    missing = []
                    if not obs["on_table"]:
                        missing.append("下摆越过桌沿" if obs["edge_clearance_mm"] < -1 else "衣物未稳放在桌面")
                    if obs["area_ratio"] < 0.82:
                        missing.append("展开面积不足")
                    if obs["peak_mm"] > 22:
                        missing.append(f"褶皱高 {obs['peak_mm']:.1f} mm")
                    for key, label in (("aligned", "衣身偏斜"), ("centered", "衣身偏离中心"), ("sleeves_open", "袖口内卷")):
                        if not obs["flat_checks"][key]:
                            missing.append(label)
                    raise ValueError("、".join(missing) + "，请重试「展开平铺」")
                if name != "auto_unfold_flatten":
                    yield from self.shirt_path()

            self.shirt = pipeline()
            self.next()
        elif c.cloth and name == "auto_fold_half" and c.config["cloth_asset"] == "tshirt_flat":
            if not c.perception.observe()["canonical"]:
                raise ValueError("请先展开平铺，或选择「从当前状态展开并整叠」")
            self.stop(True)
            c.enter_manual()
            self.name, self.error = name, None
            self.phase_epoch = c.steps
            self.fold_control = {}
            self.shirt = self.shirt_path()
            self.next()
        elif c.cloth and name == "auto_fold_half":
            near_l, near_r, far_l, far_r = c.cloth.metrics()["corners"]
            # Land just inside the opposing hem so the free corners settle on the table.
            offset = np.array([0.027, 0, 0])
            self.start(name, [(0, far_l, near_l + offset), (1, far_r, near_r + offset)], "fold")
        elif c.cloth and name == "auto_fold_quarter":
            if c.config["cloth_asset"] == "tshirt_flat":
                raise ValueError("短袖 T 恤不支持方巾式再折，请使用「T 恤整叠」")
            pts = c.cloth.points()
            x = np.quantile(pts[:, 0], [0.22, 0.78])
            y = np.quantile(pts[:, 1], [0.10, 0.90])

            def closest(a, b):
                return pts[np.argmin(np.linalg.norm(pts[:, :2] - [a, b], axis=1))]

            receiver = closest(x[1], y[1])
            moving = closest(float(x.mean()), y[0])
            landing = closest(float(x.mean()), y[1] - 0.018)
            self.start(name, [(0, receiver, receiver), (1, moving, landing)], "fold")
        else:
            raise ValueError("Macro unavailable for current task")
        return {"macro": name}

    def step(self, dt):
        c = self.c
        if self.jog:
            i, vel, yaw, until = self.jog
            if time.monotonic() > until:
                self.stop()
            elif c.steps % 6 == 0:
                measured = c.ik.measured()[0][i]
                pos, rot = self.jog_pose
                lead = pos + 6 * dt * vel - measured
                # Integrate the commanded velocity despite steady gravity deflection,
                # limiting the lead if the arm encounters an obstruction.
                pos = measured + lead * min(1.0, 0.035 / max(np.linalg.norm(lead), 1e-9))
                rot = Rotation.from_euler("z", 6 * dt * yaw) * rot
                try:
                    c.goal[i, :6] = c.ik.solve(i, pos, rot, c.goal[i, :6])
                    self.jog_pose = pos, rot
                except ValueError as exc:
                    self.stop()
                    self.error = str(exc)
        if not self.phase:
            if self.manual_closures and c.steps % 3 == 0 and c.mode == "manual":
                q = c.measured()
                for i, deadline in tuple(self.manual_closures.items()):
                    if q[i, 6] - q[i, 7] <= 0.023:
                        self.pinch(i)
                    if i in self.held or c.steps >= deadline:
                        del self.manual_closures[i]
            return
        self.elapsed += dt
        if (c.steps - self.phase_epoch) % 3:
            return
        q = c.measured()
        err = np.abs(q[self.active] - c.goal[self.active])
        # Targets must have reached the drive even when a grasped rigid object
        # prevents full finger closure.
        arm_tolerance = 0.15 if self.phase in ("lower", "pinch", "pinch_soft", "release") else 0.065
        drives_arrived = np.abs(c.target[self.active] - c.goal[self.active]).max() < 0.003
        near = drives_arrived and err[:, :6].max() < arm_tolerance
        if drives_arrived and not near and c.cloth and self.shirt is None:
            # A hand holding a hem against the table can sustain joint deflection
            # while its TCP remains at the requested contact point.
            tcp = c.ik.measured()[0][self.active]
            near = bool(
                np.all(
                    (np.linalg.norm(tcp - self.tcp_goal, axis=1) < 0.017)
                    | (err[:, :6].max(axis=1) < arm_tolerance)
                )
            )
        if drives_arrived and self.shirt is not None:
            tcp = c.ik.measured()[0]
            if self.phase == "fling":
                tolerance = 0.050
            elif self.phase in ("approach", "retreat") and not self.held:
                # Clearance waypoints only. Contact still requires settling
                # on the subsequent lower / pinch waypoint.
                tolerance = 0.028
            elif self.phase in ("smooth", "corners") and self.tcp_goal[:, 2].min() <= 0.82:
                tolerance = 0.025
            else:
                tolerance = 0.030 if self.tcp_goal[:, 2].min() < 0.805 else 0.018
            near = np.all(np.linalg.norm(tcp - self.tcp_goal, axis=1) < tolerance)
            if not near and self.phase == "seat":
                self._relieve_sleeve_seat(tcp, q)
        if drives_arrived and self.name == "auto_fold_quarter" and self.phase == "fold":
            tcp = c.ik.measured()[0]
            # Only the moving wrist traces the fold. Once the supporting wrist
            # clears the hem its precise XY no longer constrains this waypoint.
            receiver_clear = 0 in self.held or (
                tcp[0, 2] >= c.config["work_table"]["top_z_m"] + 0.08 and q[0, 6] - q[0, 7] > 0.027
            )
            near = receiver_clear and np.linalg.norm(tcp[1] - self.tcp_goal[1]) < 0.017
        if self.phase in ("pinch", "pinch_soft") and c.cloth:
            pinchers = [i for i in self.active if c.goal[i, 6] - c.goal[i, 7] <= 0.023]
            for i in pinchers:
                if q[i, 6] - q[i, 7] <= 0.023:
                    self.pinch(i)
            if self.phase == "pinch_soft" and pinchers and self.elapsed < 1.2:
                near = near and np.all(q[pinchers, 6] - q[pinchers, 7] <= 0.021)
        if self.phase == "release":
            releasers = [i for i in self.active if c.goal[i, 6] - c.goal[i, 7] > 0.014]
            if releasers:
                sync = self._sync_release()
                if sync and self.held and np.all(q[releasers, 6] - q[releasers, 7] >= 0.004):
                    if self.tension:
                        self.tension.read("unclamp")
                    for i in releasers:
                        self.release(i)
                    # Clear the top layer vertically while finishing the
                    # opening. Spreading both jaws on the stack rakes the lip.
                    self.next()
                    return
                target_gap = min(float(c.goal[i, 6] - c.goal[i, 7]) for i in releasers)
                min_gap = min(0.024, max(0.012, target_gap - 0.008))
                near = near and np.all(q[releasers, 6] - q[releasers, 7] > min_gap)
        self.settled = self.settled + 3 * dt if near else 0.0
        dwell = (
            self.dwell if self.shirt is not None else (0.20 if self.phase in ("pinch", "release") else 0.075)
        )
        # A zero dwell means depart as soon as the TCP arrives. Without
        # the arrival check the fast stroke used to last just one update.
        if near and (self.settled >= dwell or (self.phase == "inspect" and self.inspection_passed)):
            if self.phase in ("pinch", "pinch_soft"):
                pinchers = [i for i in self.active if c.goal[i, 6] - c.goal[i, 7] <= 0.023]
                for i in pinchers:
                    self.pinch(i)
                if self.phase == "pinch" and c.cloth and any(i not in self.held for i in pinchers):
                    if self.shirt is not None and self.name in ("auto_fold_half", "auto_unfold_and_fold", "auto_gather_and_fold"):
                        self.shirt_finishes += 1
                    self.error = "Fabric outside closed pads: " + str(self.last_pinch)
                    c.dataset.reset()
                    self.stop(True)
                    return
            self.next()
        elif self.elapsed > 7:
            if self.shirt is not None and self.name in ("auto_fold_half", "auto_unfold_and_fold", "auto_gather_and_fold"):
                self.shirt_finishes += 1
            c.dataset.reset()
            tcp = c.ik.measured()[0][self.active]
            self.error = f"Tracking timeout in {self.phase}, TCP errors (m) {np.linalg.norm(tcp - self.tcp_goal, axis=1).round(3).tolist()}"
            self.stop(True)

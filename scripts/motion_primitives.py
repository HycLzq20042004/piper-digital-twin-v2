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
        self.jog = None
        self.held = set()
        self.manual_closures = {}
        self.last_pinch = {}
        self.elapsed = 0.0

    def release(self, i):
        if i in self.held:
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
        patch = (
            (np.abs(local[:, 0]) < 0.014)
            & (np.abs(local[:, 1]) < 0.009)
            & (local[:, 2] > 0.11)
            & (local[:, 2] < 0.145)
        )
        hits = np.flatnonzero(patch)
        nearest = local[np.argmin(np.linalg.norm(local - [0, 0, 0.132], axis=1))]
        self.last_pinch[c.sides[i]] = {
            "gap_m": abs(float(gap)),
            "vertices": len(hits),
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
        self.jog = self.name = self.phase = None
        self.c.goal[:, :6] = self.c.target[:, :6]
        if release:
            self.c.goal[:, 6:] = self.c.target[:, 6:]
            self.manual_closures.clear()
            for i in tuple(self.held):
                self.release(i)

    def solve(self, i, p, q):
        base = self.c.ik.bases[i][:3, 3]
        bearing = np.arctan2(p[1] - base[1], p[0] - base[0])
        for pitch in (165, 150, 135, 120):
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
        self.queue, self.name, self.error = moves, name, None
        self.next()

    def next(self):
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
        for i, (q, grip, _) in goals.items():
            self.c.goal[i, :6] = q
            if grip is not None:
                self.c.goal[i, 6:] = [grip / 2, -grip / 2]
            if grip is not None and grip > 0.03:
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
        elif c.cloth and name == "auto_fold_half":
            near_l, near_r, far_l, far_r = c.cloth.metrics()["corners"]
            # Land just inside the opposing hem so the free corners settle on the table.
            offset = np.array([0.027, 0, 0])
            self.start(name, [(0, far_l, near_l + offset), (1, far_r, near_r + offset)], "fold")
        elif c.cloth and name == "auto_fold_quarter":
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
        if c.steps % 3:
            return
        q = c.measured()
        err = np.abs(q[self.active] - c.goal[self.active])
        # Targets must have reached the drive even when a grasped rigid object
        # prevents full finger closure.
        arm_tolerance = 0.15 if self.phase in ("lower", "pinch", "release") else 0.065
        drives_arrived = np.abs(c.target[self.active] - c.goal[self.active]).max() < 0.003
        near = drives_arrived and err[:, :6].max() < arm_tolerance
        if drives_arrived and not near and c.cloth:
            # A hand holding a hem against the table can sustain joint deflection
            # while its TCP remains at the requested contact point.
            tcp = c.ik.measured()[0][self.active]
            near = bool(
                np.all(
                    (np.linalg.norm(tcp - self.tcp_goal, axis=1) < 0.017)
                    | (err[:, :6].max(axis=1) < arm_tolerance)
                )
            )
        if drives_arrived and self.name == "auto_fold_quarter" and self.phase == "fold":
            tcp = c.ik.measured()[0]
            # Only the moving wrist traces the fold. Once the supporting wrist
            # clears the hem its precise XY no longer constrains this waypoint.
            receiver_clear = 0 in self.held or (
                tcp[0, 2] >= c.config["work_table"]["top_z_m"] + 0.08 and q[0, 6] - q[0, 7] > 0.027
            )
            near = receiver_clear and np.linalg.norm(tcp[1] - self.tcp_goal[1]) < 0.017
        if self.phase == "pinch" and c.cloth:
            for i in self.active:
                if q[i, 6] - q[i, 7] <= 0.023:
                    self.pinch(i)
        if self.phase == "release":
            near = near and np.all(q[self.active, 6] - q[self.active, 7] > 0.027)
        self.settled = self.settled + 3 * dt if near else 0.0
        if self.settled >= (0.20 if self.phase in ("pinch", "release") else 0.075):
            if self.phase == "pinch":
                for i in self.active:
                    self.pinch(i)
                if c.cloth and any(i not in self.held for i in self.active):
                    self.error = "Fabric outside closed pads: " + str(self.last_pinch)
                    c.dataset.reset()
                    self.stop(True)
                    return
            self.next()
        elif self.elapsed > 7:
            c.dataset.reset()
            tcp = c.ik.measured()[0][self.active]
            self.error = f"Tracking timeout in {self.phase}, TCP errors (m) {np.linalg.norm(tcp - self.tcp_goal, axis=1).round(3).tolist()}"
            self.stop(True)

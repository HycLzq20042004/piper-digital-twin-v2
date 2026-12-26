"""Isaac Sim 6.2 runtime for the local four-arm PiPER workstation."""

import argparse
import os
import queue
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Controller:
    def __init__(self, config, bridge, views, stage, contacts):
        import numpy as np
        from isaacsim.core.experimental.prims import Articulation, RigidPrim

        self.np = np
        self.bridge = bridge
        self.views = views
        arms = config["arms"]
        self.sides = ("left", "right")
        paths = [arms[s]["prim_path"] for s in self.sides]
        self.config, self.stage = config, stage
        self.cloth = None
        self.perception = None
        self.preparation = None
        self.settle_until = 0
        # Rear teaching handles have their own fixed bases, drives and telemetry.
        # Only the front grippers participate in the offline task and data stream.
        self.masters = Articulation(
            [config["master_arms"][s]["prim_path"] + "/Geometry/base_link" for s in self.sides]
        )
        self.master_ids = [self.masters.dof_names.index(f"joint{i}") for i in range(1, 9)]
        drive = arms["drives_si"]
        self.masters.set_dof_gains(drive["stiffness"], drive["damping"], dof_indices=self.master_ids)
        self.masters.set_dof_position_targets(np.zeros((2, 8), dtype=np.float32), dof_indices=self.master_ids)
        self.arm = Articulation(paths)
        self.ids = [self.arm.dof_names.index(f"joint{i}") for i in range(1, 9)]
        self.arm.set_dof_gains(drive["stiffness"], drive["damping"], dof_indices=self.ids)
        self.arm.set_dof_gains([900, 900], [12, 12], dof_indices=self.ids[6:])
        self.arm.set_dof_max_efforts([15, 15], dof_indices=self.ids[6:])
        self.normal_damping = drive["damping"][4]
        self.normal_v = self.arm.get_dof_max_velocities().numpy().copy()
        limits = self.arm.get_dof_limits(dof_indices=self.ids)
        self.lo, self.hi = (v.numpy() for v in limits)
        self.zero = np.tile(arms["initial_joints_rad_or_m"], (2, 1)).astype(np.float32)
        self.target = self.zero.copy()
        self.arm.set_dof_position_targets(self.target, dof_indices=self.ids)
        props = config["props"]
        keys = ["red_cube", "test_ball", "green_bucket"]
        self.prop_names = [props[k]["prim_name"] for k in keys]
        self.props = (
            RigidPrim(["/World/Environment/Props/" + n for n in self.prop_names])
            if config["task_preset"] == "rigid_pick_place"
            else None
        )
        heights = [props["red_cube"]["size_xyz_m"][2] / 2, props["test_ball"]["radius_m"], 0]
        top = config["work_table"]["top_z_m"]
        self.initial_xyz = [[*props[k]["xy_m"], top + h + 0.0005] for k, h in zip(keys, heights)]
        self.home = "idle"
        self.steps = 0
        self.step_times = deque(maxlen=240)
        self.source = dict.fromkeys(self.sides)
        from ik_solver import Kinematics
        from recording import Recorder

        self.ik = Kinematics(stage, paths, arms["tcp_offset_local_m"], self.lo, self.hi)
        self.recorder = Recorder()
        self.contacts = contacts
        self.mode = "idle"
        self.goal = self.target.copy()
        self.rate = np.array([1.2] * 6 + [0.02, 0.02])
        self.transit_rate = np.array([2.0] * 6 + [0.02, 0.02])
        self.fling_rate = np.array([3.2] * 6 + [0.02, 0.02])
        # Simulation-only automatic shirt moves. Keep manual, home, UDP,
        # recording playback and rigid manipulation on their original limits.
        thick = config.get("shirt_material") == "heavy"
        self.shirt_rates = {
            "travel": np.array([3.7 if thick else 3.2] * 6 + [0.065, 0.065]),
            "vertical": np.array([2.5 if thick else 2.2] * 6 + [0.050, 0.050]),
            "close": np.array([1.2] * 6 + [0.055, 0.055]),
            "carry": np.array([1.7] * 6 + [0.02, 0.02]),
        }
        self.ready_xyz = [[0.61, 0.30, top + 0.20], [0.61, -0.30, top + 0.20]]
        mast = config["robot_chassis"]
        self.stand = Articulation(mast["prim_path"] + "/Geometry/footprint/body_Link")
        self.stand_ids = [self.stand.dof_names.index("camera_stand_" + str(i) + "_joint") for i in (1, 2)]
        self.stand_origin = np.array([mast["camera_lift_m"], mast["camera_pitch_rad"]])
        self.stand_goal = self.stand_origin.copy()
        self.stand_command = self.stand_origin.copy()
        from dataset_recorder import DatasetRecorder
        from motion_primitives import Motion
        from task_judge import Judge

        self.motion, self.dataset, self.judge = Motion(self), DatasetRecorder(), Judge()
        self.dataset.enabled = os.getenv("PIPER_AUTO_COLLECT", "1") == "1"
        self.fold_history = deque(maxlen=20)
        self.last_shirt_finish = 0
        self.shirt_started = None
        self.cycle_cost = {}
        self.last_packet = 0.0
        self.allow_idle_replay = not os.getenv("PIPER_CONTROL_TOKEN")

    def selected(self, arm):
        return [0, 1] if arm == "both" else [self.sides.index(arm)]

    def leave_home(self):
        if self.mode == "homing":
            self.arm.set_dof_gains(
                dampings=self.normal_damping,
                indices=self.home_ids,
                dof_indices=[self.ids[4]],
                update_default_gains=False,
            )
            self.arm.set_dof_max_velocities(self.normal_v)
            self.home = "interrupted"

    def enter_manual(self):
        self.leave_home()
        self.views.for_replay(False)
        if self.mode != "manual":
            self.goal[:] = self.target
        self.mode = "manual"
        self.bridge.take()

    def set_manual(self, path, data):
        from scipy.spatial.transform import Rotation
        from wire import MIRROR

        np = self.np
        active = self.selected(data["arm"])
        i = active[0]
        goal = self.goal.copy() if self.mode == "manual" else self.target.copy()
        if path == "/gripper":
            h = data["opening_m"] / 2
            goal[active, 6:] = [h, -h]
        elif path == "/joints":
            h = data["gripper_m"] / 2
            goal[i] = [*data["joints_rad"], h, -h]
        elif path == "/pose_preset":
            for a in active:
                goal[a, :6] = self.ik.solve(
                    a, self.ready_xyz[a], Rotation.from_euler("y", 135, degrees=True), self.measured()[a, :6]
                )
                goal[a, 6:] = [0.035, -0.035]
        else:
            p, r = self.ik.measured()
            ee = data["frame"] == "ee"
            if path == "/cartesian_jog":
                d = data["delta_xyz_m"]
                pos = p[i] + (r[i].apply(d) if ee else d)
                turn = Rotation.from_euler("xyz", data["delta_rpy_rad"])
                rot = r[i] * turn if ee else turn * r[i]
            else:
                d = data["xyz_m"]
                turn = Rotation.from_euler("xyz", data["rpy_rad"])
                pos, rot = (p[i] + r[i].apply(d), r[i] * turn) if ee else (d, turn)
            goal[i, :6] = self.ik.solve(i, pos, rot, self.measured()[i, :6])
        if data.get("mirror_other"):
            goal[1 - i] = goal[i]
            goal[1 - i, :6] *= MIRROR
        if np.any(goal < self.lo - 1e-5) or np.any(goal > self.hi + 1e-5):
            raise ValueError("Command exceeds joint limits")
        self.enter_manual()
        self.goal = np.clip(goal, self.lo, self.hi)
        if path == "/pose_preset":
            self.contacts.alarms = 0
            self.contacts.last_pair = []
        return {"ok": True, "control_mode": self.mode, "goal": self.goal.tolist()}

    def visual(self, preset):
        from pxr import UsdShade

        cfg = self.config["visual_presets"][preset]
        room = "/World/Room/"
        light = self.stage.GetPrimAtPath(room + "Window")
        light.GetAttribute("inputs:colorTemperature").Set(float(cfg["temperature_k"]))
        light.GetAttribute("inputs:intensity").Set(float(cfg["intensity"]))
        for light_name, key in (("DomeLight", "dome"), ("OverheadSoftLight", "overhead")):
            source = self.stage.GetPrimAtPath("/World/Environment/Lighting/" + light_name)
            source.GetAttribute("inputs:intensity").Set(float(cfg[key]))
        mat = UsdShade.Material.Get(self.stage, room + cfg["mat"])
        UsdShade.MaterialBindingAPI(self.stage.GetPrimAtPath(room + "Mat")).Bind(mat)
        self.config["visual_preset"] = preset

    def measured(self):
        return self.arm.get_dof_positions(dof_indices=self.ids).numpy().copy()

    def _recheck_fold(self, metrics=None, cloth=None):
        """Recheck an uninterrupted physical gather after 180 free steps.

        A new motion cancels the observation. A later reset must never turn
        a previous miss into a pass. Keep the original timing and verdict.
        """
        if not self.fold_history or self.fold_history[-1].get("post_check") != "pending":
            return
        row = self.fold_history[-1]
        if metrics is None:
            self.fold_history[-1] = {**row, "post_check": "interrupted"}
            if self.dataset.source == "macro" and not self.dataset.done:
                self.dataset.reset()
        elif self.steps >= row["finish_step"] + 180:
            passed = bool(metrics["task_success"] and metrics["retracted"] and not self.motion.held)
            self.fold_history[-1] = {
                **row, "passed": passed, "post_check": "confirmed" if passed else "drift",
                "post_step": self.steps,
                "checks": metrics.get("shirt_checks"),
                "finish_p95_mm": row["p95_mm"], "finish_peak_mm": row["peak_mm"],
                "finish_cuff_mm": row["cuff_mm"], "finish_skew_mm": row["skew_mm"],
                "peak_mm": metrics.get("peak_height_mm"), "p95_mm": cloth["height_p95_mm"],
                "cuff_mm": cloth["cuff_offset_mm"], "skew_mm": cloth["hem_skew_mm"],
            }

    def _capture_metrics(self, metrics):
        """Never send a provisional or rebounded success to the HDF5 writer."""
        if not self.judge.shirt_requested or self.motion.name or self.dataset.source != "macro":
            return metrics
        last = self.fold_history[-1] if self.fold_history else {}
        if last.get("post_check") == "pending":
            return {**metrics, "task_success": False}
        if not metrics["task_success"] or last.get("post_check") in ("interrupted", "drift"):
            self.dataset.reset()
            return None
        return metrics

    def command(self, path, data):
        np = self.np
        if path in ("/macro", "/scramble_cloth") and (self.motion.name or self.motion.jog):
            raise ValueError("请先中断正在执行的动作")
        if path in ("/macro", "/scramble_cloth", "/fold_stroke", "/pixel_target") and self.steps < self.settle_until:
            raise ValueError("衣物正在落桌，请稍候")
        if path in ("/pixel_target", "/fold_stroke", "/macro", "/stop_macro", "/velocity_jog"):
            if self.views.replaying and path in ("/pixel_target", "/fold_stroke"):
                from isaacsim.core.rendering_manager import RenderingManager

                self.views.for_replay(False)
                for _ in range(3):
                    RenderingManager.render()
                    self.views.capture(self.bridge)
                    if "head" in self.views.calibration and "overview" in self.views.calibration:
                        break
            issued = time.monotonic()
            result = self.motion.command(path, data)
            self._recheck_fold()
            if path == "/macro" and self.motion.shirt is not None:
                from task_judge import Judge

                self.dataset.reset()
                self.judge = Judge()
                self.shirt_started = (issued, self.steps, data["name"])
                self.cycle_cost = {"solver_s": 0.0, "camera_s": 0.0, "renders": 0}
                self.motion.repair = None
                self.motion.inspection_passed = False
                if data["name"] == "auto_unfold_flatten":
                    self.judge.unfold_requested = True
                else:
                    self.judge.shirt_requested = True
            elif path == "/macro":
                self.judge.shirt_requested = False
                self.judge.unfold_requested = False
                if self.motion.shirt_finishes != self.last_shirt_finish:
                    self.shirt_started = (issued, self.steps, data["name"])
                    self.cycle_cost = {"solver_s": 0.0, "camera_s": 0.0, "renders": 0}
            elif path == "/fold_stroke" and self.cloth and self.config["cloth_asset"] == "tshirt_flat":
                self.judge.shirt_requested = True
                self.judge.unfold_requested = False
            if path == "/macro" and data["name"] == "auto_fold_quarter":
                self.judge.quarter_requested = True
                if self.dataset.done:
                    self.dataset.reset()
            if path == "/stop_macro":
                self.dataset.reset()
            elif path == "/macro" and data["name"] == "auto_unfold_flatten":
                # Standalone unfold/flatten does not auto-write a folding episode.
                self.dataset.reset()
            elif (path != "/velocity_jog" or self.motion.jog) and not self.motion.error:
                self.dataset.begin(
                    "macro" if path == "/macro" else "manual" if path == "/velocity_jog" else "click"
                )
            return result
        if path == "/toggle_auto_collect":
            self.dataset.enabled = data["enabled"]
            if not self.dataset.enabled:
                self.dataset.reset()
            return {"enabled": self.dataset.enabled}
        if path in (
            "/reset_props",
            "/scramble_cloth",
            "/smooth_home",
            "/prepare_replay",
            "/joints",
            "/cartesian_jog",
            "/move_tcp",
            "/gripper",
            "/pose_preset",
        ):
            self._recheck_fold()
            if self.motion.name or self.motion.jog:
                self.motion.stop(release=path in ("/reset_props", "/scramble_cloth", "/smooth_home", "/prepare_replay"))
        if path in ("/reset_props", "/scramble_cloth", "/prepare_replay"):
            self.motion.stop(release=True)
            self.dataset.reset()
            from task_judge import Judge

            self.judge = Judge()
            self.motion.error = None
            self.motion.repair = None
            self.motion.fold_control = {}
            self.preparation = None
            self.settle_until = 0
        if path == "/smooth_home" or (path == "/pose_preset" and data["preset"] == "home"):
            if self.motion.held:
                self.motion.stop(release=True)
            self.leave_home()
            self.home_ids = self.selected(data.get("arm", "both"))
            self.views.for_replay(False)
            self.mode = "homing"
            self.goal[:] = self.target
            self.start = self.measured()
            delta = np.abs(self.zero - self.start)
            self.duration = np.maximum(
                3, np.maximum(1.5 * delta[:, :6].max(axis=1) / 0.85, 1.5 * delta[:, 6:].max(axis=1) / 0.02)
            )
            self.elapsed = self.stable = 0.0
            self.arm.set_dof_gains(
                dampings=60.0, indices=self.home_ids, dof_indices=[self.ids[4]], update_default_gains=False
            )
            self.arm.set_dof_max_velocities(
                [0.85] * 6 + [0.02] * 2, indices=self.home_ids, dof_indices=self.ids
            )
            self.home = "returning"
        elif path in ("/pose_preset", "/gripper", "/cartesian_jog", "/joints", "/move_tcp"):
            result = self.set_manual(path, data)
            self.dataset.begin("manual")
            if path in ("/gripper", "/joints", "/pose_preset"):
                self.motion.manual_grip([0, 1] if data.get("mirror_other") else self.selected(data["arm"]))
            return result
        elif path == "/camera_stand":
            self.stand_goal[:] = [data["lift_m"], data["pitch_rad"]]
        elif path == "/record_start":
            return self.recorder.start(self.measured())
        elif path == "/record_stop":
            return self.recorder.stop()
        elif path == "/end_replay":
            self.views.for_replay(False)
            if self.mode == "replay":
                self.mode = "idle"
                self.goal[:] = self.target
                self.bridge.take()
        elif path == "/scramble_cloth":
            if not self.cloth or not self.cloth.is_shirt:
                raise ValueError("仅短袖 T 恤场景支持随机揉乱")
            # Clear both arms out to ready pose before spawning a lifted crumpled garment so
            # grippers hovering over the mat never impale or snag the falling cloth.
            tcp = self.ik.measured()[0]
            if float(np.min(np.abs(tcp[:, 1]))) < 0.24 or float(np.min(tcp[:, 2])) < 0.93:
                from scipy.spatial.transform import Rotation

                ready_q = self.target.copy()
                for a in (0, 1):
                    ready_q[a, :6] = self.ik.solve(
                        a, self.ready_xyz[a], Rotation.from_euler("y", 135, degrees=True), self.measured()[a, :6]
                    )
                    ready_q[a, 6:] = [0.035, -0.035]
                ready_q = np.clip(ready_q, self.lo, self.hi).astype(np.float32)
                self.enter_manual()
                self.goal[:] = ready_q
                self.target[:] = ready_q
                self.arm.set_dof_positions(ready_q, dof_indices=self.ids)
                self.arm.set_dof_velocities(np.zeros_like(ready_q), dof_indices=self.ids)
                self.arm.set_dof_position_targets(ready_q, dof_indices=self.ids)
            from garment_scrambler import apply_scramble

            info = apply_scramble(
                self.cloth,
                level=data.get("level", "L1"),
                seed=data.get("seed"),
                table_z=self.config["work_table"]["top_z_m"],
            )
            self.settle_until = self.steps + info["settle_steps"]
            self.preparation = dict(info)
            return {"ok": True, **info}
        elif path == "/reset_props":
            if self.cloth:
                self.cloth.reset()
                return {"ok": True}
            self.props.set_world_poses(self.initial_xyz, [[1, 0, 0, 0]] * 3)
            self.props.set_velocities([[0, 0, 0]] * 3, [[0, 0, 0]] * 3)
            pos, rot = self.props.get_world_poses()
            lin, ang = self.props.get_velocities()
            return {
                name: {"position": p, "orientation": q, "linear": v, "angular": w}
                for name, p, q, v, w in zip(
                    self.prop_names, *(a.numpy().tolist() for a in (pos, rot, lin, ang))
                )
            }
        elif path == "/visual_preset":
            self.visual(data["preset"])
        elif path == "/overview_preset":
            self.views.set_preset(data["preset"])
        elif path == "/stream_mode":
            self.views.set_mode(data["mode"])
        elif path == "/prepare_replay":
            if self.home == "returning":
                raise ValueError("Home in progress")
            self.bridge.take()
            self.mode = "replay"
            self.views.for_replay(True)
            self.goal[:] = self.target
            if data["mode"] == "right_only":
                self.goal[0] = self.zero[0]
        else:
            raise ValueError("Unknown action")
        return {"ok": True}

    def step(self, dt):
        np = self.np
        self.steps += 1
        self.step_times.append(time.monotonic())
        packets = self.bridge.take(self.mode)
        if np.any(self.stand_command != self.stand_goal):
            self.stand_command += np.clip(
                self.stand_goal - self.stand_command, -np.array([0.2, 0.55]) * dt, np.array([0.2, 0.55]) * dt
            )
            self.stand.set_dof_position_targets(
                [self.stand_command - self.stand_origin], dof_indices=self.stand_ids
            )
        if self.mode == "homing":
            self.elapsed += dt
            u = np.minimum(1, self.elapsed / self.duration)[:, None]
            planned = self.start + u * u * (3 - 2 * u) * (self.zero - self.start)
            self.goal[self.home_ids] = planned[self.home_ids]
            if self.elapsed >= self.duration[self.home_ids].max():
                error = np.abs(self.measured() - self.zero)[self.home_ids]
                speed = np.abs(self.arm.get_dof_velocities(dof_indices=self.ids).numpy())[self.home_ids]
                ok = (
                    error[:, :6].max() < np.deg2rad(1)
                    and error[:, 6:].max() < 0.002
                    and speed[:, :6].max() < 0.05
                    and speed[:, 6:].max() < 0.005
                )
                self.stable = self.stable + dt if ok else 0.0
                if self.stable >= 1 or self.elapsed >= 10:
                    self.leave_home()
                    self.home = "complete" if self.stable >= 1 else "timeout"
                    self.mode = "idle"
        elif packets and self.mode != "manual":
            for i, side in enumerate(self.sides):
                if side in packets:
                    packet = packets[side]
                    incoming = "replay" if packet["source"].startswith("replay") else "udp_live"
                    if self.mode not in ("idle", incoming) or (
                        self.mode == "idle" and incoming == "replay" and not self.allow_idle_replay
                    ):
                        continue
                    self._recheck_fold()
                    self.mode = incoming
                    self.last_packet = time.monotonic()
                    half = packet["gripper_opening_m"] / 2
                    self.goal[i] = np.clip([*packet["joints_rad"], half, -half], self.lo[i], self.hi[i])
                    self.source[side] = packet["source"]
        if (
            self.mode == "udp_live" or (self.mode == "replay" and self.allow_idle_replay)
        ) and time.monotonic() - self.last_packet > 0.5:
            self.mode = "idle"
        self.motion.step(dt)
        delta = self.goal - self.target
        if np.any(delta):
            rate = self.fling_rate if self.motion.phase == "fling" else self.rate
            transit = self.motion.shirt is not None and (
                self.motion.phase in ("ready", "approach", "settle", "repair_hover", "repair_check", "check_edges")
                or (self.motion.phase in ("corners", "tuck") and
                    self.motion.tcp_goal[:, 2].min() > self.config["work_table"]["top_z_m"] + 0.085)
            )
            if self.motion.fast_shirt:
                phase = self.motion.phase
                if not self.motion.held and (transit or phase in ("verify_flat", "inspect")):
                    rate = self.shirt_rates["travel"]
                elif phase in ("lower", "retreat", "repair_lift") and not self.motion.held:
                    rate = self.shirt_rates["vertical"]
                elif phase in ("pinch", "pinch_soft") or (phase == "release" and not self.motion.held):
                    rate = self.shirt_rates["close"]
                elif self.motion.airborne:
                    rate = self.shirt_rates["carry"]
            elif transit and not self.motion.held:
                rate = self.transit_rate
            increment = np.clip(delta, -rate * dt, rate * dt)
            if transit:
                # Land the joints together. Independently saturating each one
                # can sweep the hand through the shirt before the descent.
                duration = np.max(np.abs(delta[:, :6]) / rate[:6], axis=1, keepdims=True)
                increment[:, :6] = delta[:, :6] * (dt / np.maximum(dt, duration))
            self.target += increment
            self.arm.set_dof_position_targets(self.target, dof_indices=self.ids)

    def advance(self, dt, physics_step, render=None, fabric=False):
        """Run the same control, solver and inspection clocks in both runtimes."""
        self.step(dt)
        # Four streams at 15 simulated Hz in an unrecorded shirt macro.
        # Retain 20 Hz for RGB-D collection and manual interaction.
        period = 7 if self.views.replaying else 6
        if self.motion.shirt is not None and not self.dataset.enabled and not self.recorder.file:
            period = 8
        render_due = render is not None and self.steps % period == 0
        profile = self.shirt_started is not None
        if profile:
            before = time.monotonic()
        physics_step(update_fabric=fabric and render_due)
        if profile:
            self.cycle_cost["solver_s"] += time.monotonic() - before
        if self.recorder.file:
            self.recorder.advance(dt, self.measured())
        if render_due:
            if profile:
                before = time.monotonic()
            render()
            self.views.capture(self.bridge)
            if profile:
                self.cycle_cost["camera_s"] += time.monotonic() - before
                self.cycle_cost["renders"] += 1
        if self.steps % 6 == 0:
            self.publish()

    def publish(self):
        q = self.measured()
        tcp, rot = self.ik.measured()
        mast = self.stand.get_dof_positions(dof_indices=self.stand_ids).numpy()[0] + self.stand_origin
        prop_xyz, bucket_rotation = self.np.empty((0, 3)), None
        if self.props:
            from scipy.spatial.transform import Rotation

            positions, orientations = self.props.get_world_poses()
            prop_xyz = positions.numpy()
            bucket_rotation = Rotation.from_quat(orientations.numpy()[2, [1, 2, 3, 0]])
        # Geometry and landmarks must describe the same PhysX sample. Read
        # deformable vertices back from the GPU only once per publication.
        nodes = self.cloth.points() if self.cloth else None
        cloth = self.cloth.metrics(points=nodes) if self.cloth else None
        obs = self.perception.observe(points=nodes, metrics=cloth) if self.perception and cloth else None
        velocity = self.props.get_velocities()[0].numpy() if self.props else None
        now = self.steps / 120.0
        metrics = self.judge.evaluate(now, cloth, q, tcp, prop_xyz, velocity, self.config, bucket_rotation, obs=obs)
        if self.preparation and self.steps >= self.settle_until and "initial" not in self.preparation and self.preparation.get("level") != "ARM":
            self.preparation["initial"] = {"area": obs["area_ratio"], "peak_mm": obs["peak_mm"]}
        if self.motion.phase == "inspect":
            self.motion.inspection_passed = bool(metrics["task_success"])
        if (self.motion.shirt is not None and self.motion.phase != "inspect") or (
            self.preparation and (not (self.judge.unfold_requested or self.judge.shirt_requested) or self.motion.error)
        ):
            # A retraction between two strokes must not commit a successful episode.
            self.judge.since = now
            metrics["task_success"] = False
        elif self.motion.shirt is not None or self.motion.error:
            # Accumulate the stability window during inspection, but only
            # report and save a pass once both wrists have finished moving.
            metrics["task_success"] = False
        if self.motion.shirt_stage:
            # Projected area shrinks both when gathering and when folding.
            # Show the actual operation instead of counting a heap as 95% done.
            stages = ["sleeves", "hem", "smooth", "repair", "inspect"]
            if self.motion.name != "auto_fold_half":
                stages = ["unfold", "verify_flat"] + stages
            if self.motion.name == "auto_gather_and_fold":
                stages.insert(0, "gather")
            if self.motion.name == "auto_unfold_flatten":
                stages = stages[:2]
            metrics["task_progress"] = (stages.index(self.motion.shirt_stage) + 0.5) / len(stages)
        elif self.preparation and (self.motion.error or not self.preparation.get("flat")):
            metrics["task_progress"] = 0.0
        elapsed = cycle_steps = macro = None
        if self.shirt_started is not None:
            started, first_step, macro = self.shirt_started
            elapsed = round(time.monotonic() - started, 1)
            cycle_steps = self.steps - first_step
            if self.motion.shirt is None:
                self.shirt_started = None
        feedback = self.motion.fold_control
        fold_snapshot = {**feedback, "samples": list(feedback.get("samples", ()))}
        if "compression" in feedback:
            fold_snapshot["compression"] = list(feedback["compression"])
        for key in ("cuffs", "corner_draw", "shoulder_draw"):
            if key in feedback:
                fold_snapshot[key] = dict(feedback[key])
        repair = self.motion.repair
        if repair is not None:
            repair = {**repair, "passes": list(repair["passes"])}
        self._recheck_fold(metrics, cloth)
        if self.motion.shirt_finishes != self.last_shirt_finish:
            self.last_shirt_finish = self.motion.shirt_finishes
            corners = cloth.get("corner_heights_mm")
            prep = self.preparation or {}
            accepted = bool(metrics["task_success"] and not self.motion.error)
            pending = accepted and macro == "auto_gather_and_fold"
            self.fold_history.append({
                "macro": macro,
                "level": prep.get("level"),
                "seed": prep.get("seed"),
                "flat": prep.get("flat", {}).get("passed", False) if prep else None,
                "error": self.motion.error,
                "passed": accepted and not pending,
                "finish_step": self.steps, "passed_at_finish": accepted,
                "post_check": "pending" if pending else None,
                "checks": metrics.get("shirt_checks"),
                "arc_height_mm": feedback.get("arc_height_mm"),
                "hinge_mm": feedback.get("hinge_mm"),
                "air_draw_mm": feedback.get("air_draw_mm"),
                "spread_mm": feedback.get("spread_mm"),
                "elapsed_s": elapsed,
                "physics_steps": cycle_steps,
                "cost": {k: round(v, 3) for k, v in self.cycle_cost.items()},
                "seat_spread_mm": repair["seat_spread_mm"] if repair else None,
                "repair_count": len(repair["passes"]) if repair else 0,
                "recoil_mm": self.motion.fold_control.get("recoil_mm"),
                "slip_mm": feedback.get("slip_mm"),
                "vertical_mm": feedback.get("vertical_mm"),
                "relief_mm": feedback.get("relief_mm"),
                "float_mm": feedback.get("float_mm"),
                "compression": fold_snapshot.get("compression"),
                "lip_mm": self.motion.fold_control.get("lip_mm"),
                "cuff_regrasp": self.motion.fold_control.get("cuffs", {}).get("regrasp", []),
                "cuff_inward_mm": feedback.get("cuffs", {}).get("inward_mm"),
                "corner_draw": feedback.get("corner_draw"),
                "draw_mm": self.motion.fold_control.get("draw_mm"),
                "repair_kinds": [row["kind"] for row in repair["passes"]] if repair else [],
                "peak_mm": metrics.get("peak_height_mm"),
                "p95_mm": cloth["height_p95_mm"],
                "cuff_mm": cloth["cuff_offset_mm"],
                "corner_mm": max(corners.values()) if corners else None,
                "skew_mm": cloth["hem_skew_mm"],
            })
        capture = self._capture_metrics(metrics) if self.dataset.source and not self.dataset.done else None
        if capture is not None:
            rows = {
                "timestamps_s": now,
                "observations/qpos": q.ravel(),
                "observations/qvel": self.arm.get_dof_velocities(dof_indices=self.ids).numpy().flatten(),
                "observations/tcp_pose": self.np.column_stack((tcp, rot.as_euler("xyz"))),
                "actions/joint_targets": self.target.flatten(),
                "task_metrics": self.np.array(
                    [
                        metrics.get("area_ratio", 0),
                        metrics.get("on_table", False),
                        metrics["task_progress"],
                        capture["task_success"],
                    ]
                ),
            }
            self.dataset.sample(rows, self.views.latest, capture, self.config)
        master_q = self.masters.get_dof_positions(dof_indices=self.master_ids).numpy()
        arms = {}
        for i, side in enumerate(self.sides):

            def values(row):
                return [*row[:6].tolist(), float(row[6] - row[7])]

            arms[side] = {
                "actual": values(q[i]),
                "target": values(self.target[i]),
                "error": values(self.target[i] - q[i]),
                "source": self.source[side],
                "limits_rad": [self.lo[i, :6].tolist(), self.hi[i, :6].tolist()],
                "goal": values(self.goal[i]),
                "tcp_xyz_m": tcp[i].tolist(),
                "tcp_rpy_deg": rot[i].as_euler("xyz", degrees=True).tolist(),
            }
        cutoff = time.monotonic() - 1
        frames = self.bridge.frames
        self.bridge.status = {
            "task_preset": self.config["task_preset"],
            "visual_preset": self.config["visual_preset"],
            "cloth_asset": self.config["cloth_asset"],
            "fabric": self.cloth.fabric if self.cloth else None,
            "physics_backend": "GPU"
            if self.stage.GetPrimAtPath("/World/PhysicsScene")
            .GetAttribute("physxScene:enableGPUDynamics")
            .Get()
            else "CPU",
            "cloth": cloth,
            "garment_obs": {
                "source": obs["source"],
                "yaw_deg": round(obs["yaw_deg"], 1),
                "face_up": obs["face_up"],
                "canonical": obs["canonical"],
                "cuff_inward_sides": obs["cuff_inward_sides"],
                "center_xy": [round(v, 3) for v in obs["center_xy"]],
            }
            if obs
            else None,
            "preparation": dict(self.preparation) if self.preparation else None,
            "settling": self.steps < self.settle_until,
            "fold_history": list(self.fold_history),
            "fold_repair": repair,
            "fold_control": fold_snapshot,
            **metrics,
            "head_cloth_uv": self.views.project_head(cloth["centroid"]) if cloth else None,
            "macro": self.motion.name,
            "phase": self.motion.phase,
            "shirt_stage": self.motion.shirt_stage,
            "shirt_elapsed_s": elapsed if self.motion.shirt is not None else None,
            "motion_error": self.motion.error,
            "pinched": sorted(self.motion.held),
            "last_pinch": self.motion.last_pinch,
            "auto_collect": self.dataset.enabled,
            "capture_frames": len(self.dataset.frames),
            "dataset_saving": self.dataset.saving is not None and not self.dataset.saving.done(),
            "last_episode": self.dataset.last_id,
            "dataset_error": self.dataset.error,
            "ready": len(frames) == 4 and self.steps >= 60,
            "pid": os.getpid(),
            "steps": self.steps,
            "physics_hz": sum(t >= cutoff for t in self.step_times),
            "udp_hz": self.bridge.rates(),
            "arms": arms,
            "master_arms": {
                side: {"actual": master_q[i].tolist(), "mode": "parked"}
                for i, side in enumerate(self.sides)
            },
            "home": self.home,
            "mode": self.views.mode,
            "preset": self.views.preset,
            "control_mode": self.mode,
            "recording": self.recorder.status(),
            "camera_stand": {
                "lift_m": float(mast[0]),
                "pitch_rad": float(mast[1]),
                "target_lift_m": float(self.stand_goal[0]),
                "target_pitch_rad": float(self.stand_goal[1]),
            },
            "props_xyz_m": dict(zip(self.prop_names, prop_xyz.tolist())),
            "collision_alarms": self.contacts.alarms,
            "last_collision": self.contacts.last_pair,
            "frame_seq": {k: v[0] for k, v in frames.items()},
        }

    def dispatch(self):
        while True:
            try:
                path, data, reply = self.bridge.commands.get_nowait()
            except queue.Empty:
                return
            try:
                reply.put((200, self.command(path, data)))
            except (ValueError, KeyError, TypeError) as exc:
                reply.put((400, {"detail": str(exc)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true")
    mode.add_argument("--gui", action="store_true")
    parser.add_argument("--accept-replay", action="store_true")
    args = parser.parse_args()
    sys.argv[1:] = []
    from isaacsim import SimulationApp

    run = ROOT / "runtime"
    run.mkdir(exist_ok=True)
    # Interactive mode still uses Isaac Sim's complete desktop experience.
    lean = args.headless and os.getenv("PIPER_DEFAULT_KIT") != "1"
    folders = []
    if lean:
        folders = [
            "--ext-folder", str(ROOT / "config"),
            "--ext-folder", str(Path(os.environ["ISAAC_PATH"]) / "extscache"),
        ]
    app = SimulationApp(
        {
            "headless": not args.gui,
            "width": 640,
            "height": 480,
            "multi_gpu": False,
            "renderer": "RealTimePathTracing",
            "limit_cpu_threads": 4,
            "disable_viewport_updates": not args.gui,
            "extra_args": [
                "--portable",
                "--portable-root",
                str(run / "kit"),
                "--/app/file/ignoreUnsavedOnExit=true",
                "--/rtx/post/dlss/execMode=2",
                *folders,
            ],
        },
        experience=str(ROOT / "config/piper_headless.kit") if lean else "",
    )
    bridge = control = None
    try:
        import omni.timeline
        import omni.usd
        import yaml
        from isaacsim.core.rendering_manager import RenderingManager
        from isaacsim.core.simulation_manager import SimulationManager
        from rtx_views import Views
        from sim_io import Bridge

        bridge = Bridge(args.accept_replay)
        cfg = yaml.safe_load((ROOT / "config/rig_config.yaml").read_text(encoding="utf-8"))
        ctx = omni.usd.get_context()
        if not ctx.open_stage(str(ROOT / "scenes/main_digital_twin.usda")):
            raise RuntimeError("Could not open main stage")
        stage = ctx.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        from cloth_builder import Cloth
        from pxr import PhysxSchema

        for name in ("task_preset", "visual_preset", "cloth_asset", "shirt_material"):
            cfg[name] = os.getenv("PIPER_" + name.upper(), cfg[name])
        stage.DefinePrim("/World/Room", "Xform").GetReferences().AddReference(
            str(ROOT / "scenes/realistic_room_env.usda")
        )
        cloth = None
        if cfg["task_preset"] == "cloth_folding":
            stage.GetPrimAtPath("/World/Environment/Props").SetActive(False)
            phys = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/PhysicsScene"))
            phys.CreateEnableGPUDynamicsAttr(True)
            phys.CreateBroadphaseTypeAttr("GPU")
            SimulationManager.set_backend("warp")
            SimulationManager.set_device("cuda:0")
            cloth = Cloth(stage, cfg["cloth_asset"], cfg["shirt_material"])
            cfg["fabric"] = cloth.fabric
        from contact_monitor import ContactMonitor

        contacts = ContactMonitor(stage, [cfg["arms"][s]["prim_path"] for s in ("left", "right")])
        views = Views(stage, cfg["cameras"])
        for _ in range(4):
            app.update()
        timeline = omni.timeline.get_timeline_interface()
        timeline.set_looping(True)
        timeline.play()
        for _ in range(4):
            app.update()
        control = Controller(cfg, bridge, views, stage, contacts)
        control.cloth = cloth
        if cloth:
            cloth.bind()
            if cloth.is_shirt:
                from garment_perception import SimTeacherPerception

                control.perception = SimTeacherPerception(cloth, cfg["work_table"]["top_z_m"])
            control.stand_goal[:] = [0.12, 0.51]
        control.visual(cfg["visual_preset"])
        dt = SimulationManager.get_physics_dt()
        fabric = SimulationManager.is_fabric_enabled()
        if abs(dt - 1 / cfg["physics"]["time_steps_per_second"]) > 1e-7:
            raise RuntimeError(f"Unexpected PhysX timestep {dt}")
        print("PiPER runtime initialized", flush=True)
        deadline = time.monotonic()
        while app.is_running() and not bridge.stopped.is_set():
            control.dispatch()
            control.advance(dt, SimulationManager.step, RenderingManager.render, fabric)
            deadline += dt
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.1:
                deadline = time.monotonic()
    finally:
        if control:
            control.recorder.stop()
            control.dataset.close()
        if bridge:
            bridge.close()
        # Kit may exit inside close(); log active exceptions first.
        if sys.exc_info()[0]:
            import traceback

            traceback.print_exc()
        app.close()


if __name__ == "__main__":
    main()

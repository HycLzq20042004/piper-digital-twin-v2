"""Isaac Sim 6.2 runtime for the local dual-PiPER console."""

import argparse
import os
import queue
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Controller:
    def __init__(self, config, bridge, views):
        import numpy as np
        from isaacsim.core.experimental.prims import Articulation, RigidPrim

        self.np = np
        self.bridge = bridge
        self.views = views
        arms = config["arms"]
        self.sides = ("left", "right")
        self.arm = Articulation([arms[s]["prim_path"] for s in self.sides])
        self.ids = [self.arm.dof_names.index(f"joint{i}") for i in range(1, 9)]
        drive = arms["drives_si"]
        self.arm.set_dof_gains(drive["stiffness"], drive["damping"], dof_indices=self.ids)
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
        self.props = RigidPrim(["/World/Environment/Props/" + n for n in self.prop_names])
        heights = [props["red_cube"]["size_xyz_m"][2] / 2, props["test_ball"]["radius_m"], 0]
        top = config["work_table"]["top_z_m"]
        self.initial_xyz = [[*props[k]["xy_m"], top + h + 0.0005] for k, h in zip(keys, heights)]
        self.home = "idle"
        self.steps = 0
        self.step_times = deque(maxlen=240)
        self.source = dict.fromkeys(self.sides)

    def measured(self):
        return self.arm.get_dof_positions(dof_indices=self.ids).numpy().copy()

    def command(self, path, data):
        np = self.np
        if path == "/smooth_home":
            self.start = self.measured()
            delta = np.abs(self.zero - self.start)
            self.duration = np.maximum(
                3, np.maximum(1.5 * delta[:, :6].max(axis=1) / 0.85, 1.5 * delta[:, 6:].max(axis=1) / 0.02)
            )
            self.elapsed = self.stable = 0.0
            self.arm.set_dof_gains(dampings=60.0, dof_indices=[self.ids[4]], update_default_gains=False)
            self.arm.set_dof_max_velocities([0.85] * 6 + [0.02] * 2, dof_indices=self.ids)
            self.home = "returning"
        elif path == "/reset_props":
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
        elif path == "/overview_preset":
            self.views.set_preset(data["preset"])
        elif path == "/stream_mode":
            self.views.set_mode(data["mode"])
        elif path == "/prepare_replay":
            if self.home == "returning":
                raise ValueError("Home in progress")
            self.bridge.take()
            if data["mode"] == "right_only":
                self.target[0] = self.zero[0]
                self.arm.set_dof_position_targets(self.target, dof_indices=self.ids)
        else:
            raise ValueError("Unknown action")
        return {"ok": True}

    def step(self, dt):
        np = self.np
        self.steps += 1
        self.step_times.append(time.monotonic())
        packets = self.bridge.take()
        if self.home == "returning":
            self.elapsed += dt
            u = np.minimum(1, self.elapsed / self.duration)[:, None]
            self.target = self.start + u * u * (3 - 2 * u) * (self.zero - self.start)
            if self.elapsed >= self.duration.max():
                error = np.abs(self.measured() - self.zero)
                speed = np.abs(self.arm.get_dof_velocities(dof_indices=self.ids).numpy())
                ok = (
                    error[:, :6].max() < np.deg2rad(1)
                    and error[:, 6:].max() < 0.002
                    and speed[:, :6].max() < 0.05
                    and speed[:, 6:].max() < 0.005
                )
                self.stable = self.stable + dt if ok else 0.0
                if self.stable >= 1 or self.elapsed >= 10:
                    self.home = "complete" if self.stable >= 1 else "timeout"
                    self.arm.set_dof_gains(
                        dampings=self.normal_damping, dof_indices=[self.ids[4]], update_default_gains=False
                    )
                    self.arm.set_dof_max_velocities(self.normal_v)
        elif packets:
            for i, side in enumerate(self.sides):
                if side in packets:
                    packet = packets[side]
                    half = packet["gripper_opening_m"] / 2
                    self.target[i] = np.clip([*packet["joints_rad"], half, -half], self.lo[i], self.hi[i])
                    self.source[side] = packet["source"]
        else:
            return
        self.arm.set_dof_position_targets(self.target, dof_indices=self.ids)

    def publish(self):
        q = self.measured()
        arms = {}
        for i, side in enumerate(self.sides):

            def values(row):
                return [*row[:6].tolist(), float(row[6] - row[7])]

            arms[side] = {
                "actual": values(q[i]),
                "target": values(self.target[i]),
                "error": values(self.target[i] - q[i]),
                "source": self.source[side],
            }
        cutoff = time.monotonic() - 1
        frames = self.bridge.frames
        self.bridge.status = {
            "ready": len(frames) == 4,
            "pid": os.getpid(),
            "steps": self.steps,
            "physics_hz": sum(t >= cutoff for t in self.step_times),
            "udp_hz": self.bridge.rates(),
            "arms": arms,
            "home": self.home,
            "mode": self.views.mode,
            "preset": self.views.preset,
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
            ],
        }
    )
    bridge = None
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
        views = Views(stage, cfg["cameras"])
        for _ in range(4):
            app.update()
        timeline = omni.timeline.get_timeline_interface()
        timeline.set_looping(True)
        timeline.play()
        for _ in range(4):
            app.update()
        control = Controller(cfg, bridge, views)
        dt = SimulationManager.get_physics_dt()
        fabric = SimulationManager.is_fabric_enabled()
        if abs(dt - 1 / cfg["physics"]["time_steps_per_second"]) > 1e-7:
            raise RuntimeError(f"Unexpected PhysX timestep {dt}")
        print("PiPER runtime initialized", flush=True)
        deadline = time.monotonic()
        while app.is_running() and not bridge.stopped.is_set():
            control.dispatch()
            control.step(dt)
            render_due = control.steps % 7 == 0
            SimulationManager.step(update_fabric=fabric and render_due)
            if render_due:
                RenderingManager.render()
                views.capture(bridge)
            if control.steps % 6 == 0:
                control.publish()
            deadline += dt
            delay = deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -0.1:
                deadline = time.monotonic()
    finally:
        if bridge:
            bridge.close()
        # Kit may exit inside close(); log active exceptions first.
        if sys.exc_info()[0]:
            import traceback

            traceback.print_exc()
        app.close()


if __name__ == "__main__":
    main()

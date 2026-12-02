"""Damped geometric Jacobian IK for the mounted six-axis PiPER chains (metres/radians)."""

import numpy as np
from isaacsim.core.experimental.prims import RigidPrim
from pxr import UsdPhysics
from scipy.spatial.transform import Rotation


def matrix(position, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation.as_matrix()
    result[:3, 3] = position
    return result


def joint_frame(pos, quat):
    q = quat.Get()
    return matrix(pos.Get(), Rotation.from_quat([*q.GetImaginary(), q.GetReal()]))


class Kinematics:
    def __init__(self, stage, paths, tcp_offset, low, high):
        self.low, self.high = low[:, :6], high[:, :6]
        self.offset = np.asarray(tcp_offset)
        self.ee = RigidPrim([p + "/gripper_base" for p in paths])
        origins, quats = RigidPrim([p + "/base_link" for p in paths]).get_world_poses()
        self.bases = [
            matrix(p, Rotation.from_quat(q[[1, 2, 3, 0]])) for p, q in zip(origins.numpy(), quats.numpy())
        ]
        self.chain = []
        for i in range(1, 7):
            joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{paths[0]}/joints/joint{i}"))
            parent = joint_frame(joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr())
            child = joint_frame(joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr())
            axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
            self.chain.append((parent, np.linalg.inv(child), axis))

    def measured(self):
        p, q = self.ee.get_world_poses()
        rotation = Rotation.from_quat(q.numpy()[:, [1, 2, 3, 0]])
        return p.numpy() + rotation.apply(np.tile(self.offset, (2, 1))), rotation

    def forward(self, arm, angles):
        pose = self.bases[arm]
        axes, pivots = [], []
        for angle, (parent, child, axis) in zip(angles, self.chain):
            pose = pose @ parent
            pivots.append(pose[:3, 3])
            axes.append(pose[:3, :3] @ axis)
            pose = pose @ matrix([0, 0, 0], Rotation.from_rotvec(axis * angle)) @ child
        tcp = pose[:3, 3] + pose[:3, :3] @ self.offset
        jac = np.vstack((np.cross(axes, tcp - np.array(pivots)).T, np.array(axes).T))
        return tcp, Rotation.from_matrix(pose[:3, :3]), jac

    def solve(self, arm, position, orientation, seed):
        # Alternative elbow seed lets a folded zero pose depart a singularity.
        for initial in (seed, np.array([seed[0], 1.3, -1.25, 0, 1.0, 0])):
            q = np.clip(initial, self.low[arm], self.high[arm]).copy()
            for _ in range(100):
                p, r, j = self.forward(arm, q)
                dp, dr = position - p, (orientation * r.inv()).as_rotvec()
                if np.linalg.norm(dp) < 0.0006 and np.linalg.norm(dr) < 0.008:
                    return q
                error = np.r_[dp, 0.32 * dr]
                j[3:] *= 0.32
                delta = j.T @ np.linalg.solve(j @ j.T + 0.015**2 * np.eye(6), error)
                next_q = np.clip(q + np.clip(delta, -0.18, 0.18), self.low[arm], self.high[arm])
                if np.linalg.norm(next_q - q) < 1e-7:
                    break
                q = next_q
        raise ValueError("TCP target outside reachable pose range")

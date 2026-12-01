"""Forward kinematics for the 7-DoF Franka Panda, built from PyBullet's URDF.

The kinematic chain and joint limits are parsed from the same URDF that the
simulator loads, so the controller's model and the simulation cannot drift
apart. FK is built as CasADi functions: calling them with numpy arrays gives
numbers, calling them with CasADi symbols gives expressions for the MPC.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import casadi as ca
import numpy as np
import pybullet_data

URDF_PATH = os.path.join(pybullet_data.getDataPath(), "franka_panda", "panda.urdf")
ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
BASE_LINK = "panda_link0"
EE_LINK = "panda_grasptarget"  # point between the fingertips
# Links that carry bounding spheres (link0 is fixed to the world).
SPHERE_LINKS = tuple(f"panda_link{i}" for i in range(1, 8)) + ("panda_hand",)

# Franka's "ready" pose: collision-free and well inside the joint limits.
Q_HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])


@dataclass(frozen=True)
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4 transform parent -> joint frame at q = 0
    axis: np.ndarray
    lower: float
    upper: float
    velocity: float


def _rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _parse_joints(urdf_path: str) -> dict[str, _Joint]:
    """Map child link name -> joint that attaches it to its parent."""
    joints = {}
    for j in ET.parse(urdf_path).getroot().iter("joint"):
        origin = j.find("origin")
        xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0, 0, 0]
        rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0, 0, 0]
        T = np.eye(4)
        T[:3, :3] = _rpy_matrix(*rpy)
        T[:3, 3] = xyz
        axis = j.find("axis")
        limit = j.find("limit")
        child = j.find("child").get("link")
        joints[child] = _Joint(
            name=j.get("name"),
            type=j.get("type"),
            parent=j.find("parent").get("link"),
            child=child,
            origin=T,
            axis=np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else np.zeros(3),
            lower=float(limit.get("lower", "nan")) if limit is not None else np.nan,
            upper=float(limit.get("upper", "nan")) if limit is not None else np.nan,
            velocity=float(limit.get("velocity", "nan")) if limit is not None else np.nan,
        )
    return joints


def _axis_angle(axis: np.ndarray, theta) -> ca.SX:
    """Rotation about a unit axis (Rodrigues), as a 4x4 CasADi transform."""
    a = axis / np.linalg.norm(axis)
    K = ca.DM([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = ca.DM.eye(3) + ca.sin(theta) * K + (1 - ca.cos(theta)) * (K @ K)
    T = ca.SX.eye(4)
    T[:3, :3] = R
    return T


class PandaKinematics:
    """Panda forward kinematics and joint limits (from the URDF)."""

    def __init__(self, urdf_path: str = URDF_PATH):
        joints = _parse_joints(urdf_path)
        arm = {joints[c].name: joints[c] for c in joints if joints[c].name in ARM_JOINTS}
        self.q_lower = np.array([arm[n].lower for n in ARM_JOINTS])
        self.q_upper = np.array([arm[n].upper for n in ARM_JOINTS])
        self.qd_max = np.array([arm[n].velocity for n in ARM_JOINTS])

        q = ca.SX.sym("q", 7)
        cache: dict[str, ca.SX] = {BASE_LINK: ca.SX.eye(4)}

        def world_T(link: str) -> ca.SX:
            if link not in cache:
                j = joints[link]
                T = world_T(j.parent) @ ca.DM(j.origin)
                if j.type == "revolute":
                    T = T @ _axis_angle(j.axis, q[ARM_JOINTS.index(j.name)])
                elif j.type != "fixed":  # finger joints: held closed at q = 0
                    pass
                cache[link] = T
            return cache[link]

        self.link_names = SPHERE_LINKS
        self._link_T = {n: ca.Function(f"T_{n}", [q], [world_T(n)]) for n in SPHERE_LINKS}
        self._ee = ca.Function("p_ee", [q], [world_T(EE_LINK)[:3, 3]])

    def link_transform(self, link: str, q):
        """4x4 world transform of `link` (numeric DM for numeric q, symbolic otherwise)."""
        return self._link_T[link](q)

    def ee_position(self, q):
        """End-effector (grasp target) position in the world frame, shape (3, 1)."""
        return self._ee(q)

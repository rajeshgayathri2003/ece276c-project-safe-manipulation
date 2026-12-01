"""PyBullet environment: a fixed-base Panda and one spherical obstacle.

- The seven arm joints are velocity controlled; the gripper is held closed.
- Physics runs at `physics_dt` (smaller than the control interval) and the
  true robot-obstacle clearance is measured after every physics step, so
  contacts between controller updates are not missed.
- The obstacle is kinematic: it follows its scripted path exactly. Contact
  response between robot and obstacle is disabled so a collision does not
  knock the arm off its trajectory; collisions are detected geometrically
  (clearance <= 0) from PyBullet's collision shapes.
"""

from __future__ import annotations

import numpy as np
import pybullet as p
import pybullet_data

from ..robot.panda_kinematics import ARM_JOINTS, EE_LINK, URDF_PATH

FINGER_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
CLEARANCE_QUERY_RANGE = 2.0  # [m] distances beyond this are reported as this value


class PandaEnv:
    def __init__(self, obstacle_radius: float, control_dt: float = 0.05,
                 physics_dt: float = 0.005, gui: bool = False):
        n = control_dt / physics_dt
        if abs(n - round(n)) > 1e-9:
            raise ValueError("control_dt must be a multiple of physics_dt")
        self.substeps = int(round(n))
        self.control_dt, self.physics_dt = control_dt, physics_dt
        self.obstacle_radius = obstacle_radius

        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(physics_dt, physicsClientId=self.client)
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
            p.resetDebugVisualizerCamera(1.6, 50, -25, [0.3, 0, 0.4], physicsClientId=self.client)
            p.loadURDF("plane.urdf", physicsClientId=self.client)

        self.robot = p.loadURDF(URDF_PATH, useFixedBase=True, physicsClientId=self.client)
        names = {p.getJointInfo(self.robot, j, physicsClientId=self.client)[1].decode(): j
                 for j in range(p.getNumJoints(self.robot, physicsClientId=self.client))}
        links = {p.getJointInfo(self.robot, j, physicsClientId=self.client)[12].decode(): j
                 for j in range(p.getNumJoints(self.robot, physicsClientId=self.client))}
        self.arm = [names[n] for n in ARM_JOINTS]
        self.fingers = [names[n] for n in FINGER_JOINTS]
        self.ee_link = links[EE_LINK]
        self.max_force = [p.getJointInfo(self.robot, j, physicsClientId=self.client)[10] for j in self.arm]

        col = p.createCollisionShape(p.GEOM_SPHERE, radius=obstacle_radius, physicsClientId=self.client)
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=obstacle_radius, rgbaColor=[0.9, 0.2, 0.2, 0.7],
                                  physicsClientId=self.client)
        self.obstacle = p.createMultiBody(0, col, vis, [5, 5, 5], physicsClientId=self.client)
        for link in range(-1, p.getNumJoints(self.robot, physicsClientId=self.client)):
            p.setCollisionFilterPair(self.robot, self.obstacle, link, -1, 0, physicsClientId=self.client)
        self._goal_marker = None

    # ---------------------------------------------------------------- state
    def reset(self, q: np.ndarray, obstacle_position: np.ndarray) -> None:
        for j, qi in zip(self.arm, q):
            p.resetJointState(self.robot, j, qi, 0.0, physicsClientId=self.client)
        for j in self.fingers:
            p.resetJointState(self.robot, j, 0.0, 0.0, physicsClientId=self.client)
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, targetPosition=0.0,
                                    force=100.0, physicsClientId=self.client)
        self.set_obstacle(obstacle_position)

    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        s = p.getJointStates(self.robot, self.arm, physicsClientId=self.client)
        return np.array([x[0] for x in s]), np.array([x[1] for x in s])

    def ee_position(self) -> np.ndarray:
        return np.array(p.getLinkState(self.robot, self.ee_link, computeForwardKinematics=True,
                                       physicsClientId=self.client)[4])

    def set_obstacle(self, position: np.ndarray) -> None:
        p.resetBasePositionAndOrientation(self.obstacle, position, [0, 0, 0, 1], physicsClientId=self.client)

    def true_clearance(self) -> float:
        """Min distance between the robot's and obstacle's collision shapes (<= 0: contact)."""
        pts = p.getClosestPoints(self.robot, self.obstacle, CLEARANCE_QUERY_RANGE, physicsClientId=self.client)
        return min((c[8] for c in pts), default=CLEARANCE_QUERY_RANGE)

    # ----------------------------------------------------------------- step
    def step(self, u: np.ndarray, obstacle_trajectory, t: float) -> float:
        """Apply joint velocities u for one control interval starting at time t.

        Moves the obstacle along its path every physics step and returns the
        minimum true clearance seen during the interval.
        """
        p.setJointMotorControlArray(self.robot, self.arm, p.VELOCITY_CONTROL, targetVelocities=u,
                                    forces=self.max_force, physicsClientId=self.client)
        min_clear = np.inf
        for i in range(1, self.substeps + 1):
            self.set_obstacle(obstacle_trajectory.position(t + i * self.physics_dt))
            p.stepSimulation(physicsClientId=self.client)
            min_clear = min(min_clear, self.true_clearance())
        return min_clear

    # -------------------------------------------------------------- visuals
    def show_goal(self, goal: np.ndarray) -> None:
        if self._goal_marker is None:
            vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.02, rgbaColor=[0.2, 0.8, 0.2, 0.8],
                                      physicsClientId=self.client)
            self._goal_marker = p.createMultiBody(0, -1, vis, goal, physicsClientId=self.client)
        else:
            p.resetBasePositionAndOrientation(self._goal_marker, goal, [0, 0, 0, 1], physicsClientId=self.client)

    def close(self) -> None:
        p.disconnect(physicsClientId=self.client)

"""Build a controller (predictor + MPC) from a method config.

A method is a choice of obstacle predictor and collision constraint:

    predictor:  static | kalman
    constraint: distance | dcbf

To add a method, implement the predictor/constraint and register it here;
the MPC itself does not change.
"""

from __future__ import annotations

from .control.constraints import CollisionConstraint, DiscreteCBFConstraint, DistanceConstraint
from .control.mpc import MPC, MPCConfig
from .estimation.kalman import KalmanPredictor
from .estimation.predictors import ObstaclePredictor, StaticPredictor
from .robot.bounding_spheres import BoundingSpheres
from .robot.panda_kinematics import PandaKinematics


def build_predictor(method_cfg: dict, obstacle_radius: float) -> ObstaclePredictor:
    kind = method_cfg["predictor"]
    if kind == "static":
        return StaticPredictor(obstacle_radius)
    if kind == "kalman":
        return KalmanPredictor(
            obstacle_radius, beta=method_cfg["beta"], **method_cfg.get("kalman", {}),
        )
    raise ValueError(f"unknown predictor {kind!r}")


def build_constraint(method_cfg: dict) -> CollisionConstraint:
    kind = method_cfg["constraint"]
    if kind == "distance":
        return DistanceConstraint()
    if kind == "dcbf":
        return DiscreteCBFConstraint(gamma=method_cfg["gamma"])
    raise ValueError(f"unknown constraint {kind!r}")


def build_controller(base_cfg: dict, method_cfg: dict) -> tuple[ObstaclePredictor, MPC]:
    kin = PandaKinematics()
    spheres = BoundingSpheres(kin)
    mpc = MPC(kin, spheres, build_constraint(method_cfg), MPCConfig.from_dict(base_cfg["control"]))
    return build_predictor(method_cfg, base_cfg["obstacle"]["radius"]), mpc

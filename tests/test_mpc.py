"""Closed-loop MPC on its own kinematic model (no simulator)."""

import numpy as np
import pytest

from safe_manipulation.control.constraints import DistanceConstraint
from safe_manipulation.control.mpc import MPC, MPCConfig
from safe_manipulation.estimation.predictors import StaticPredictor
from safe_manipulation.robot.bounding_spheres import BoundingSpheres
from safe_manipulation.robot.panda_kinematics import Q_HOME, PandaKinematics

GOAL = np.array([0.5, 0.3, 0.4])
R_OBS = 0.08


@pytest.fixture(scope="module")
def setup():
    kin = PandaKinematics()
    spheres = BoundingSpheres(kin)
    cfg = MPCConfig()
    return kin, spheres, MPC(kin, spheres, DistanceConstraint(), cfg), cfg


def closed_loop(setup, obstacle, steps=60):
    kin, spheres, mpc, cfg = setup
    mpc.reset()
    pred = StaticPredictor(R_OBS)
    pred.reset()
    pred.update(obstacle, 0.0)
    q, min_h = Q_HOME.copy(), np.inf
    for _ in range(steps):
        sol = mpc.solve(q, GOAL, *pred.predict(cfg.horizon, cfg.dt))
        assert sol.success, sol.status
        assert np.all(np.abs(sol.u0) <= kin.qd_max + 1e-6)
        q = q + cfg.dt * sol.u0
        assert np.all(q >= kin.q_lower) and np.all(q <= kin.q_upper)
        c = np.array(spheres.centers(q)).T
        min_h = min(min_h, (np.linalg.norm(c - obstacle, axis=1) - spheres.radii - R_OBS).min())
    return np.linalg.norm(np.array(kin.ee_position(q)).ravel() - GOAL), min_h


def test_reaches_goal_without_obstacle(setup):
    err, _ = closed_loop(setup, np.array([5.0, 5.0, 5.0]))
    assert err < 0.01


def test_keeps_clearance_around_static_obstacle(setup):
    kin, _, _, cfg = setup
    ee0 = np.array(kin.ee_position(Q_HOME)).ravel()
    obstacle = (ee0 + GOAL) / 2 + [0.0, 0.0, -0.05]  # on the straight-line path
    err, min_h = closed_loop(setup, obstacle)
    assert min_h >= cfg.d_safe - 1e-4  # h >= 0 means sphere gap >= d_safe
    assert err < 0.02

"""Clearance function and collision constraint construction."""

import casadi as ca
import numpy as np

from safe_manipulation.control.constraints import DistanceConstraint, clearance


def test_clearance_values():
    centers = np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])  # spheres at origin and x=1
    h = np.array(clearance(ca.DM(centers), np.array([0.1, 0.2]), ca.DM([0.5, 0, 0]), 0.05, 0.01)).ravel()
    np.testing.assert_allclose(h, [0.5 - 0.1 - 0.05 - 0.01, 0.5 - 0.2 - 0.05 - 0.01])


def test_distance_constraint_skips_k0():
    H = ca.SX.sym("H", 3, 5)  # M = 3 spheres, N = 4
    g = DistanceConstraint().build(H)
    assert g.shape == (3 * 4, 1)
    f = ca.Function("g", [H], [g])
    Hval = np.arange(15.0).reshape(3, 5, order="F")
    np.testing.assert_allclose(np.array(f(Hval)).ravel(), Hval[:, 1:].ravel(order="F"))

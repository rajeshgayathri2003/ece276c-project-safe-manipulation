"""Clearance function and collision constraint construction."""

import casadi as ca
import numpy as np
import pytest

from safe_manipulation.control.constraints import DiscreteCBFConstraint, DistanceConstraint, clearance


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


def test_dcbf_includes_every_transition_for_each_sphere():
    H = ca.SX.sym("H", 2, 3)
    g = DiscreteCBFConstraint(gamma=0.25).build(H)
    assert g.shape == (4, 1)
    evaluate = ca.Function("g", [H], [g])
    # The first sphere loses too much clearance on the first transition.
    # The second sphere improves enough on both transitions despite staying negative.
    values = ca.DM([[4.0, 2.0, 2.0], [-8.0, -5.0, -3.0]])
    assert np.all(np.array(DistanceConstraint().build(values[:1, :])) >= 0)
    np.testing.assert_array_equal(np.array(evaluate(values)).ravel(), [-1.0, 1.0, 0.5, 0.75])


def test_dcbf_at_gamma_one_matches_distance_constraint():
    H = ca.DM([[1.0, 0.0, -0.1], [-0.3, 0.1, 0.2]])
    np.testing.assert_array_equal(
        np.array(DiscreteCBFConstraint(gamma=1.0).build(H)),
        np.array(DistanceConstraint().build(H)),
    )


@pytest.mark.parametrize("gamma", [0.0, -0.1, 1.01, np.inf, np.nan])
def test_dcbf_rejects_invalid_gamma(gamma):
    with pytest.raises(ValueError, match="gamma must be in"):
        DiscreteCBFConstraint(gamma)

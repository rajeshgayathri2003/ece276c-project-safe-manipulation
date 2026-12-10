"""Collision constraints on the sphere clearances over the MPC horizon.

The MPC computes, for every bounding sphere i and horizon step k = 0..N,

    h_{i,k} = ||p_i(q_k) - o_hat_k||_2 - r_i - r_hat_k - d_safe

and hands the (M, N+1) matrix H to a constraint object, which returns the
expressions g that must be >= 0. h_{i,0} depends only on the measured state
(q_0 is a parameter), so a constraint may use it but cannot change it.

- DistanceConstraint (baseline): h_{i,k} >= 0 for k = 1..N.
- DiscreteCBFConstraint: h_{i,k+1} - (1 - gamma) h_{i,k} >= 0 for k = 0..N-1.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import casadi as ca


def clearance(sphere_centers, sphere_radii, obs_center, obs_radius, d_safe: float):
    """h for all spheres at one horizon step.

    sphere_centers: (3, M); sphere_radii: (M,); obs_center: (3, 1); obs_radius: scalar.
    Returns an (M, 1) column. A tiny epsilon keeps the norm differentiable.
    """
    diff = sphere_centers - ca.repmat(obs_center, 1, sphere_centers.shape[1])
    dist = ca.sqrt(ca.sum1(diff**2) + 1e-12).T
    return dist - ca.DM(sphere_radii) - obs_radius - d_safe


class CollisionConstraint(ABC):
    name: str

    @abstractmethod
    def build(self, H):
        """Return a column of expressions that must all be >= 0, given H (M, N+1)."""


class DistanceConstraint(CollisionConstraint):
    """Keep every predicted step k = 1..N outside the clearance boundary."""

    name = "distance"

    def build(self, H):
        return ca.vec(H[:, 1:])


class DiscreteCBFConstraint(CollisionConstraint):
    """Limit the decrease in clearance, starting at the measured state.

    Nonnegative initial clearance remains nonnegative along a feasible plan.
    A plan starting at negative clearance can satisfy the constraint while
    still being inside the prescribed margin.
    """

    name = "dcbf"

    def __init__(self, gamma: float):
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        self.gamma = gamma

    def build(self, H):
        return ca.vec(H[:, 1:] - (1.0 - self.gamma) * H[:, :-1])

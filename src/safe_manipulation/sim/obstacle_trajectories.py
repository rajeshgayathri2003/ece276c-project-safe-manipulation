"""Scripted obstacle paths and noisy position measurements.

All paths are piecewise constant-velocity. The obstacle is timed to pass
`center` at `t_center`, so encounters happen at the same moment for every
speed.

- constant_velocity: straight crossing (matches the Kalman model).
- maneuvering: changes direction and/or speed at `t_switch` (model mismatch).
"""

from __future__ import annotations

import numpy as np


class PiecewiseVelocityTrajectory:
    """Moves with v1 until t_switch, then with v2."""

    def __init__(self, start, v1, v2=None, t_switch: float = np.inf):
        self.start = np.asarray(start, dtype=float)
        self.v1 = np.asarray(v1, dtype=float)
        self.v2 = self.v1 if v2 is None else np.asarray(v2, dtype=float)
        self.t_switch = t_switch

    def position(self, t: float) -> np.ndarray:
        t1 = min(t, self.t_switch)
        t2 = max(t - self.t_switch, 0.0)
        return self.start + self.v1 * t1 + self.v2 * t2


def make_trajectory(cfg: dict, speed: float) -> PiecewiseVelocityTrajectory:
    """Build a trajectory from a scenario's `trajectory:` block and a speed [m/s]."""
    d1 = np.asarray(cfg["direction"], dtype=float)
    v1 = speed * d1 / np.linalg.norm(d1)
    start = np.asarray(cfg["center"], dtype=float) - v1 * cfg["t_center"]
    if cfg["type"] == "constant_velocity":
        return PiecewiseVelocityTrajectory(start, v1)
    if cfg["type"] == "maneuvering":
        d2 = np.asarray(cfg["new_direction"], dtype=float)
        v2 = cfg.get("speed_factor", 1.0) * speed * d2 / np.linalg.norm(d2)
        return PiecewiseVelocityTrajectory(start, v1, v2, cfg["t_switch"])
    raise ValueError(f"unknown trajectory type {cfg['type']!r}")


class NoisyObserver:
    """Adds i.i.d. Gaussian noise (std per axis, metres) to obstacle positions."""

    def __init__(self, std: float, seed: int):
        self.std = std
        self.rng = np.random.default_rng(seed)

    def measure(self, true_position: np.ndarray) -> np.ndarray:
        return true_position + self.std * self.rng.standard_normal(3)

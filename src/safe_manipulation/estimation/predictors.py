"""Obstacle predictors: noisy measurements in, horizon prediction out.

Every predictor returns, for horizon steps k = 0..N, the predicted obstacle
center o_hat_k (N+1, 3) and the (possibly inflated) radius r_hat_k (N+1,).
The MPC only sees this output, so predictors can be swapped freely.

- StaticPredictor (baseline): o_hat_k = latest measurement, r_hat_k = r_o.
- KalmanPredictor (to do, see kalman.py): constant-velocity prediction with
  r_hat_k = r_o + beta * sqrt(lambda_max(Sigma_k|t)).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ObstaclePredictor(ABC):
    def __init__(self, radius: float):
        self.radius = radius

    @abstractmethod
    def reset(self) -> None:
        """Forget all measurements (call at the start of a trial)."""

    @abstractmethod
    def update(self, measurement: np.ndarray, t: float) -> None:
        """Incorporate a noisy 3D position measurement taken at time t."""

    @abstractmethod
    def predict(self, horizon: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Return (centers (N+1, 3), radii (N+1,)) for k = 0..N."""


class StaticPredictor(ObstaclePredictor):
    """Assume the obstacle stays at its latest measured position."""

    def reset(self) -> None:
        self._last = None

    def update(self, measurement: np.ndarray, t: float) -> None:
        self._last = np.asarray(measurement, dtype=float)

    def predict(self, horizon: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
        if self._last is None:
            raise RuntimeError("predict() called before any update()")
        return np.tile(self._last, (horizon + 1, 1)), np.full(horizon + 1, self.radius)

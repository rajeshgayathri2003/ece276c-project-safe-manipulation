"""Constant-velocity Kalman filter for the obstacle.

State is 3D position and velocity, measured from noisy position observations.
"""

from __future__ import annotations

import numpy as np

from .predictors import ObstaclePredictor


class KalmanPredictor(ObstaclePredictor):
    """Predict with a fixed noise model and inflate by position uncertainty.

    The process noise models independent continuous white acceleration on each
    axis. `acceleration_density` is its variance density in m²/s³.
    """

    def __init__(
        self, radius: float, beta: float = 1.0, measurement_std: float = 0.01,
        acceleration_density: float = 0.16, initial_velocity_std: float = 0.5,
    ):
        super().__init__(radius)
        if not np.isfinite([radius, beta, measurement_std, acceleration_density, initial_velocity_std]).all():
            raise ValueError("Kalman parameters must be finite")
        if min(radius, beta, acceleration_density, initial_velocity_std) < 0 or measurement_std <= 0:
            raise ValueError("Kalman parameters must be nonnegative and measurement_std must be positive")
        self.beta = beta
        self._measurement_cov = measurement_std**2 * np.eye(3)
        self._acceleration_density = acceleration_density
        self._initial_cov = np.diag([measurement_std**2] * 3 + [initial_velocity_std**2] * 3)
        self.reset()

    def reset(self) -> None:
        self._time = None
        self._state = np.zeros(6)
        self._cov = self._initial_cov.copy()

    def _model(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        identity = np.eye(3)
        transition = np.eye(6)
        transition[:3, 3:] = dt * identity
        process_cov = self._acceleration_density * np.kron(
            [[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]], identity,
        )
        return transition, process_cov

    def update(self, measurement: np.ndarray, t: float) -> None:
        position = np.asarray(measurement, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(t):
            raise ValueError("Expected a finite 3D measurement and timestamp")
        if self._time is None:
            self._state[:3] = position
        else:
            dt = t - self._time
            if dt < 0:
                raise ValueError("Kalman measurements must arrive in timestamp order")
            transition, process_cov = self._model(dt)
            prior = transition @ self._state
            covariance = transition @ self._cov @ transition.T + process_cov
            innovation_cov = covariance[:3, :3] + self._measurement_cov
            gain = np.linalg.solve(innovation_cov, covariance[:3, :]).T
            self._state = prior + gain @ (position - prior[:3])

            # Joseph form preserves positive semidefiniteness under roundoff.
            residual = np.eye(6)
            residual[:, :3] -= gain
            updated = residual @ covariance @ residual.T + gain @ self._measurement_cov @ gain.T
            self._cov = (updated + updated.T) / 2.0
        self._time = t

    def predict_distribution(self, horizon: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Return position means and 3x3 covariances including the current update."""
        if self._time is None:
            raise RuntimeError("predict() called before any update()")
        if horizon < 0 or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a nonnegative horizon and a finite positive step")
        transition, process_cov = self._model(dt)
        centers = np.empty((horizon + 1, 3))
        position_cov = np.empty((horizon + 1, 3, 3))
        state, covariance = self._state, self._cov
        centers[0], position_cov[0] = state[:3], covariance[:3, :3]
        for k in range(1, horizon + 1):
            state = transition @ state
            covariance = transition @ covariance @ transition.T + process_cov
            centers[k] = state[:3]
            position_cov[k] = covariance[:3, :3]
        return centers, position_cov

    def predict(self, horizon: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
        centers, position_cov = self.predict_distribution(horizon, dt)
        largest_variance = np.linalg.eigvalsh(position_cov)[:, -1]
        radii = self.radius + self.beta * np.sqrt(np.maximum(largest_variance, 0.0))
        return centers, radii

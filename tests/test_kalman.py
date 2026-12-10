"""Tests for the constant-velocity Kalman filter and the radius inflation."""

import numpy as np
import pytest

from safe_manipulation.estimation.kalman import KalmanPredictor
from safe_manipulation.methods import build_predictor


def test_initial_forecast_covariance_and_inflation():
    predictor = KalmanPredictor(
        0.08, beta=2.0, measurement_std=0.01,
        acceleration_density=0.12, initial_velocity_std=0.5,
    )
    measured = np.array([0.5, -0.3, 0.4])
    predictor.update(measured, 4.0)
    centers, covariance = predictor.predict_distribution(4, 0.25)
    times = np.arange(5) * 0.25
    variance = 0.01**2 + times**2 * 0.5**2 + 0.12 * times**3 / 3
    np.testing.assert_allclose(centers, np.tile(measured, (5, 1)))
    np.testing.assert_allclose(covariance, variance[:, None, None] * np.eye(3))
    predicted_centers, radii = predictor.predict(4, 0.25)
    np.testing.assert_allclose(predicted_centers, centers)
    np.testing.assert_allclose(radii, 0.08 + 2.0 * np.sqrt(variance))


def test_learns_3d_velocity_from_irregularly_timed_positions():
    predictor = KalmanPredictor(0.08, beta=0.0, acceleration_density=0.0, measurement_std=0.001)
    origin = np.array([0.4, -0.3, 0.5])
    velocity = np.array([-0.3, 0.4, -0.2])
    for time in (2.0, 2.02, 2.11, 2.26, 2.42):
        predictor.update(origin + (time - 2.0) * velocity, time)
    centers, radii = predictor.predict(10, 0.05)
    expected = origin + (0.42 + np.arange(11)[:, None] * 0.05) * velocity
    np.testing.assert_allclose(centers, expected, atol=2e-5, rtol=0)
    np.testing.assert_allclose(radii, 0.08)


def test_prediction_is_read_only_and_reset_clears_history():
    predictor = build_predictor({"predictor": "kalman", "beta": 1.0}, 0.08)
    predictor.update([0.2, 0.3, 0.4], 2.0)
    before = predictor.predict_distribution(0, 0.05)
    predictor.predict(20, 0.05)
    for original, after in zip(before, predictor.predict_distribution(0, 0.05)):
        np.testing.assert_array_equal(original, after)
    with pytest.raises(ValueError, match="timestamp order"):
        predictor.update([0.2, 0.3, 0.4], 1.0)
    predictor.reset()
    with pytest.raises(RuntimeError, match="before any update"):
        predictor.predict(10, 0.05)
    predictor.update([0.0, 0.0, 0.0], 0.0)
    centers, _ = predictor.predict(10, 0.05)
    np.testing.assert_array_equal(centers, np.zeros((11, 3)))

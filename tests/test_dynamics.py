"""Unit tests for ``DoubleIntegrator3D``."""

from __future__ import annotations

import numpy as np

from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D


def test_matrices_shape_and_structure() -> None:
    a, b = DoubleIntegrator3D.matrices(dt=0.1)
    assert a.shape == (6, 6)
    assert b.shape == (6, 3)
    np.testing.assert_allclose(a[0:3, 0:3], np.eye(3))
    np.testing.assert_allclose(a[0:3, 3:6], 0.1 * np.eye(3))
    np.testing.assert_allclose(a[3:6, 0:3], np.zeros((3, 3)))
    np.testing.assert_allclose(a[3:6, 3:6], np.eye(3))
    np.testing.assert_allclose(b[0:3, :], 0.5 * 0.1 * 0.1 * np.eye(3))
    np.testing.assert_allclose(b[3:6, :], 0.1 * np.eye(3))


def test_zero_input_conserves_velocity() -> None:
    model = DoubleIntegrator3D()
    dt = 0.05
    x = np.array([0.0, 0.0, 2.0, 1.0, -0.5, 0.25])
    u = np.zeros(3)
    for _ in range(200):
        x = model.step(x, u, dt)
    np.testing.assert_allclose(x[3:6], np.array([1.0, -0.5, 0.25]), atol=1e-12)


def test_zero_input_position_grows_with_velocity() -> None:
    model = DoubleIntegrator3D()
    dt = 0.1
    v0 = np.array([2.0, 0.0, -1.0])
    x = np.concatenate([np.zeros(3), v0])
    n = 50
    for _ in range(n):
        x = model.step(x, np.zeros(3), dt)
    expected_position = v0 * (n * dt)
    np.testing.assert_allclose(x[0:3], expected_position, atol=1e-12)


def test_constant_input_grows_velocity_linearly() -> None:
    model = DoubleIntegrator3D()
    dt = 0.05
    u = np.array([1.0, -2.0, 0.5])
    x = np.zeros(6)
    n = 100
    for _ in range(n):
        x = model.step(x, u, dt)
    expected_velocity = u * (n * dt)
    np.testing.assert_allclose(x[3:6], expected_velocity, atol=1e-10)


def test_constant_input_position_matches_kinematic_formula() -> None:
    model = DoubleIntegrator3D()
    dt = 0.02
    u = np.array([0.5, -1.0, 0.0])
    x = np.zeros(6)
    n = 250
    for _ in range(n):
        x = model.step(x, u, dt)
    t = n * dt
    expected_position = 0.5 * u * t * t
    expected_velocity = u * t
    np.testing.assert_allclose(x[0:3], expected_position, atol=1e-9)
    np.testing.assert_allclose(x[3:6], expected_velocity, atol=1e-10)


def test_invalid_dt_raises() -> None:
    import pytest

    with pytest.raises(ValueError):
        DoubleIntegrator3D.matrices(dt=0.0)
    with pytest.raises(ValueError):
        DoubleIntegrator3D.matrices(dt=-0.1)


def test_input_bound_shape_validation() -> None:
    import pytest

    with pytest.raises(ValueError):
        DoubleIntegrator3D(u_min=np.zeros(2))
    with pytest.raises(ValueError):
        DoubleIntegrator3D(u_max=np.zeros(4))

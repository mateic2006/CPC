"""Closed-loop tests for ``SingleAgentMPC`` on a static reference."""

from __future__ import annotations

import time

import numpy as np
import pytest

from dmpc_uav.controllers.mpc_single import SingleAgentMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D


@pytest.fixture
def mpc_setup() -> tuple[SingleAgentMPC, DoubleIntegrator3D, float]:
    dt = 0.05
    dyn = DoubleIntegrator3D()
    mpc = SingleAgentMPC(
        dynamics=dyn,
        dt=dt,
        N=20,
        Q=np.array([10.0, 10.0, 10.0, 1.0, 1.0, 1.0]),
        R=np.array([0.1, 0.1, 0.1]),
        Q_terminal=np.array([50.0, 50.0, 50.0, 5.0, 5.0, 5.0]),
        u_min=np.array([-4.0, -4.0, -4.0]),
        u_max=np.array([4.0, 4.0, 4.0]),
    )
    return mpc, dyn, dt


def _static_ref(target_pos: np.ndarray, n_horizon: int) -> np.ndarray:
    ref = np.zeros((6, n_horizon + 1))
    ref[0:3, :] = target_pos[:, None]
    return ref


def test_converges_to_static_reference_within_2s(
    mpc_setup: tuple[SingleAgentMPC, DoubleIntegrator3D, float],
) -> None:
    mpc, dyn, dt = mpc_setup
    target = np.array([1.0, 0.5, 1.5])
    ref = _static_ref(target, mpc.N)
    x = np.zeros(6)
    n_steps = round(2.0 / dt)
    for _ in range(n_steps):
        u, _ = mpc.solve(x, ref)
        x = dyn.step(x, u, dt)
    err = np.linalg.norm(x[0:3] - target)
    assert err < 0.01, f"position error {err:.4f} m exceeds 1 cm"
    vel = np.linalg.norm(x[3:6])
    assert vel < 0.05, f"velocity not settled: {vel:.4f} m/s"


def test_inputs_respect_bounds(
    mpc_setup: tuple[SingleAgentMPC, DoubleIntegrator3D, float],
) -> None:
    mpc, dyn, dt = mpc_setup
    target = np.array([5.0, 5.0, 5.0])
    ref = _static_ref(target, mpc.N)
    x = np.zeros(6)
    tol = 1e-6
    for _ in range(40):
        u, _ = mpc.solve(x, ref)
        assert np.all(u >= mpc.u_min - tol), f"u={u} below u_min={mpc.u_min}"
        assert np.all(u <= mpc.u_max + tol), f"u={u} above u_max={mpc.u_max}"
        x = dyn.step(x, u, dt)


def test_solve_time_under_50ms_per_step_after_warmup(
    mpc_setup: tuple[SingleAgentMPC, DoubleIntegrator3D, float],
) -> None:
    mpc, dyn, dt = mpc_setup
    target = np.array([1.0, 1.0, 2.0])
    ref = _static_ref(target, mpc.N)
    x = np.zeros(6)

    for _ in range(3):
        u, _ = mpc.solve(x, ref)
        x = dyn.step(x, u, dt)

    times_ms: list[float] = []
    for _ in range(40):
        t0 = time.perf_counter()
        u, _ = mpc.solve(x, ref)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        x = dyn.step(x, u, dt)

    arr = np.asarray(times_ms)
    assert arr.mean() < 50.0, f"mean solve time {arr.mean():.1f} ms exceeds 50 ms"
    assert arr.max() < 50.0, f"max solve time {arr.max():.1f} ms exceeds 50 ms"


def test_solve_returns_correct_shapes(
    mpc_setup: tuple[SingleAgentMPC, DoubleIntegrator3D, float],
) -> None:
    mpc, _, _ = mpc_setup
    ref = _static_ref(np.array([0.5, 0.0, 1.0]), mpc.N)
    u, x_pred = mpc.solve(np.zeros(6), ref)
    assert u.shape == (3,)
    assert x_pred.shape == (6, mpc.N + 1)


def test_x_predicted_satisfies_dynamics(
    mpc_setup: tuple[SingleAgentMPC, DoubleIntegrator3D, float],
) -> None:
    mpc, _, dt = mpc_setup
    ref = _static_ref(np.array([0.3, -0.2, 1.0]), mpc.N)
    x0 = np.array([0.1, 0.0, 0.5, 0.0, 0.0, 0.0])
    _, x_pred = mpc.solve(x0, ref)
    np.testing.assert_allclose(x_pred[:, 0], x0, atol=1e-8)
    a, b = DoubleIntegrator3D.matrices(dt)
    sol_u = np.asarray(mpc._opti.debug.value(mpc._var_u)).reshape(3, mpc.N)
    for k in range(mpc.N):
        x_next_expected = a @ x_pred[:, k] + b @ sol_u[:, k]
        np.testing.assert_allclose(x_pred[:, k + 1], x_next_expected, atol=1e-7)


def test_invalid_reference_shape_raises(
    mpc_setup: tuple[SingleAgentMPC, DoubleIntegrator3D, float],
) -> None:
    mpc, _, _ = mpc_setup
    bad_ref = np.zeros((6, mpc.N))
    with pytest.raises(ValueError):
        mpc.solve(np.zeros(6), bad_ref)

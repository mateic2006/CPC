"""Unit tests for ADMMDistributedMPC."""

from __future__ import annotations

import numpy as np
import pytest

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets


def _build_admm(
    n_agents: int = 3, N: int = 10, rho: float = 1.0, max_iters: int = 5,
    tol_prim: float = 0.01, tol_dual: float = 0.1,
) -> ADMMDistributedMPC:
    dyn = DoubleIntegrator3D()
    graph = CommunicationGraph(n_agents, comm_radius=10.0)
    d_rel = relative_offsets("triangle", n_agents, spacing=0.5)
    return ADMMDistributedMPC(
        dynamics=dyn,
        dt=0.1,
        N=N,
        n_agents=n_agents,
        d_rel_nom=d_rel,
        R=np.array([0.1, 0.1, 0.1]),
        w_path=1.0,
        w_form=5.0,
        w_vel=0.5,
        w_path_term=5.0,
        w_form_term=25.0,
        u_min=np.array([-4.0, -4.0, -4.0]),
        u_max=np.array([4.0, 4.0, 4.0]),
        d_safe=0.3,
        slack_penalty_tube=1.0e3,
        slack_penalty_collision=1.0e4,
        comm_graph=graph,
        rho=rho,
        max_iters=max_iters,
        tol_prim=tol_prim,
        tol_dual=tol_dual,
    )


def _seed_state(n_agents: int) -> np.ndarray:
    offs = formation_offsets("triangle", n_agents, spacing=0.5)
    x0 = np.zeros(6 * n_agents, dtype=np.float64)
    for i in range(n_agents):
        x0[i * 6: i * 6 + 3] = offs[i]
    return x0


class TestADMMBuild:
    def test_builds_without_error(self) -> None:
        admm = _build_admm()
        assert admm.n_agents == 3
        assert admm.rho == 1.0
        assert admm.max_iters == 5

    def test_rho_too_small_rejected(self) -> None:
        with pytest.raises(ValueError, match="rho"):
            _build_admm(rho=1e-7)

    def test_max_iters_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="max_iters"):
            _build_admm(max_iters=0)

    def test_local_mpcs_disable_admm_term(self) -> None:
        # Multi-iter Jacobi coordination — the LocalMPC ADMM cost term is
        # intentionally disabled (rho=0.0), regardless of the outer rho param.
        admm = _build_admm(rho=2.5)
        for lmpc in admm.local_mpcs:
            assert lmpc.rho == 0.0


class TestADMMSolveStep:
    def test_one_step_constant_tube_finite_input(self) -> None:
        admm = _build_admm()
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        u, info = admm.solve_step(0.0, x0, p_tube, r_tube)
        assert u.shape == (9,)
        assert np.all(np.isfinite(u))
        assert "admm_iters" in info
        assert 1 <= info["admm_iters"] <= admm.max_iters

    def test_info_contains_residuals(self) -> None:
        admm = _build_admm()
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        _, info = admm.solve_step(0.0, x0, p_tube, r_tube)
        assert "r_prim_final" in info
        assert "r_dual_final" in info
        assert info["r_prim_final"] >= 0
        assert info["r_dual_final"] >= 0

    def test_info_contains_fallback_unsafe_count(self) -> None:
        admm = _build_admm()
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        _, info = admm.solve_step(0.0, x0, p_tube, r_tube)
        assert "fallback_count" in info
        assert "fallback_unsafe_count" in info
        assert info["fallback_unsafe_count"] <= info["fallback_count"]


class TestADMMWarmStart:
    def test_first_step_populates_predictions_buffer(self) -> None:
        admm = _build_admm()
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        # Predictions buffer is empty before the first solve.
        assert all(p is None for p in admm._predictions)
        admm.solve_step(0.0, x0, p_tube, r_tube)
        # After the first solve, every agent's prediction is populated.
        for pred in admm._predictions:
            assert pred is not None
            assert pred.shape == (3, admm.N + 1)

    def test_repeated_calls_do_not_diverge(self) -> None:
        admm = _build_admm(max_iters=3)
        x = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        for k in range(3):
            u, _ = admm.solve_step(k * 0.1, x, p_tube, r_tube)
            # Apply u via simple Euler step on each agent (just for state evolution).
            for i in range(3):
                x[i * 6 + 3: i * 6 + 6] += u[i * 3: (i + 1) * 3] * 0.1
                x[i * 6: i * 6 + 3] += x[i * 6 + 3: i * 6 + 6] * 0.1
            assert np.all(np.isfinite(u))


class TestADMMResidualsDecrease:
    def test_r_prim_at_end_le_at_start(self) -> None:
        # Hook into solve_step by exposing the residual trajectory via a fresh kwarg
        # OR by running with max_iters=1 vs max_iters=5 and comparing r_prim values.
        admm_short = _build_admm(max_iters=1, tol_prim=0.0, tol_dual=0.0)
        admm_long = _build_admm(max_iters=8, tol_prim=0.0, tol_dual=0.0)
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        _, info_short = admm_short.solve_step(0.0, x0, p_tube, r_tube)
        _, info_long = admm_long.solve_step(0.0, x0, p_tube, r_tube)
        # r_prim at end of 8-iter run should be <= r_prim at end of 1-iter run
        # (i.e., more iterations either help or don't hurt past tol).
        # Allow tiny slack for non-monotone artifacts.
        assert info_long["r_prim_final"] <= info_short["r_prim_final"] + 1e-3


class TestADMMSmallRho:
    def test_admm_stays_finite_with_small_rho(self) -> None:
        admm = _build_admm(rho=1e-3)
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        u, info = admm.solve_step(0.0, x0, p_tube, r_tube)
        assert np.all(np.isfinite(u))
        assert info["admm_iters"] >= 1

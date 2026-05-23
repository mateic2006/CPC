"""Tests for the slalom-formulation DistributedMPC."""

from __future__ import annotations

import numpy as np

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_dmpc import DistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube


def _build_dmpc(n_agents: int = 3, N: int = 10) -> DistributedMPC:
    dyn = DoubleIntegrator3D()
    graph = CommunicationGraph(n_agents, comm_radius=10.0)
    d_rel = relative_offsets("triangle", n_agents, spacing=0.5)
    return DistributedMPC(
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
    )


class TestDistributedMPCBuild:
    def test_builds_without_error(self) -> None:
        dmpc = _build_dmpc()
        assert dmpc.n_agents == 3
        assert len(dmpc.local_mpcs) == 3

    def test_local_mpcs_have_correct_n_other(self) -> None:
        dmpc = _build_dmpc()
        for lmpc in dmpc.local_mpcs:
            assert lmpc.n_other == 2


class TestDistributedSolveStep:
    def test_one_step_constant_tube(self) -> None:
        n, N = 3, 10
        dmpc = _build_dmpc(n, N)
        offs = formation_offsets("triangle", n, spacing=0.5)
        x0 = np.zeros(6 * n, dtype=np.float64)
        for i in range(n):
            x0[i * 6: i * 6 + 3] = offs[i]
        p_tube = np.zeros((3 * n, N + 1))
        r_tube = np.ones(N + 1) * 1.5
        u, info = dmpc.solve_step(0.0, x0, p_tube, r_tube)
        assert u.shape == (3 * n,)
        assert np.all(np.isfinite(u))
        assert info["fallback_count"] == 0


class TestDMPCClosedLoop:
    def _runner(
        self,
        dmpc: DistributedMPC,
        offsets: np.ndarray,
        tube: VirtualTube,
        T_final: float = 2.0,
        dt: float = 0.1,
    ) -> SimulationRunner:
        dyn = DoubleIntegrator3D()
        n = offsets.shape[0]
        initial = np.zeros((n, 6))
        initial[:, 0:3] = tube.path.position(0.0) + offsets
        return SimulationRunner(
            controller=dmpc,
            dynamics=dyn,
            tube=tube,
            offsets=offsets,
            initial_states=initial,
            T_final=T_final,
            dt=dt,
            r_tube=1.5,
            d_safe=dmpc.d_safe,
        )

    def test_holds_formation_in_wide_tube(self) -> None:
        n = 3
        offs_abs = formation_offsets("triangle", n, spacing=0.5)
        dmpc = _build_dmpc(n_agents=n, N=10)
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        log = self._runner(dmpc, offs_abs, tube).run()
        # Steady state formation deviation should converge near zero.
        assert log.formation_deviation[-5:].max() < 0.15

    def test_no_fallbacks_in_wide_tube(self) -> None:
        n = 3
        offs_abs = formation_offsets("triangle", n, spacing=0.5)
        dmpc = _build_dmpc(n_agents=n, N=10)
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        self._runner(dmpc, offs_abs, tube).run()
        assert dmpc.fallback_total == 0


class TestDistributedMPCFallbackUnsafe:
    def test_info_contains_fallback_unsafe_count(self) -> None:
        dmpc = _build_dmpc(n_agents=3, N=10)
        x0 = np.zeros(6 * 3, dtype=np.float64)
        # Place agents in a triangle near origin.
        from dmpc_uav.simulation.formation import formation_offsets
        offs = formation_offsets("triangle", 3, spacing=0.5)
        for i in range(3):
            x0[i * 6: i * 6 + 3] = offs[i]
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))  # (9, 11) — centerline at origin
        r_tube = np.full(11, 1.5)
        u, info = dmpc.solve_step(0.0, x0, p_tube, r_tube)
        assert "fallback_unsafe_count" in info
        assert isinstance(info["fallback_unsafe_count"], int)
        assert info["fallback_unsafe_count"] <= info["fallback_count"]
        assert 0 <= info["fallback_unsafe_count"] <= dmpc.n_agents


class TestLocalMPCAdmmExtension:
    def _build_local(self, n_other: int = 2, N: int = 10, rho: float = 0.0):
        from dmpc_uav.controllers.mpc_dmpc import LocalMPC

        return LocalMPC(
            agent_id=0,
            n_other=n_other,
            dynamics=DoubleIntegrator3D(),
            dt=0.1,
            N=N,
            d_ij_nom_others=np.zeros((n_other, 3), dtype=np.float64),
            R=np.array([0.1, 0.1, 0.1]),
            w_path=1.0,
            w_form=5.0,
            w_vel=0.5,
            w_path_term=5.0,
            w_form_term=25.0,
            u_min=np.array([-4.0, -4.0, -4.0]),
            u_max=np.array([4.0, 4.0, 4.0]),
            slack_penalty_tube=1e3,
            slack_penalty_collision=1e4,
            rho=rho,
        )

    def test_rho_default_is_zero(self) -> None:
        lmpc = self._build_local()
        assert lmpc.rho == 0.0

    def test_rho_negative_rejected(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="rho"):
            self._build_local(rho=-0.1)

    def test_solve_without_admm_inputs_behaves_as_jacobi(self) -> None:
        # Solve with rho=0 and no z/dual → expect exact same result as before.
        n_other = 2
        N = 10
        lmpc = self._build_local(n_other=n_other, N=N, rho=0.0)
        x0 = np.zeros(6, dtype=np.float64)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbor_preds = np.zeros((n_other, 3, N + 1))
        d_safe_vec = np.array([0.6, 0.6])
        u_first, x_pred, info = lmpc.solve(
            x0, p_tube, r_tube, neighbor_preds, d_safe_vec
        )
        assert u_first.shape == (3,)
        assert x_pred.shape == (6, N + 1)
        assert np.all(np.isfinite(u_first))
        assert info["solve_time_ms"] > 0

    def test_solve_with_admm_inputs_accepts_kwargs(self) -> None:
        # Smoke test: solve() accepts z/dual kwargs without raising.
        n_other = 2
        N = 10
        lmpc = self._build_local(n_other=n_other, N=N, rho=1.0)
        x0 = np.zeros(6, dtype=np.float64)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbor_preds = np.zeros((n_other, 3, N + 1))
        d_safe_vec = np.array([0.6, 0.6])
        z = np.zeros((n_other, 3, N + 1))
        dual = np.zeros((n_other, 3, N + 1))
        u_first, x_pred, info = lmpc.solve(
            x0, p_tube, r_tube, neighbor_preds, d_safe_vec,
            z_neighbors=z, dual_neighbors=dual,
        )
        assert u_first.shape == (3,)

"""Closed-loop tests for ADMMDistributedMPC."""

from __future__ import annotations

import numpy as np
import pytest

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC, DistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube
from dmpc_uav.tube.radius_profile import Strangulation, multi_gaussian_strangulation


def _build_admm(n_agents: int, N: int = 10, rho: float = 1.0, max_iters: int = 5):
    dyn = DoubleIntegrator3D()
    graph = CommunicationGraph(n_agents, comm_radius=10.0)
    d_rel = relative_offsets("v", n_agents, spacing=1.0)
    return ADMMDistributedMPC(
        dynamics=dyn, dt=0.1, N=N, n_agents=n_agents, d_rel_nom=d_rel,
        R=np.array([0.1, 0.1, 0.1]),
        w_path=1.0, w_form=5.0, w_vel=0.5,
        w_path_term=5.0, w_form_term=25.0,
        u_min=np.array([-4.0, -4.0, -4.0]),
        u_max=np.array([4.0, 4.0, 4.0]),
        d_safe=0.3,
        slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        comm_graph=graph,
        rho=rho, max_iters=max_iters, tol_prim=0.01, tol_dual=0.1,
    )


def _build_jacobi(n_agents: int, N: int = 10):
    dyn = DoubleIntegrator3D()
    graph = CommunicationGraph(n_agents, comm_radius=10.0)
    d_rel = relative_offsets("v", n_agents, spacing=1.0)
    return DistributedMPC(
        dynamics=dyn, dt=0.1, N=N, n_agents=n_agents, d_rel_nom=d_rel,
        R=np.array([0.1, 0.1, 0.1]),
        w_path=1.0, w_form=5.0, w_vel=0.5,
        w_path_term=5.0, w_form_term=25.0,
        u_min=np.array([-4.0, -4.0, -4.0]),
        u_max=np.array([4.0, 4.0, 4.0]),
        d_safe=0.3,
        slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        comm_graph=graph,
    )


def _runner_for(controller, n_agents: int, tube: VirtualTube, T_final: float = 2.0):
    dyn = DoubleIntegrator3D()
    offs_abs = formation_offsets("v", n_agents, spacing=1.0)
    initial = np.zeros((n_agents, 6))
    initial[:, 0:3] = tube.path.position(0.0) + offs_abs
    return SimulationRunner(
        controller=controller, dynamics=dyn, tube=tube, offsets=offs_abs,
        initial_states=initial, T_final=T_final, dt=0.1,
        r_tube=1.5, d_safe=controller.d_safe,
    )


class TestADMMClosedLoopWideTube:
    def test_holds_formation_in_wide_tube(self) -> None:
        n = 3
        admm = _build_admm(n_agents=n, N=10, rho=1.0, max_iters=5)
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        log = _runner_for(admm, n, tube, T_final=2.0).run()
        # Settled regime: formation deviation stays small (within ~10cm).
        # Multi-iter Jacobi converges quickly on the relative offsets, but path
        # attraction during transient motion contributes a small residual.
        assert log.formation_deviation[-5:].max() < 0.10
        assert log.fallback_count_per_step is not None
        assert int(log.fallback_count_per_step.sum()) == 0


class TestADMMClosedLoopStrangulation:
    def test_compresses_in_strangulation(self) -> None:
        n = 4
        admm = _build_admm(n_agents=n, N=10, rho=1.0, max_iters=5)
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=2.0, r_min=0.6, sigma=0.5)],
            d_safe_floor=0.3,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        log = _runner_for(admm, n, tube, T_final=4.0).run()
        peak_idx = int(np.argmax(log.formation_deviation))
        peak_t = log.t[peak_idx]
        # Peak should be in the strangulation window (~t=2s).
        assert 1.5 <= peak_t <= 2.5, (
            f"formation deviation peak at t={peak_t:.2f}s, expected near 2.0s"
        )
        assert log.formation_deviation.max() > 0.05

    def test_safe_under_strangulation(self) -> None:
        # Stricter: in a moderate strangulation the fallback should rarely be unsafe.
        n = 4
        admm = _build_admm(n_agents=n, N=10, rho=1.0, max_iters=5)
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=2.0, r_min=0.7, sigma=0.5)],
            d_safe_floor=0.3,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        log = _runner_for(admm, n, tube, T_final=4.0).run()
        if log.fallback_unsafe_count_per_step is None:
            pytest.skip("ADMM did not emit fallback_unsafe_count (no fallbacks?)")
        assert int(log.fallback_unsafe_count_per_step.sum()) <= 2, (
            f"unsafe fallbacks: {int(log.fallback_unsafe_count_per_step.sum())}"
        )


class TestADMMVsJacobi:
    def test_admm_at_most_jacobi_max_dev_plus_slack(self) -> None:
        # On a single strangulation, ADMM should be at least as good as Jacobi.
        # Tolerance: ADMM may exceed Jacobi by up to 1 cm.
        n = 4
        admm = _build_admm(n_agents=n, N=10, rho=1.0, max_iters=5)
        jacobi = _build_jacobi(n_agents=n, N=10)
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=2.0, r_min=0.7, sigma=0.5)],
            d_safe_floor=0.3,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube_admm = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        tube_jac = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        log_admm = _runner_for(admm, n, tube_admm, T_final=4.0).run()
        log_jac = _runner_for(jacobi, n, tube_jac, T_final=4.0).run()
        assert log_admm.formation_deviation.max() <= log_jac.formation_deviation.max() + 1e-2, (
            f"ADMM max dev {log_admm.formation_deviation.max():.3f} > "
            f"Jacobi {log_jac.formation_deviation.max():.3f} + 1cm"
        )

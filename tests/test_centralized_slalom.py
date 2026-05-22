"""Tests for the slalom-formulation CentralizedMPC."""

from __future__ import annotations

import numpy as np
import pytest

from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube
from dmpc_uav.tube.radius_profile import Strangulation, multi_gaussian_strangulation


def _build_mpc(n_agents: int = 3, N: int = 10) -> CentralizedMPC:
    return CentralizedMPC(
        dynamics=DoubleIntegrator3D(),
        dt=0.1,
        N=N,
        n_agents=n_agents,
        d_rel_nom=relative_offsets("triangle", n_agents, spacing=0.5),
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
    )


class TestCentralizedBuild:
    def test_builds_without_error(self) -> None:
        mpc = _build_mpc()
        assert mpc.n_agents == 3
        assert mpc.N == 10

    def test_rejects_bad_d_rel_nom_shape(self) -> None:
        with pytest.raises(ValueError, match="d_rel_nom"):
            CentralizedMPC(
                dynamics=DoubleIntegrator3D(),
                dt=0.1,
                N=5,
                n_agents=3,
                d_rel_nom=np.zeros((2, 3, 3)),  # wrong leading dim
                R=np.array([0.1, 0.1, 0.1]),
                w_path=1.0, w_form=1.0, w_vel=0.0, w_path_term=1.0, w_form_term=1.0,
                u_min=np.array([-1.0, -1.0, -1.0]),
                u_max=np.array([1.0, 1.0, 1.0]),
                d_safe=0.1,
                slack_penalty_tube=100.0,
                slack_penalty_collision=100.0,
            )


class TestCentralizedSolveStep:
    def test_one_step_constant_tube(self) -> None:
        n, N = 3, 10
        mpc = _build_mpc(n, N)
        x0 = np.zeros(6 * n, dtype=np.float64)
        # Place agents in nominal triangle around origin.
        from dmpc_uav.simulation.formation import formation_offsets
        offs = formation_offsets("triangle", n, spacing=0.5)
        for i in range(n):
            x0[i * 6: i * 6 + 3] = offs[i]
        p_tube = np.zeros((3 * n, N + 1))   # centerline at origin
        r_tube = np.ones(N + 1) * 1.5
        u, info = mpc.solve_step(0.0, x0, p_tube, r_tube)
        assert u.shape == (3 * n,)
        assert np.all(np.isfinite(u))
        assert np.max(info["tube_slack"]) < 1e-6


class TestCentralizedClosedLoop:
    def _runner(
        self,
        mpc: CentralizedMPC,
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
            controller=mpc,
            dynamics=dyn,
            tube=tube,
            offsets=offsets,
            initial_states=initial,
            T_final=T_final,
            dt=dt,
            r_tube=1.5,
            d_safe=mpc.d_safe,
        )

    def test_holds_formation_in_wide_tube(self) -> None:
        n = 3
        offs = relative_offsets("triangle", n, spacing=0.5)
        mpc = CentralizedMPC(
            dynamics=DoubleIntegrator3D(),
            dt=0.1, N=10, n_agents=n,
            d_rel_nom=offs,
            R=np.array([0.1, 0.1, 0.1]),
            w_path=1.0, w_form=5.0, w_vel=0.5,
            w_path_term=5.0, w_form_term=25.0,
            u_min=np.array([-4.0]*3), u_max=np.array([4.0]*3),
            d_safe=0.1,
            slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        from dmpc_uav.simulation.formation import formation_offsets
        offs_abs = formation_offsets("triangle", n, spacing=0.5)
        log = self._runner(mpc, offs_abs, tube).run()
        # Steady-state: formation deviation should drop to ~0
        assert log.formation_deviation[-5:].max() < 0.05

    def test_respects_d_safe_in_constant_tube(self) -> None:
        n = 3
        from dmpc_uav.simulation.formation import formation_offsets
        offs_abs = formation_offsets("triangle", n, spacing=0.5)
        offs = relative_offsets("triangle", n, spacing=0.5)
        mpc = CentralizedMPC(
            dynamics=DoubleIntegrator3D(),
            dt=0.1, N=10, n_agents=n,
            d_rel_nom=offs,
            R=np.array([0.1, 0.1, 0.1]),
            w_path=1.0, w_form=5.0, w_vel=0.5,
            w_path_term=5.0, w_form_term=25.0,
            u_min=np.array([-4.0]*3), u_max=np.array([4.0]*3),
            d_safe=0.4,  # aggressive
            slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        log = self._runner(mpc, offs_abs, tube).run()
        assert float(log.pairwise_distances.min()) >= mpc.d_safe - 0.05

    def test_compresses_in_strangulation(self) -> None:
        n = 4
        from dmpc_uav.simulation.formation import formation_offsets
        offs_abs = formation_offsets("v", n, spacing=1.0)
        offs = relative_offsets("v", n, spacing=1.0)
        mpc = CentralizedMPC(
            dynamics=DoubleIntegrator3D(),
            dt=0.1, N=10, n_agents=n,
            d_rel_nom=offs,
            R=np.array([0.1, 0.1, 0.1]),
            w_path=1.0, w_form=5.0, w_vel=0.5,
            w_path_term=5.0, w_form_term=25.0,
            u_min=np.array([-4.0]*3), u_max=np.array([4.0]*3),
            d_safe=0.6,
            slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        )
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=2.0, r_min=0.6, sigma=0.5)],
            d_safe_floor=0.3,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        log = self._runner(mpc, offs_abs, tube, T_final=4.0).run()
        # Formation deviation should peak when crossing the dip (around t≈2s).
        peak_idx = int(np.argmax(log.formation_deviation))
        peak_t = log.t[peak_idx]
        assert 1.5 <= peak_t <= 2.5, (
            f"formation deviation peak at t={peak_t:.2f}s, expected near 2.0s"
        )
        assert log.formation_deviation.max() > 0.1, (
            "expected visible compression in the strangulation"
        )
        # Collision safety must be respected even when the formation compresses.
        assert float(log.pairwise_distances.min()) >= mpc.d_safe - 0.05, (
            f"min pairwise distance {float(log.pairwise_distances.min()):.3f} "
            f"violates d_safe={mpc.d_safe} by more than tolerance"
        )

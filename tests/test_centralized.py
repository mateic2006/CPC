"""Tests for formation patterns and centralized MPC."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.skip(reason="legacy — replaced by test_centralized_slalom in Task 7")

from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube


class TestFormationOffsets:
    def test_triangle_is_equilateral(self) -> None:
        offs = formation_offsets("triangle", 3, spacing=2.0)
        assert offs.shape == (3, 3)
        d01 = np.linalg.norm(offs[0] - offs[1])
        d12 = np.linalg.norm(offs[1] - offs[2])
        d02 = np.linalg.norm(offs[0] - offs[2])
        np.testing.assert_allclose([d01, d12, d02], [2.0, 2.0, 2.0], atol=1e-12)
        np.testing.assert_allclose(offs.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-12)

    def test_line_is_collinear_and_centered(self) -> None:
        offs = formation_offsets("line", 4, spacing=1.5)
        assert offs.shape == (4, 3)
        np.testing.assert_allclose(offs[:, 1:], 0.0, atol=1e-12)
        np.testing.assert_allclose(offs[:, 0], [-2.25, -0.75, 0.75, 2.25])
        np.testing.assert_allclose(offs.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-12)
        # Adjacent spacings.
        np.testing.assert_allclose(np.diff(offs[:, 0]), [1.5, 1.5, 1.5], atol=1e-12)

    def test_v_leader_at_apex(self) -> None:
        offs = formation_offsets("v", 4, spacing=1.0)
        np.testing.assert_allclose(offs[0], [0.0, 0.0, 0.0])
        # rank-1 agents alternate sign on y, sit behind on x.
        assert offs[1, 0] < 0 and offs[2, 0] < 0
        assert np.sign(offs[1, 1]) == -np.sign(offs[2, 1])
        # rank-2 agent is even further back.
        assert offs[3, 0] < offs[1, 0]

    def test_grid_centered(self) -> None:
        offs = formation_offsets("grid", 4, spacing=1.0)
        assert offs.shape == (4, 3)
        np.testing.assert_allclose(offs.mean(axis=0), [0.0, 0.0, 0.0], atol=1e-12)
        # 2x2 grid: corners at (±0.5, ±0.5).
        sorted_x = np.sort(offs[:, 0])
        sorted_y = np.sort(offs[:, 1])
        np.testing.assert_allclose(sorted_x, [-0.5, -0.5, 0.5, 0.5])
        np.testing.assert_allclose(sorted_y, [-0.5, -0.5, 0.5, 0.5])

    def test_unknown_pattern_raises(self) -> None:
        with pytest.raises(ValueError):
            formation_offsets("triangle", 4, spacing=1.0)
        with pytest.raises(ValueError):
            formation_offsets("not-a-pattern", 3, spacing=1.0)
        with pytest.raises(ValueError):
            formation_offsets("line", 0, spacing=1.0)


def _build_setup(d_safe: float, spacing: float = 0.5) -> tuple[
    CentralizedMPC,
    DoubleIntegrator3D,
    VirtualTube,
    np.ndarray,
    np.ndarray,
]:
    n = 3
    dt = 0.05
    dyn = DoubleIntegrator3D()
    path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
    tube = VirtualTube(path, radius=2.0, v_nominal=1.0)
    offsets = formation_offsets("triangle", n, spacing=spacing)
    mpc = CentralizedMPC(
        dynamics=dyn,
        dt=dt,
        N=10,
        n_agents=n,
        Q=np.array([10.0, 10.0, 10.0, 1.0, 1.0, 1.0]),
        R=np.array([0.1, 0.1, 0.1]),
        Q_terminal=np.array([50.0, 50.0, 50.0, 5.0, 5.0, 5.0]),
        u_min=np.array([-4.0, -4.0, -4.0]),
        u_max=np.array([4.0, 4.0, 4.0]),
        r_tube=2.0,
        d_safe=d_safe,
        slack_penalty_tube=1e3,
        slack_penalty_collision=1e4,
    )
    initial_states = np.zeros((n, 6))
    initial_states[:, 0:3] = path.position(0.0) + offsets
    return mpc, dyn, tube, offsets, initial_states


class TestCentralizedClosedLoop:
    def _runner(
        self,
        mpc: CentralizedMPC,
        dyn: DoubleIntegrator3D,
        tube: VirtualTube,
        offsets: np.ndarray,
        initial_states: np.ndarray,
    ) -> SimulationRunner:
        return SimulationRunner(
            controller=mpc,
            dynamics=dyn,
            tube=tube,
            offsets=offsets,
            initial_states=initial_states,
            T_final=2.0,
            dt=0.05,
            r_tube=mpc.r_tube,
            d_safe=mpc.d_safe,
        )

    def test_relaxed_d_safe_preserves_offsets(self) -> None:
        # Tiny d_safe so the collision constraint is inactive; the formation
        # should sit at exactly the prescribed offsets in steady state.
        mpc, dyn, tube, offsets, x0 = _build_setup(d_safe=0.01, spacing=0.5)
        log = self._runner(mpc, dyn, tube, offsets, x0).run()
        # After ~1.5 s the formation should have caught up to the moving
        # reference.
        steady_idx = round(1.5 / 0.05)
        rel = log.states[steady_idx:, :, 0:3] - log.references[steady_idx:, :, 0:3]
        max_track_err = float(np.linalg.norm(rel, axis=2).max())
        assert max_track_err < 0.05, f"tracking error too large: {max_track_err:.3f}"

    def test_aggressive_d_safe_keeps_pairs_apart(self) -> None:
        mpc, dyn, tube, offsets, x0 = _build_setup(d_safe=0.5, spacing=0.5)
        log = self._runner(mpc, dyn, tube, offsets, x0).run()
        # All pairs should stay above d_safe (modulo a small slack tolerance).
        min_pair = float(log.pairwise_distances.min())
        assert min_pair >= mpc.d_safe - 0.05, (
            f"min pair dist {min_pair:.3f} < d_safe {mpc.d_safe} (- tol)"
        )
        # Agents stay inside the tube (here r_tube=2 is generous).
        max_tube = float(log.tube_distances.max())
        assert max_tube <= mpc.r_tube + 0.05, (
            f"agent left tube: max dist {max_tube:.3f} > r_tube {mpc.r_tube}"
        )

    def test_collision_slack_zero_in_nominal_regime(self) -> None:
        mpc, dyn, tube, offsets, x0 = _build_setup(d_safe=0.3, spacing=0.5)
        log = self._runner(mpc, dyn, tube, offsets, x0).run()
        # Triangle with side 0.5 already satisfies d_safe=0.3, so collision
        # slack should be ~0 over the entire run.
        assert log.collision_slack_max.max() < 1e-3

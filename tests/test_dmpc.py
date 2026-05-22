"""Tests for ``CommunicationGraph`` and ``DistributedMPC``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.skip(reason="legacy — replaced by test_dmpc_slalom in Task 9")

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.controllers.mpc_dmpc import DistributedMPC, LocalMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube


class TestCommunicationGraph:
    def test_static_adjacency_used(self) -> None:
        adj = np.array(
            [
                [False, True, False],
                [True, False, True],
                [False, True, False],
            ]
        )
        g = CommunicationGraph(3, adjacency=adj)
        assert g.is_static is True
        assert g.neighbors(0) == [1]
        assert g.neighbors(1) == [0, 2]
        assert g.neighbors(2) == [1]

    def test_static_update_is_noop(self) -> None:
        adj = np.array([[False, True], [True, False]])
        g = CommunicationGraph(2, adjacency=adj)
        g.update(np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]]))
        assert g.neighbors(0) == [1]

    def test_dynamic_in_radius(self) -> None:
        g = CommunicationGraph(3, comm_radius=2.0)
        positions = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
            ]
        )
        g.update(positions)
        assert g.neighbors(0) == [1]
        assert g.neighbors(1) == [0]
        assert g.neighbors(2) == []

    def test_dynamic_changes_with_positions(self) -> None:
        g = CommunicationGraph(2, comm_radius=1.0)
        g.update(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]))
        assert g.neighbors(0) == [1]
        g.update(np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]))
        assert g.neighbors(0) == []

    def test_invalid_adjacency_shape(self) -> None:
        with pytest.raises(ValueError):
            CommunicationGraph(3, adjacency=np.zeros((2, 2), dtype=bool))

    def test_asymmetric_adjacency_rejected(self) -> None:
        adj = np.array([[False, True], [False, False]])
        with pytest.raises(ValueError):
            CommunicationGraph(2, adjacency=adj)

    def test_must_specify_one_mode(self) -> None:
        with pytest.raises(ValueError):
            CommunicationGraph(2)
        with pytest.raises(ValueError):
            CommunicationGraph(2, comm_radius=1.0, adjacency=np.zeros((2, 2), dtype=bool))


def _build(
    n_agents: int = 3,
    d_safe: float = 0.4,
    use_dmpc: bool = True,
    spacing: float = 0.6,
    pattern: str = "triangle",
) -> tuple[Any, DoubleIntegrator3D, VirtualTube, np.ndarray, np.ndarray, float]:
    dt = 0.05
    N = 10
    dyn = DoubleIntegrator3D()
    path = LinePath([0.0, 0.0, 1.0], [3.0, 0.0, 1.0])
    tube = VirtualTube(path, radius=2.0, v_nominal=1.0)
    offsets = formation_offsets(pattern, n_agents, spacing=spacing)
    initial_states = np.zeros((n_agents, 6))
    initial_states[:, 0:3] = path.position(0.0) + offsets

    Q = np.array([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
    R = np.array([0.1, 0.1, 0.1])
    Q_terminal = np.array([50.0, 50.0, 50.0, 5.0, 5.0, 5.0])
    u_min = np.array([-4.0, -4.0, -4.0])
    u_max = np.array([4.0, 4.0, 4.0])
    if use_dmpc:
        graph = CommunicationGraph(n_agents, comm_radius=10.0)
        ctrl: Any = DistributedMPC(
            dynamics=dyn, dt=dt, N=N, n_agents=n_agents,
            Q=Q, R=R, Q_terminal=Q_terminal,
            u_min=u_min, u_max=u_max,
            r_tube=2.0, d_safe=d_safe,
            slack_penalty_tube=1e3, slack_penalty_collision=1e4,
            comm_graph=graph,
        )
    else:
        ctrl = CentralizedMPC(
            dynamics=dyn, dt=dt, N=N, n_agents=n_agents,
            Q=Q, R=R, Q_terminal=Q_terminal,
            u_min=u_min, u_max=u_max,
            r_tube=2.0, d_safe=d_safe,
            slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        )
    return ctrl, dyn, tube, offsets, initial_states, dt


class TestDistributedMPC:
    def test_local_mpc_solves_in_isolation(self) -> None:
        dyn = DoubleIntegrator3D()
        mpc = LocalMPC(
            agent_id=0,
            n_other=0,
            dynamics=dyn,
            dt=0.05,
            N=10,
            Q=[10, 10, 10, 1, 1, 1],
            R=[0.1, 0.1, 0.1],
            Q_terminal=[50, 50, 50, 5, 5, 5],
            u_min=[-4, -4, -4],
            u_max=[4, 4, 4],
            r_tube=2.0,
            slack_penalty_tube=1e3,
            slack_penalty_collision=1e4,
        )
        x0 = np.zeros(6)
        ref = np.zeros((6, 11))
        ref[0:3, :] = np.array([1.0, 0.0, 1.0])[:, None]
        ptube = ref[0:3, :].copy()
        u, x_pred, info = mpc.solve(
            x0, ref, ptube, np.zeros((0, 3, 11)), np.zeros(0)
        )
        assert u.shape == (3,)
        assert x_pred.shape == (6, 11)
        assert info["solve_time_ms"] >= 0

    def test_minimum_pair_distance_respected(self) -> None:
        ctrl, dyn, tube, offsets, x0, dt = _build(n_agents=3, d_safe=0.5, spacing=0.6)
        runner = SimulationRunner(
            controller=ctrl, dynamics=dyn, tube=tube,
            offsets=offsets, initial_states=x0,
            T_final=2.0, dt=dt, r_tube=2.0, d_safe=0.5,
        )
        log = runner.run()
        # Triangle with side 0.6 stays >= d_safe=0.5 throughout.
        min_pair = float(log.pairwise_distances.min())
        assert min_pair >= 0.5 - 0.05, f"min pair distance {min_pair:.3f} below d_safe"

    def test_dmpc_close_to_centralized(self) -> None:
        # Same scenario, two controllers — RMSE position should be small.
        ctrl_d, dyn_d, tube_d, offsets, x0, dt = _build(n_agents=3, d_safe=0.4, spacing=0.7)
        ctrl_c, dyn_c, tube_c, _, _, _ = _build(
            n_agents=3, d_safe=0.4, spacing=0.7, use_dmpc=False
        )
        runner_d = SimulationRunner(
            controller=ctrl_d, dynamics=dyn_d, tube=tube_d,
            offsets=offsets, initial_states=x0,
            T_final=3.0, dt=dt, r_tube=2.0, d_safe=0.4,
        )
        runner_c = SimulationRunner(
            controller=ctrl_c, dynamics=dyn_c, tube=tube_c,
            offsets=offsets, initial_states=x0,
            T_final=3.0, dt=dt, r_tube=2.0, d_safe=0.4,
        )
        log_d = runner_d.run()
        log_c = runner_c.run()
        diff = log_d.states[:, :, 0:3] - log_c.states[:, :, 0:3]
        rmse = float(np.sqrt(np.mean(np.sum(diff * diff, axis=2))))
        assert rmse < 0.1, f"RMSE {rmse:.3f} m exceeds 10 cm tolerance"

    def test_per_agent_solve_time_below_centralized_total(self) -> None:
        ctrl_d, dyn_d, tube_d, offsets, x0, dt = _build(
            n_agents=4, d_safe=0.3, spacing=0.8, pattern="grid"
        )
        ctrl_c, dyn_c, tube_c, _, _, _ = _build(
            n_agents=4, d_safe=0.3, spacing=0.8, pattern="grid", use_dmpc=False
        )

        # Run DMPC for a few warm steps and capture per-agent solve times.
        from scripts.run_dmpc import _Recorder  # type: ignore[import-not-found]

        rec = _Recorder(ctrl_d)
        runner_d = SimulationRunner(
            controller=rec, dynamics=dyn_d, tube=tube_d,
            offsets=offsets, initial_states=x0,
            T_final=1.0, dt=dt, r_tube=2.0, d_safe=0.3,
        )
        log_d = runner_d.run()
        runner_c = SimulationRunner(
            controller=ctrl_c, dynamics=dyn_c, tube=tube_c,
            offsets=offsets, initial_states=x0,
            T_final=1.0, dt=dt, r_tube=2.0, d_safe=0.3,
        )
        log_c = runner_c.run()

        # Skip the first 3 steps (cold starts).
        per_agent = np.array(
            [r["solve_time_per_agent_ms"] for r in rec.records[3:]]
        )
        max_per_agent = float(per_agent.max())
        cent_max = float(log_c.solve_times_ms[3:].max())
        assert max_per_agent < cent_max, (
            f"per-agent max solve {max_per_agent:.1f} ms not below centralized "
            f"max {cent_max:.1f} ms"
        )
        # Sanity: pairwise distances still respect d_safe in DMPC.
        assert float(log_d.pairwise_distances.min()) >= 0.3 - 0.05

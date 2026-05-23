"""Tests for SimulationRunner with the new (slalom) controller protocol."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube


class _ZeroInputFakeController:
    """Controller that returns u=0 every step — used to verify wiring."""

    def __init__(self, n_agents: int, N: int) -> None:
        self.N = N
        self.n_agents = n_agents
        self.calls: list[dict[str, Any]] = []

    def solve_step(
        self,
        t: float,
        x_flat: NDArray[np.float64],
        p_tube_trajectory: NDArray[np.float64],
        r_tube_trajectory: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        self.calls.append({
            "t": t,
            "p_tube_shape": p_tube_trajectory.shape,
            "r_tube_shape": r_tube_trajectory.shape,
            "x_flat_shape": x_flat.shape,
        })
        u = np.zeros(3 * self.n_agents, dtype=np.float64)
        info = {
            "solve_time_ms": 1.0,
            "tube_slack": np.zeros((self.n_agents, self.N + 1)),
            "collision_slack": np.zeros((0, self.N + 1)),
        }
        return u, info


def _setup(n_agents: int = 3, N: int = 5, T_final: float = 0.5, dt: float = 0.1):
    path = LinePath([0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
    dyn = DoubleIntegrator3D()
    offsets = formation_offsets("triangle", n_agents, spacing=0.5)
    initial_states = np.zeros((n_agents, 6))
    initial_states[:, 0:3] = path.position(0.0) + offsets
    ctrl = _ZeroInputFakeController(n_agents=n_agents, N=N)
    runner = SimulationRunner(
        controller=ctrl,
        dynamics=dyn,
        tube=tube,
        offsets=offsets,
        initial_states=initial_states,
        T_final=T_final,
        dt=dt,
        r_tube=1.5,
        d_safe=0.1,
    )
    return runner, ctrl


class TestRunnerProtocol:
    def test_passes_r_tube_trajectory_of_correct_shape(self) -> None:
        runner, ctrl = _setup(n_agents=3, N=5)
        runner.run()
        assert len(ctrl.calls) > 0
        first = ctrl.calls[0]
        assert first["r_tube_shape"] == (6,)        # N + 1 = 6
        assert first["p_tube_shape"] == (9, 6)       # 3 agents * 3, N+1
        assert first["x_flat_shape"] == (18,)        # 3 agents * 6

    def test_log_contains_formation_deviation_field(self) -> None:
        runner, _ = _setup(n_agents=3, N=5)
        log = runner.run()
        assert log.formation_deviation.shape == (runner.n_steps + 1,)

    def test_log_contains_tube_radius_trajectory_field(self) -> None:
        runner, _ = _setup(n_agents=3, N=5, T_final=0.5, dt=0.1)
        log = runner.run()
        # T_final / dt = 5 steps -> T+1 = 6 samples
        assert log.tube_radius_trajectory.shape == (runner.n_steps + 1,)
        np.testing.assert_allclose(log.tube_radius_trajectory, 1.5)

    def test_runner_completes_with_zero_input_controller(self) -> None:
        runner, _ = _setup(n_agents=3, N=5, T_final=0.5, dt=0.1)
        log = runner.run()
        assert log.states.shape == (runner.n_steps + 1, 3, 6)
        assert log.inputs.shape == (runner.n_steps, 3, 3)


class TestRunnerFallbackFields:
    def test_log_defaults_to_none_for_centralized(self) -> None:
        runner, _ = _setup(n_agents=3, N=5)
        log = runner.run()
        # Zero-input fake controller does not emit fallback keys; runner should leave None.
        assert log.fallback_count_per_step is None
        assert log.fallback_unsafe_count_per_step is None
        assert log.admm_iters_per_step is None

    def test_log_populates_fallback_when_present_in_info(self) -> None:
        from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
        from dmpc_uav.simulation.formation import formation_offsets
        from dmpc_uav.simulation.runner import SimulationRunner
        from dmpc_uav.tube import LinePath, VirtualTube

        class _FakeWithFallback:
            N = 5
            n_agents = 3

            def __init__(self) -> None:
                self.step = 0

            def solve_step(self, t, x_flat, p_tube_trajectory, r_tube_trajectory):
                self.step += 1
                u = np.zeros(3 * self.n_agents, dtype=np.float64)
                info = {
                    "solve_time_ms": 1.0,
                    "tube_slack": np.zeros((self.n_agents, self.N + 1)),
                    "collision_slack": np.zeros((0, self.N + 1)),
                    "fallback_count": 1,
                    "fallback_unsafe_count": 0,
                }
                if self.step % 2 == 0:
                    info["admm_iters"] = 4
                return u, info

        path = LinePath([0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        dyn = DoubleIntegrator3D()
        offsets = formation_offsets("triangle", 3, spacing=0.5)
        initial_states = np.zeros((3, 6))
        initial_states[:, 0:3] = path.position(0.0) + offsets
        runner = SimulationRunner(
            controller=_FakeWithFallback(),
            dynamics=dyn,
            tube=tube,
            offsets=offsets,
            initial_states=initial_states,
            T_final=0.5,
            dt=0.1,
            r_tube=1.5,
            d_safe=0.1,
        )
        log = runner.run()
        assert log.fallback_count_per_step is not None
        assert log.fallback_count_per_step.shape == (runner.n_steps,)
        assert int(log.fallback_count_per_step.sum()) == runner.n_steps
        assert log.fallback_unsafe_count_per_step is not None
        assert int(log.fallback_unsafe_count_per_step.sum()) == 0
        assert log.admm_iters_per_step is not None
        assert log.admm_iters_per_step.shape == (runner.n_steps,)

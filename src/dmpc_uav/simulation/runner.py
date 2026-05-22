"""Closed-loop simulation runner for the formation.

The runner is controller-agnostic: any controller that exposes a
``solve_step(t, x_flat, x_ref, p_tube) -> (u_flat, info)`` method can be plugged
in. It also expects:

* ``dynamics``    : object with ``step(x6, u3, dt)`` and ``nx == 6``.
* ``tube``        : :class:`VirtualTube` providing ``center(t)`` and ``s_of_t(t)``.
* ``offsets``     : per-agent offsets, shape ``(n_agents, 3)``.
* ``initial_states``: stacked initial state, shape ``(n_agents, 6)``.

The result is a :class:`SimulationLog` with arrays sized for both interactive
plotting and on-disk persistence (``log.save_npz(path)``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
    from dmpc_uav.tube.virtual_tube import VirtualTube


class StepController(Protocol):
    N: int

    def solve_step(
        self,
        t: float,
        x_flat: NDArray[np.float64],
        x_ref_trajectory: NDArray[np.float64],
        p_tube_trajectory: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], dict[str, Any]]: ...


@dataclass
class SimulationLog:
    t: NDArray[np.float64]
    states: NDArray[np.float64]                 # (T+1, n, 6)
    inputs: NDArray[np.float64]                 # (T,   n, 3)
    references: NDArray[np.float64]             # (T+1, n, 6)
    tube_distances: NDArray[np.float64]         # (T+1, n)
    pairwise_distances: NDArray[np.float64]     # (T+1, n_pairs)
    pair_indices: NDArray[np.int64]             # (n_pairs, 2)
    solve_times_ms: NDArray[np.float64]         # (T,)
    tube_slack_max: NDArray[np.float64]         # (T,)
    collision_slack_max: NDArray[np.float64]    # (T,)
    r_tube: float = 0.0
    d_safe: float = 0.0
    dt: float = 0.0
    predictions: NDArray[np.float64] | None = None  # (T, n, 3, N+1)
    adjacency: NDArray[np.bool_] | None = None      # (T, n, n)
    extras: dict[str, Any] = field(default_factory=dict)

    def save_npz(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        scalars = np.array([self.r_tube, self.d_safe, self.dt], dtype=np.float64)
        kwargs: dict[str, Any] = {
            "t": self.t,
            "states": self.states,
            "inputs": self.inputs,
            "references": self.references,
            "tube_distances": self.tube_distances,
            "pairwise_distances": self.pairwise_distances,
            "pair_indices": self.pair_indices,
            "solve_times_ms": self.solve_times_ms,
            "tube_slack_max": self.tube_slack_max,
            "collision_slack_max": self.collision_slack_max,
            "scalars": scalars,
        }
        if self.predictions is not None:
            kwargs["predictions"] = self.predictions
        if self.adjacency is not None:
            kwargs["adjacency"] = self.adjacency
        np.savez(str(path), **kwargs)


class SimulationRunner:
    """Closed-loop driver that ties controller, dynamics, tube and formation."""

    def __init__(
        self,
        controller: StepController,
        dynamics: DoubleIntegrator3D,
        tube: VirtualTube,
        offsets: NDArray[np.float64],
        initial_states: NDArray[np.float64],
        T_final: float,
        dt: float,
        r_tube: float,
        d_safe: float,
    ) -> None:
        self.controller = controller
        self.dynamics = dynamics
        self.tube = tube
        self.offsets: NDArray[np.float64] = np.asarray(offsets, dtype=np.float64)
        self.initial_states: NDArray[np.float64] = np.asarray(initial_states, dtype=np.float64)
        if self.offsets.ndim != 2 or self.offsets.shape[1] != 3:
            raise ValueError(f"offsets must have shape (n, 3), got {self.offsets.shape}")
        if self.initial_states.shape != (self.offsets.shape[0], 6):
            raise ValueError(
                f"initial_states must have shape ({self.offsets.shape[0]}, 6), "
                f"got {self.initial_states.shape}"
            )
        self.n_agents: int = self.offsets.shape[0]
        self.T_final: float = float(T_final)
        self.dt: float = float(dt)
        self.r_tube: float = float(r_tube)
        self.d_safe: float = float(d_safe)
        self.n_steps: int = round(T_final / dt)
        self._pairs: list[tuple[int, int]] = list(combinations(range(self.n_agents), 2))

    def _build_reference_window(self, t_k: float) -> tuple[
        NDArray[np.float64], NDArray[np.float64]
    ]:
        n = self.n_agents
        n_horizon = self.controller.N
        x_ref = np.zeros((6 * n, n_horizon + 1))
        p_tube = np.zeros((3 * n, n_horizon + 1))
        for j in range(n_horizon + 1):
            t = t_k + j * self.dt
            center = self.tube.center(t)
            tang = self.tube.path.tangent(self.tube.s_of_t(t))
            v_ref = tang * self.tube.v_nominal
            for i in range(n):
                offs = self.offsets[i]
                x_ref[i * 6: i * 6 + 3, j] = center + offs
                x_ref[i * 6 + 3: i * 6 + 6, j] = v_ref
                p_tube[i * 3: i * 3 + 3, j] = center + offs
        return x_ref, p_tube

    def _pairwise_distances(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.zeros(len(self._pairs), dtype=np.float64)
        for k, (i, j) in enumerate(self._pairs):
            out[k] = float(np.linalg.norm(positions[i] - positions[j]))
        return out

    def run(self) -> SimulationLog:
        n = self.n_agents
        T = self.n_steps
        states = np.zeros((T + 1, n, 6), dtype=np.float64)
        inputs = np.zeros((T, n, 3), dtype=np.float64)
        references = np.zeros((T + 1, n, 6), dtype=np.float64)
        tube_distances = np.zeros((T + 1, n), dtype=np.float64)
        n_pairs = len(self._pairs)
        pairwise = np.zeros((T + 1, n_pairs), dtype=np.float64)
        pair_idx = np.array(self._pairs, dtype=np.int64) if n_pairs else np.zeros((0, 2), dtype=np.int64)
        solve_ms = np.zeros(T, dtype=np.float64)
        tube_slack_max = np.zeros(T, dtype=np.float64)
        coll_slack_max = np.zeros(T, dtype=np.float64)

        states[0] = self.initial_states
        center0 = self.tube.center(0.0)
        for i in range(n):
            tube_distances[0, i] = float(np.linalg.norm(states[0, i, 0:3] - center0))
        pairwise[0] = self._pairwise_distances(states[0, :, 0:3])
        references[0, :, 0:3] = self.offsets + center0
        tang0 = self.tube.path.tangent(self.tube.s_of_t(0.0))
        references[0, :, 3:6] = tang0[None, :] * self.tube.v_nominal

        N = self.controller.N
        predictions_buf: list[NDArray[np.float64]] = []
        adjacency_buf: list[NDArray[np.bool_]] = []

        x_flat = self.initial_states.reshape(-1)
        for k in range(T):
            t_k = k * self.dt
            x_ref, p_tube = self._build_reference_window(t_k)
            u_flat, info = self.controller.solve_step(t_k, x_flat, x_ref, p_tube)
            solve_ms[k] = float(info.get("solve_time_ms", 0.0))
            tube_slack_max[k] = float(np.max(info.get("tube_slack", np.zeros(1))))
            coll = info.get("collision_slack")
            coll_slack_max[k] = float(np.max(coll)) if coll is not None and coll.size else 0.0
            x_pred = info.get("x_predicted")
            if x_pred is not None:
                arr = np.asarray(x_pred, dtype=np.float64)
                if arr.ndim == 2:
                    arr = arr.reshape(n, 6, N + 1)
                predictions_buf.append(arr[:, 0:3, :].copy())
            adj = info.get("adjacency")
            if adj is not None:
                adjacency_buf.append(np.asarray(adj, dtype=bool).copy())
            inputs[k] = u_flat.reshape(n, 3)
            x_next = np.zeros_like(x_flat)
            for i in range(n):
                x_next[i * 6: (i + 1) * 6] = self.dynamics.step(
                    x_flat[i * 6: (i + 1) * 6], u_flat[i * 3: (i + 1) * 3], self.dt
                )
            x_flat = x_next
            states[k + 1] = x_flat.reshape(n, 6)
            t_next = (k + 1) * self.dt
            center_next = self.tube.center(t_next)
            tang_next = self.tube.path.tangent(self.tube.s_of_t(t_next))
            for i in range(n):
                tube_distances[k + 1, i] = float(
                    np.linalg.norm(states[k + 1, i, 0:3] - center_next)
                )
                references[k + 1, i, 0:3] = self.offsets[i] + center_next
                references[k + 1, i, 3:6] = tang_next * self.tube.v_nominal
            pairwise[k + 1] = self._pairwise_distances(states[k + 1, :, 0:3])

        t = np.arange(T + 1, dtype=np.float64) * self.dt
        predictions_arr = (
            np.array(predictions_buf, dtype=np.float64)
            if predictions_buf else None
        )
        adjacency_arr = (
            np.array(adjacency_buf, dtype=bool) if adjacency_buf else None
        )
        return SimulationLog(
            t=t,
            states=states,
            inputs=inputs,
            references=references,
            tube_distances=tube_distances,
            pairwise_distances=pairwise,
            pair_indices=pair_idx,
            solve_times_ms=solve_ms,
            tube_slack_max=tube_slack_max,
            collision_slack_max=coll_slack_max,
            r_tube=self.r_tube,
            d_safe=self.d_safe,
            dt=self.dt,
            predictions=predictions_arr,
            adjacency=adjacency_arr,
        )


__all__ = ["SimulationLog", "SimulationRunner", "StepController"]

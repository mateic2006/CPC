"""Closed-loop simulation runner for the slalom scenario.

The controller protocol is:

    solve_step(t, x_flat, p_tube_trajectory, r_tube_trajectory) -> (u_flat, info)

where:
* ``t`` is the current simulation time,
* ``x_flat`` is the stacked state ``(6 * n_agents,)``,
* ``p_tube_trajectory`` is the tube center on the horizon ``(3 * n_agents, N+1)``
  (per-agent — replicated, since the centerline is common; kept per-agent so
  the runner can later support per-agent reference paths),
* ``r_tube_trajectory`` is the scalar tube radius on the horizon ``(N+1,)``.

The runner expects:
* ``dynamics``        : object with ``step(x6, u3, dt)`` and ``nx == 6``.
* ``tube``            : :class:`VirtualTube` providing ``center_trajectory``
                        and ``radius_trajectory``.
* ``offsets``         : nominal per-agent offsets, shape ``(n_agents, 3)``.
* ``initial_states``  : stacked initial state, shape ``(n_agents, 6)``.

The result is a :class:`SimulationLog`.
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
        p_tube_trajectory: NDArray[np.float64],
        r_tube_trajectory: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], dict[str, Any]]: ...


@dataclass
class SimulationLog:
    t: NDArray[np.float64]
    states: NDArray[np.float64]                 # (T+1, n, 6)
    inputs: NDArray[np.float64]                 # (T,   n, 3)
    tube_distances: NDArray[np.float64]         # (T+1, n)
    pairwise_distances: NDArray[np.float64]     # (T+1, n_pairs)
    pair_indices: NDArray[np.int64]             # (n_pairs, 2)
    solve_times_ms: NDArray[np.float64]         # (T,)
    tube_slack_max: NDArray[np.float64]         # (T,)
    collision_slack_max: NDArray[np.float64]    # (T,)
    formation_deviation: NDArray[np.float64]    # (T+1,)
    tube_radius_trajectory: NDArray[np.float64] # (T+1,)
    r_max: float = 0.0
    d_safe: float = 0.0
    dt: float = 0.0
    predictions: NDArray[np.float64] | None = None  # (T, n, 3, N+1)
    adjacency: NDArray[np.bool_] | None = None      # (T, n, n)
    fallback_count_per_step: NDArray[np.int64] | None = None         # (T,)
    fallback_unsafe_count_per_step: NDArray[np.int64] | None = None  # (T,)
    admm_iters_per_step: NDArray[np.int64] | None = None             # (T,)
    extras: dict[str, Any] = field(default_factory=dict)

    def save_npz(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        scalars = np.array([self.r_max, self.d_safe, self.dt], dtype=np.float64)
        kwargs: dict[str, Any] = {
            "t": self.t,
            "states": self.states,
            "inputs": self.inputs,
            "tube_distances": self.tube_distances,
            "pairwise_distances": self.pairwise_distances,
            "pair_indices": self.pair_indices,
            "solve_times_ms": self.solve_times_ms,
            "tube_slack_max": self.tube_slack_max,
            "collision_slack_max": self.collision_slack_max,
            "formation_deviation": self.formation_deviation,
            "tube_radius_trajectory": self.tube_radius_trajectory,
            "scalars": scalars,
        }
        if self.predictions is not None:
            kwargs["predictions"] = self.predictions
        if self.adjacency is not None:
            kwargs["adjacency"] = self.adjacency
        if self.fallback_count_per_step is not None:
            kwargs["fallback_count_per_step"] = self.fallback_count_per_step
        if self.fallback_unsafe_count_per_step is not None:
            kwargs["fallback_unsafe_count_per_step"] = self.fallback_unsafe_count_per_step
        if self.admm_iters_per_step is not None:
            kwargs["admm_iters_per_step"] = self.admm_iters_per_step
        np.savez(str(path), **kwargs)


class SimulationRunner:
    """Closed-loop driver tying controller, dynamics, and tube."""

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
        self.initial_states: NDArray[np.float64] = np.asarray(
            initial_states, dtype=np.float64
        )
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
        self.r_max: float = float(r_tube)
        self.d_safe: float = float(d_safe)
        self.n_steps: int = round(T_final / dt)
        self._pairs: list[tuple[int, int]] = list(combinations(range(self.n_agents), 2))
        # Precompute nominal relative offsets used by the formation_deviation logger.
        self._d_rel_nom: NDArray[np.float64] = (
            self.offsets[None, :, :] - self.offsets[:, None, :]
        )

    def _build_tube_window(
        self, t_k: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return (p_tube (3*n, N+1), r_tube (N+1,))."""
        n = self.n_agents
        N = self.controller.N
        centers = self.tube.center_trajectory(t_k, self.dt, N + 1)  # (3, N+1)
        radii = self.tube.radius_trajectory(t_k, self.dt, N + 1)    # (N+1,)
        p_tube = np.tile(centers, (n, 1))                            # (3*n, N+1)
        return p_tube, radii

    def _pairwise_distances(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.zeros(len(self._pairs), dtype=np.float64)
        for k, (i, j) in enumerate(self._pairs):
            out[k] = float(np.linalg.norm(positions[i] - positions[j]))
        return out

    def _formation_deviation(self, positions: NDArray[np.float64]) -> float:
        """Mean ||(p_j - p_i) - d_ij_nom|| over unordered pairs."""
        if not self._pairs:
            return 0.0
        total = 0.0
        for i, j in self._pairs:
            diff = (positions[j] - positions[i]) - self._d_rel_nom[i, j]
            total += float(np.linalg.norm(diff))
        return total / len(self._pairs)

    def run(self) -> SimulationLog:
        n = self.n_agents
        T = self.n_steps
        N = self.controller.N
        states = np.zeros((T + 1, n, 6), dtype=np.float64)
        inputs = np.zeros((T, n, 3), dtype=np.float64)
        tube_distances = np.zeros((T + 1, n), dtype=np.float64)
        n_pairs = len(self._pairs)
        pairwise = np.zeros((T + 1, n_pairs), dtype=np.float64)
        pair_idx = (
            np.array(self._pairs, dtype=np.int64)
            if n_pairs else np.zeros((0, 2), dtype=np.int64)
        )
        solve_ms = np.zeros(T, dtype=np.float64)
        tube_slack_max = np.zeros(T, dtype=np.float64)
        coll_slack_max = np.zeros(T, dtype=np.float64)
        form_dev = np.zeros(T + 1, dtype=np.float64)
        tube_radius_traj = np.zeros(T + 1, dtype=np.float64)

        states[0] = self.initial_states
        center0 = self.tube.center(0.0)
        for i in range(n):
            tube_distances[0, i] = float(
                np.linalg.norm(states[0, i, 0:3] - (center0 + self.offsets[i]))
            )
        pairwise[0] = self._pairwise_distances(states[0, :, 0:3])
        form_dev[0] = self._formation_deviation(states[0, :, 0:3])
        tube_radius_traj[0] = self.tube.radius(0.0)

        predictions_buf: list[NDArray[np.float64]] = []
        adjacency_buf: list[NDArray[np.bool_]] = []
        fallback_count_arr_full = np.zeros(T, dtype=np.int64)
        fallback_unsafe_arr_full = np.zeros(T, dtype=np.int64)
        admm_iters_arr_full = np.zeros(T, dtype=np.int64)
        saw_fallback_count = False
        saw_fallback_unsafe = False
        saw_admm_iters = False

        x_flat = self.initial_states.reshape(-1)
        for k in range(T):
            t_k = k * self.dt
            p_tube, r_tube_traj = self._build_tube_window(t_k)
            u_flat, info = self.controller.solve_step(t_k, x_flat, p_tube, r_tube_traj)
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
            if "fallback_count" in info:
                fallback_count_arr_full[k] = int(info["fallback_count"])
                saw_fallback_count = True
            if "fallback_unsafe_count" in info:
                fallback_unsafe_arr_full[k] = int(info["fallback_unsafe_count"])
                saw_fallback_unsafe = True
            if "admm_iters" in info:
                admm_iters_arr_full[k] = int(info["admm_iters"])
                saw_admm_iters = True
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
            for i in range(n):
                tube_distances[k + 1, i] = float(
                    np.linalg.norm(states[k + 1, i, 0:3] - (center_next + self.offsets[i]))
                )
            pairwise[k + 1] = self._pairwise_distances(states[k + 1, :, 0:3])
            form_dev[k + 1] = self._formation_deviation(states[k + 1, :, 0:3])
            tube_radius_traj[k + 1] = self.tube.radius(t_next)

        t = np.arange(T + 1, dtype=np.float64) * self.dt
        predictions_arr = (
            np.array(predictions_buf, dtype=np.float64) if predictions_buf else None
        )
        adjacency_arr = (
            np.array(adjacency_buf, dtype=bool) if adjacency_buf else None
        )
        fallback_count_arr = fallback_count_arr_full if saw_fallback_count else None
        fallback_unsafe_arr = fallback_unsafe_arr_full if saw_fallback_unsafe else None
        admm_iters_arr = admm_iters_arr_full if saw_admm_iters else None
        return SimulationLog(
            t=t,
            states=states,
            inputs=inputs,
            tube_distances=tube_distances,
            pairwise_distances=pairwise,
            pair_indices=pair_idx,
            solve_times_ms=solve_ms,
            tube_slack_max=tube_slack_max,
            collision_slack_max=coll_slack_max,
            formation_deviation=form_dev,
            tube_radius_trajectory=tube_radius_traj,
            r_max=self.r_max,
            d_safe=self.d_safe,
            dt=self.dt,
            predictions=predictions_arr,
            adjacency=adjacency_arr,
            fallback_count_per_step=fallback_count_arr,
            fallback_unsafe_count_per_step=fallback_unsafe_arr,
            admm_iters_per_step=admm_iters_arr,
        )


__all__ = ["SimulationLog", "SimulationRunner", "StepController"]

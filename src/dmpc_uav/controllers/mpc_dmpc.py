"""Distributed MPC: per-agent ``LocalMPC`` plus a Jacobi orchestrator.

Scheme
------
Parallel (Jacobi) coordination with **one** communication round per timestep:

* At the start of step ``t`` every agent's predicted trajectory is buffered.
* Each agent reads the buffer (i.e. the predictions produced at step ``t-1``),
  treats neighbour positions as fixed parameters, and solves its own NLP.
* All new predictions are committed simultaneously after every agent has
  solved.

Failure modes (and how this implementation handles them)
--------------------------------------------------------
``Symmetric deadlock at head-on conflict``
    Two agents both assume the other will give way; nobody yields. With
    a homogeneous cost this can produce oscillation. Recommended mitigation:
    break symmetry by agent ID — give lower-ID agents a slightly higher
    tracking weight on the lateral axis, or add ID-indexed micro-noise to
    cost. The current implementation does **not** do this automatically:
    asymmetry comes only from initial conditions and from formation offsets.

``LocalMPC infeasibility``
    If IPOPT fails to find a solution, ``DistributedMPC`` falls back to the
    previous step's optimal input shifted by one (``u_prev[1:]`` then
    repeating the last sample), and to ``u = 0`` if no previous solution
    exists. The corresponding agent's prediction is propagated open-loop with
    the fallback input. The failure is logged in ``info["fallback_count"]``.

The ``LocalMPC`` NLP pre-allocates collision-constraint slots for every
*other* agent, gated by a per-neighbour ``d_safe`` parameter. Setting that
parameter to ``0`` deactivates the constraint without rebuilding ``Opti``,
so the NLP shape stays constant when the communication topology changes.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from dmpc_uav.controllers.comm_graph import CommunicationGraph

if TYPE_CHECKING:
    from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D


class LocalMPC:
    """One agent's local MPC subproblem."""

    def __init__(
        self,
        agent_id: int,
        n_other: int,
        dynamics: DoubleIntegrator3D,
        dt: float,
        N: int,
        Q: ArrayLike,
        R: ArrayLike,
        Q_terminal: ArrayLike,
        u_min: ArrayLike,
        u_max: ArrayLike,
        r_tube: float,
        slack_penalty_tube: float,
        slack_penalty_collision: float,
    ) -> None:
        if N < 1:
            raise ValueError(f"Horizon N must be >= 1, got {N}")
        if n_other < 0:
            raise ValueError(f"n_other must be >= 0, got {n_other}")

        self.agent_id: int = agent_id
        self.n_other: int = n_other
        self.nx: int = dynamics.nx
        self.nu: int = dynamics.nu
        self.dt: float = dt
        self.N: int = N
        self.r_tube: float = float(r_tube)
        self.slack_penalty_tube: float = float(slack_penalty_tube)
        self.slack_penalty_collision: float = float(slack_penalty_collision)

        self.Q: NDArray[np.float64] = _as_square(Q, self.nx, "Q")
        self.R: NDArray[np.float64] = _as_square(R, self.nu, "R")
        self.Q_terminal: NDArray[np.float64] = _as_square(Q_terminal, self.nx, "Q_terminal")
        self.u_min: NDArray[np.float64] = np.asarray(u_min, dtype=np.float64).reshape(self.nu)
        self.u_max: NDArray[np.float64] = np.asarray(u_max, dtype=np.float64).reshape(self.nu)

        a_d, b_d = dynamics.matrices(dt)
        self._A: NDArray[np.float64] = a_d
        self._B: NDArray[np.float64] = b_d

        self._build_opti()
        self._u_prev: NDArray[np.float64] | None = None
        self._x_prev: NDArray[np.float64] | None = None
        self._eps_prev: NDArray[np.float64] | None = None

    def _build_opti(self) -> None:
        opti = ca.Opti()
        x = opti.variable(self.nx, self.N + 1)
        u = opti.variable(self.nu, self.N)
        eps_tube = opti.variable(self.N + 1)
        if self.n_other > 0:
            delta_coll = opti.variable(self.n_other, self.N + 1)
        else:
            delta_coll = ca.MX.zeros(0, self.N + 1)

        x0 = opti.parameter(self.nx)
        x_ref = opti.parameter(self.nx, self.N + 1)
        p_tube = opti.parameter(3, self.N + 1)
        p_neighbors = opti.parameter(3 * self.n_other, self.N + 1) if self.n_other > 0 else None
        d_safe_per_n = opti.parameter(self.n_other) if self.n_other > 0 else None

        a = ca.DM(self._A)
        b = ca.DM(self._B)
        q = ca.DM(self.Q)
        r = ca.DM(self.R)
        q_t = ca.DM(self.Q_terminal)

        cost = ca.MX(0)
        for k in range(self.N):
            err = x[:, k] - x_ref[:, k]
            cost = cost + err.T @ q @ err + u[:, k].T @ r @ u[:, k]
        err_n = x[:, self.N] - x_ref[:, self.N]
        cost = cost + err_n.T @ q_t @ err_n
        cost = cost + self.slack_penalty_tube * ca.sum1(eps_tube)
        if self.n_other > 0:
            cost = cost + self.slack_penalty_collision * ca.sum1(ca.sum2(delta_coll))
        opti.minimize(cost)

        opti.subject_to(x[:, 0] == x0)
        for k in range(self.N):
            opti.subject_to(x[:, k + 1] == a @ x[:, k] + b @ u[:, k])
            opti.subject_to(opti.bounded(self.u_min, u[:, k], self.u_max))
        for k in range(self.N + 1):
            dp = x[0:3, k] - p_tube[:, k]
            r_eff = self.r_tube + eps_tube[k]
            opti.subject_to(dp.T @ dp <= r_eff * r_eff)
            opti.subject_to(eps_tube[k] >= 0)

        if self.n_other > 0 and p_neighbors is not None and d_safe_per_n is not None:
            for m in range(self.n_other):
                ps = slice(m * 3, (m + 1) * 3)
                for k in range(self.N + 1):
                    dp = x[0:3, k] - p_neighbors[ps, k]
                    opti.subject_to(
                        dp.T @ dp >= d_safe_per_n[m] ** 2 - delta_coll[m, k]
                    )
                    opti.subject_to(delta_coll[m, k] >= 0)

        opts = {
            "print_time": False,
            "ipopt": {
                "print_level": 0,
                "sb": "yes",
                "max_iter": 200,
                "tol": 1e-6,
            },
        }
        opti.solver("ipopt", opts)

        self._opti = opti
        self._var_x = x
        self._var_u = u
        self._var_eps = eps_tube
        self._var_delta = delta_coll
        self._par_x0 = x0
        self._par_xref = x_ref
        self._par_ptube = p_tube
        self._par_pneighbors = p_neighbors
        self._par_dsafe = d_safe_per_n

    def solve(
        self,
        x_current: ArrayLike,
        x_ref_trajectory: ArrayLike,
        p_tube_trajectory: ArrayLike,
        neighbor_predictions: ArrayLike,
        d_safe_per_neighbor: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
        """Solve and return ``(u_first, x_predicted, info)``.

        Args:
            x_current: shape ``(6,)``.
            x_ref_trajectory: shape ``(6, N+1)``.
            p_tube_trajectory: shape ``(3, N+1)``.
            neighbor_predictions: shape ``(n_other, 3, N+1)``.
            d_safe_per_neighbor: shape ``(n_other,)``; 0 disables a slot.
        """
        x0 = np.asarray(x_current, dtype=np.float64).reshape(self.nx)
        x_ref = np.asarray(x_ref_trajectory, dtype=np.float64)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64)
        if x_ref.shape != (self.nx, self.N + 1):
            raise ValueError(
                f"x_ref must have shape ({self.nx}, {self.N + 1}), got {x_ref.shape}"
            )
        if p_tube.shape != (3, self.N + 1):
            raise ValueError(
                f"p_tube must have shape (3, {self.N + 1}), got {p_tube.shape}"
            )

        self._opti.set_value(self._par_x0, x0)
        self._opti.set_value(self._par_xref, x_ref)
        self._opti.set_value(self._par_ptube, p_tube)

        if self.n_other > 0:
            assert self._par_pneighbors is not None
            assert self._par_dsafe is not None
            np_arr = np.asarray(neighbor_predictions, dtype=np.float64)
            if np_arr.shape != (self.n_other, 3, self.N + 1):
                raise ValueError(
                    f"neighbor_predictions must be ({self.n_other}, 3, {self.N + 1}), "
                    f"got {np_arr.shape}"
                )
            self._opti.set_value(self._par_pneighbors, np_arr.reshape(3 * self.n_other, self.N + 1))
            d_arr = np.asarray(d_safe_per_neighbor, dtype=np.float64).reshape(self.n_other)
            self._opti.set_value(self._par_dsafe, d_arr)

        if self._u_prev is not None and self._x_prev is not None:
            u_warm = np.zeros((self.nu, self.N))
            u_warm[:, : self.N - 1] = self._u_prev[:, 1:]
            u_warm[:, -1] = self._u_prev[:, -1]
            x_warm = np.zeros((self.nx, self.N + 1))
            x_warm[:, : self.N] = self._x_prev[:, 1:]
            x_warm[:, -1] = self._A @ self._x_prev[:, -1] + self._B @ u_warm[:, -1]
            self._opti.set_initial(self._var_u, u_warm)
            self._opti.set_initial(self._var_x, x_warm)
        else:
            self._opti.set_initial(self._var_x, np.tile(x0[:, None], (1, self.N + 1)))
            self._opti.set_initial(self._var_u, np.zeros((self.nu, self.N)))
        if self._eps_prev is not None:
            eps_warm = np.zeros(self.N + 1)
            eps_warm[: self.N] = self._eps_prev[1:]
            eps_warm[-1] = self._eps_prev[-1]
            self._opti.set_initial(self._var_eps, eps_warm)
        else:
            self._opti.set_initial(self._var_eps, np.zeros(self.N + 1))

        t0 = time.perf_counter()
        sol = self._opti.solve()
        solve_ms = (time.perf_counter() - t0) * 1000.0

        u_opt = np.asarray(sol.value(self._var_u), dtype=np.float64).reshape(self.nu, self.N)
        x_opt = np.asarray(sol.value(self._var_x), dtype=np.float64).reshape(self.nx, self.N + 1)
        eps_opt = np.asarray(sol.value(self._var_eps), dtype=np.float64).reshape(self.N + 1)

        self._u_prev = u_opt
        self._x_prev = x_opt
        self._eps_prev = eps_opt

        info: dict[str, Any] = {
            "solve_time_ms": solve_ms,
            "tube_slack_max": float(np.max(eps_opt)),
        }
        return u_opt[:, 0].copy(), x_opt.copy(), info


class DistributedMPC:
    """Jacobi-style distributed MPC orchestrator for ``n_agents`` agents."""

    def __init__(
        self,
        dynamics: DoubleIntegrator3D,
        dt: float,
        N: int,
        n_agents: int,
        Q: ArrayLike,
        R: ArrayLike,
        Q_terminal: ArrayLike,
        u_min: ArrayLike,
        u_max: ArrayLike,
        r_tube: float,
        d_safe: float,
        slack_penalty_tube: float,
        slack_penalty_collision: float,
        comm_graph: CommunicationGraph,
    ) -> None:
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if comm_graph.n_agents != n_agents:
            raise ValueError("comm_graph.n_agents mismatch")
        if r_tube <= 0:
            raise ValueError(f"r_tube must be positive, got {r_tube}")

        self.n_agents: int = n_agents
        self.dt: float = dt
        self.N: int = N
        self.d_safe: float = float(d_safe)
        self.r_tube: float = float(r_tube)
        self.comm_graph: CommunicationGraph = comm_graph

        self.local_mpcs: list[LocalMPC] = [
            LocalMPC(
                agent_id=i,
                n_other=n_agents - 1,
                dynamics=dynamics,
                dt=dt,
                N=N,
                Q=Q,
                R=R,
                Q_terminal=Q_terminal,
                u_min=u_min,
                u_max=u_max,
                r_tube=r_tube,
                slack_penalty_tube=slack_penalty_tube,
                slack_penalty_collision=slack_penalty_collision,
            )
            for i in range(n_agents)
        ]
        # predictions[i] holds agent i's last predicted position trajectory.
        self._predictions: list[NDArray[np.float64] | None] = [None] * n_agents
        # Last applied input (for fallback shift).
        self._u_last: list[NDArray[np.float64] | None] = [None] * n_agents
        self._A: NDArray[np.float64] = dynamics.matrices(dt)[0]
        self._B: NDArray[np.float64] = dynamics.matrices(dt)[1]
        self._fallback_total: int = 0

    def _other_indices(self, i: int) -> list[int]:
        return [j for j in range(self.n_agents) if j != i]

    def _ensure_buffer(self, x_flat: NDArray[np.float64]) -> None:
        for i in range(self.n_agents):
            if self._predictions[i] is None:
                p_i = x_flat[i * 6: i * 6 + 3]
                self._predictions[i] = np.tile(p_i[:, None], (1, self.N + 1))

    def _fallback(self, i: int, x_i: NDArray[np.float64]) -> tuple[
        NDArray[np.float64], NDArray[np.float64]
    ]:
        """Return ``(u_first, x_predicted)`` when ``LocalMPC`` fails."""
        u_prev = self._u_last[i]
        u_traj = np.zeros((3, self.N), dtype=np.float64)
        if u_prev is not None:
            u_traj[:, : self.N - 1] = u_prev[:, 1:]
            u_traj[:, -1] = u_prev[:, -1]
        x_traj = np.zeros((6, self.N + 1), dtype=np.float64)
        x_traj[:, 0] = x_i
        for k in range(self.N):
            x_traj[:, k + 1] = self._A @ x_traj[:, k] + self._B @ u_traj[:, k]
        return u_traj[:, 0].copy(), x_traj

    def solve_step(
        self,
        t: float,
        x_flat: ArrayLike,
        x_ref_trajectory: ArrayLike,
        p_tube_trajectory: ArrayLike,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        x_arr = np.asarray(x_flat, dtype=np.float64).reshape(self.n_agents * 6)
        x_ref = np.asarray(x_ref_trajectory, dtype=np.float64).reshape(self.n_agents * 6, self.N + 1)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64).reshape(
            self.n_agents * 3, self.N + 1
        )

        positions = x_arr.reshape(self.n_agents, 6)[:, 0:3]
        self.comm_graph.update(positions)
        self._ensure_buffer(x_arr)

        snapshot = [pred.copy() for pred in self._predictions if pred is not None]
        # snapshot is one per agent in order 0..n-1.

        u_full = np.zeros(self.n_agents * 3, dtype=np.float64)
        new_predictions: list[NDArray[np.float64]] = [
            np.zeros((3, self.N + 1)) for _ in range(self.n_agents)
        ]
        full_state_predictions = np.zeros((self.n_agents, 6, self.N + 1), dtype=np.float64)
        solve_ms = np.zeros(self.n_agents, dtype=np.float64)
        n_neighbors = np.zeros(self.n_agents, dtype=np.int64)
        tube_slack_max = np.zeros(self.n_agents, dtype=np.float64)
        fallback_count = 0

        for i in range(self.n_agents):
            others = self._other_indices(i)
            neighbor_preds = np.stack([snapshot[j] for j in others], axis=0)
            ngh = set(self.comm_graph.neighbors(i))
            d_safe_vec = np.array(
                [self.d_safe if j in ngh else 0.0 for j in others],
                dtype=np.float64,
            )
            n_neighbors[i] = len(ngh)
            x_i = x_arr[i * 6: (i + 1) * 6]
            x_ref_i = x_ref[i * 6: (i + 1) * 6, :]
            p_tube_i = p_tube[i * 3: (i + 1) * 3, :]
            try:
                u_first, x_pred, info_i = self.local_mpcs[i].solve(
                    x_i, x_ref_i, p_tube_i, neighbor_preds, d_safe_vec
                )
                solve_ms[i] = float(info_i["solve_time_ms"])
                tube_slack_max[i] = float(info_i["tube_slack_max"])
            except Exception:
                u_first, x_pred = self._fallback(i, x_i)
                fallback_count += 1
                solve_ms[i] = 0.0
            u_full[i * 3: (i + 1) * 3] = u_first
            new_predictions[i] = x_pred[0:3, :].copy()
            full_state_predictions[i] = x_pred
            u_last = self._u_last[i]
            if u_last is not None:
                u_last[:, : self.N - 1] = u_last[:, 1:]
                u_last[:, -1] = u_first
            else:
                u_buf = np.zeros((3, self.N))
                u_buf[:, 0] = u_first
                self._u_last[i] = u_buf

        # Disagreement: how much each agent's prediction changed from the
        # snapshot the others were using.
        disagreement = 0.0
        for i in range(self.n_agents):
            assert self._predictions[i] is not None
            disagreement += float(
                np.mean(np.linalg.norm(new_predictions[i] - snapshot[i], axis=0))
            )
        disagreement /= max(1, self.n_agents)

        # Commit.
        self._predictions = list(new_predictions)
        self._fallback_total += fallback_count

        info: dict[str, Any] = {
            "t": float(t),
            "solve_time_ms": float(solve_ms.max()),
            "solve_time_per_agent_ms": solve_ms,
            "tube_slack": tube_slack_max[:, None],  # (n, 1) for runner compatibility
            "collision_slack": np.zeros((0, self.N + 1)),  # logged separately
            "n_neighbors": n_neighbors,
            "disagreement": disagreement,
            "fallback_count": fallback_count,
            "x_predicted": full_state_predictions,
            "adjacency": self.comm_graph.adjacency(),
        }
        return u_full, info

    @property
    def fallback_total(self) -> int:
        return self._fallback_total


def _as_square(value: ArrayLike, n: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (n,):
            raise ValueError(f"{name} as 1D must have length {n}, got {arr.shape}")
        return np.diag(arr)
    if arr.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n},{n}) or be length-{n} diagonal")
    return arr

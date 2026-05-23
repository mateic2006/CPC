"""Distributed MPC: per-agent LocalMPC + Jacobi orchestrator.

Each LocalMPC solves a private NLP with neighbour positions frozen at the
snapshot taken at the start of the step (parallel Jacobi sweep).

Cost (per agent i):
    u^T R u (effort)
  + w_path  * ||p_i - c||^2 + w_path_term at k=N
  + w_form  * sum_{j in N(i)} ||(p_j_snapshot - p_i) - d_ij_nom||^2  (+ terminal)
  + w_vel   * ||v_i||^2 (+ terminal)
  + slack penalties on tube and collision.

Variable r_tube on the horizon. Collision constraints pre-allocated for every
other agent and gated by a d_safe parameter (0 deactivates the slot without
rebuilding Opti).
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


def _classify_fallback(
    x_pred: NDArray[np.float64],
    p_tube_i: NDArray[np.float64],
    r_tube: NDArray[np.float64],
    neighbor_preds: NDArray[np.float64],
    d_safe: float,
    tol: float = 1e-4,
) -> bool:
    """Return True if the fallback rollout violates tube membership or d_safe.

    Args:
        x_pred: Fallback state rollout for one agent, shape ``(6, N+1)``.
        p_tube_i: Tube center on the horizon, shape ``(3, N+1)``.
        r_tube: Tube radius on the horizon, shape ``(N+1,)``.
        neighbor_preds: Snapshot of every other agent's predicted positions,
            shape ``(n_other, 3, N+1)``. Pass an empty array
            ``np.zeros((0, 3, N+1))`` if no neighbors.
        d_safe: Pairwise safety distance.
        tol: Numerical tolerance absorbing rollout noise.

    Returns:
        ``True`` if ``∃k`` such that ``||p_i(k) - c(k)|| > r(k) + tol`` OR
        ``∃(j, k)`` such that ``||p_i(k) - p_j(k)|| < d_safe - tol``.
    """
    p_i = x_pred[0:3, :]
    tube_dist = np.linalg.norm(p_i - p_tube_i, axis=0)
    if bool(np.any(tube_dist > r_tube + tol)):
        return True
    for j_idx in range(neighbor_preds.shape[0]):
        diff = p_i - neighbor_preds[j_idx]
        pair_dist = np.linalg.norm(diff, axis=0)
        if bool(np.any(pair_dist < d_safe - tol)):
            return True
    return False


class LocalMPC:
    """One agent's local MPC subproblem (slalom formulation)."""

    def __init__(
        self,
        agent_id: int,
        n_other: int,
        dynamics: DoubleIntegrator3D,
        dt: float,
        N: int,
        d_ij_nom_others: NDArray[np.float64],  # (n_other, 3) — j-th row is d_{i,j}_nom
        R: ArrayLike,
        w_path: float,
        w_form: float,
        w_vel: float,
        w_path_term: float,
        w_form_term: float,
        u_min: ArrayLike,
        u_max: ArrayLike,
        slack_penalty_tube: float,
        slack_penalty_collision: float,
        rho: float = 0.0,
    ) -> None:
        if N < 1:
            raise ValueError(f"Horizon N must be >= 1, got {N}")
        if n_other < 0:
            raise ValueError(f"n_other must be >= 0, got {n_other}")
        if rho < 0:
            raise ValueError(f"rho must be non-negative, got {rho}")
        d_arr = np.asarray(d_ij_nom_others, dtype=np.float64)
        if d_arr.shape != (n_other, 3):
            raise ValueError(
                f"d_ij_nom_others must have shape ({n_other}, 3), got {d_arr.shape}"
            )

        self.agent_id: int = agent_id
        self.n_other: int = n_other
        self.nx: int = dynamics.nx
        self.nu: int = dynamics.nu
        self.dt: float = dt
        self.N: int = N
        self.d_ij_nom_others: NDArray[np.float64] = d_arr
        self.w_path: float = float(w_path)
        self.w_form: float = float(w_form)
        self.w_vel: float = float(w_vel)
        self.w_path_term: float = float(w_path_term)
        self.w_form_term: float = float(w_form_term)
        self.slack_penalty_tube: float = float(slack_penalty_tube)
        self.slack_penalty_collision: float = float(slack_penalty_collision)
        self.rho: float = float(rho)

        self.R: NDArray[np.float64] = _as_square(R, self.nu, "R")
        self.u_min: NDArray[np.float64] = np.asarray(u_min, dtype=np.float64).reshape(self.nu)
        self.u_max: NDArray[np.float64] = np.asarray(u_max, dtype=np.float64).reshape(self.nu)
        if np.any(self.u_min > self.u_max):
            raise ValueError("u_min must be <= u_max element-wise")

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
        p_tube = opti.parameter(3, self.N + 1)
        r_tube = opti.parameter(self.N + 1)
        p_neighbors = (
            opti.parameter(3 * self.n_other, self.N + 1) if self.n_other > 0 else None
        )
        d_safe_per_n = opti.parameter(self.n_other) if self.n_other > 0 else None
        z_neighbors = (
            opti.parameter(3 * self.n_other, self.N + 1) if self.n_other > 0 else None
        )
        dual_neighbors = (
            opti.parameter(3 * self.n_other, self.N + 1) if self.n_other > 0 else None
        )

        a = ca.DM(self._A)
        b = ca.DM(self._B)
        r_mat = ca.DM(self.R)

        cost = ca.MX(0)
        # Effort.
        for k in range(self.N):
            cost = cost + u[:, k].T @ r_mat @ u[:, k]
        # Path attraction + velocity damping.
        for k in range(self.N):
            dp = x[0:3, k] - p_tube[:, k]
            cost = cost + self.w_path * (dp.T @ dp)
            vi = x[3:6, k]
            cost = cost + self.w_vel * (vi.T @ vi)
        dp_n = x[0:3, self.N] - p_tube[:, self.N]
        cost = cost + self.w_path_term * (dp_n.T @ dp_n)
        v_n = x[3:6, self.N]
        cost = cost + self.w_vel * (v_n.T @ v_n)
        # Formation cost vs frozen neighbours.
        if self.n_other > 0 and p_neighbors is not None:
            for m in range(self.n_other):
                ps = slice(m * 3, (m + 1) * 3)
                d_nom = ca.DM(self.d_ij_nom_others[m])
                for k in range(self.N):
                    e = p_neighbors[ps, k] - x[0:3, k] - d_nom
                    cost = cost + self.w_form * (e.T @ e)
                e_n = p_neighbors[ps, self.N] - x[0:3, self.N] - d_nom
                cost = cost + self.w_form_term * (e_n.T @ e_n)
        # ADMM consensus term: (rho/2) * sum_j sum_k ||p_i(k) - z_j(k)||^2 + (p_i - z_j).T @ mu_j.
        # rho=0 ⇒ entire term is zero (skipped at build time for performance).
        if (
            self.n_other > 0
            and z_neighbors is not None
            and dual_neighbors is not None
            and self.rho > 0.0
        ):
            for m in range(self.n_other):
                ps = slice(m * 3, (m + 1) * 3)
                for k in range(self.N + 1):
                    diff = x[0:3, k] - z_neighbors[ps, k]
                    cost = cost + (self.rho / 2.0) * (diff.T @ diff)
                    cost = cost + diff.T @ dual_neighbors[ps, k]
        # Slacks.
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
            r_eff = r_tube[k] + eps_tube[k]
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
        self._par_ptube = p_tube
        self._par_rtube = r_tube
        self._par_pneighbors = p_neighbors
        self._par_dsafe = d_safe_per_n
        self._par_zneighbors = z_neighbors
        self._par_dual = dual_neighbors

    def solve(
        self,
        x_current: ArrayLike,
        p_tube_trajectory: ArrayLike,
        r_tube_trajectory: ArrayLike,
        neighbor_predictions: ArrayLike,
        d_safe_per_neighbor: ArrayLike,
        z_neighbors: ArrayLike | None = None,
        dual_neighbors: ArrayLike | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
        """Solve and return ``(u_first, x_predicted, info)``.

        Args:
            x_current: Current state, shape ``(6,)``.
            p_tube_trajectory: Tube center on the horizon, shape ``(3, N + 1)``.
            r_tube_trajectory: Tube radius on the horizon, shape ``(N + 1,)``.
                Must be strictly positive at every index.
            neighbor_predictions: Frozen neighbour position snapshots,
                shape ``(n_other, 3, N + 1)``.
            d_safe_per_neighbor: Per-neighbour safety distance, shape
                ``(n_other,)``. Setting an entry to 0 deactivates that
                slot's collision constraint without rebuilding ``Opti``.
            z_neighbors: Optional ADMM consensus variables, shape
                ``(n_other, 3, N + 1)``. Defaults to ``None``; required
                only when ``rho > 0``. When ``None``, the corresponding
                Opti parameter is set to zeros (no-op at ``rho = 0``).
            dual_neighbors: Optional ADMM dual variables (scaled Lagrange
                multipliers), shape ``(n_other, 3, N + 1)``. Defaults to
                ``None``; required only when ``rho > 0``. When ``None``,
                the corresponding Opti parameter is set to zeros.

        Returns:
            ``(u_first, x_predicted, info)`` where ``u_first`` has shape
            ``(3,)``, ``x_predicted`` has shape ``(6, N + 1)``, and
            ``info`` contains ``solve_time_ms`` and ``tube_slack_max``.
        """
        x0 = np.asarray(x_current, dtype=np.float64).reshape(self.nx)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64)
        r_tube = np.asarray(r_tube_trajectory, dtype=np.float64)
        if p_tube.shape != (3, self.N + 1):
            raise ValueError(f"p_tube must have shape (3, {self.N + 1}), got {p_tube.shape}")
        if r_tube.shape != (self.N + 1,):
            raise ValueError(f"r_tube must have shape ({self.N + 1},), got {r_tube.shape}")
        if np.any(r_tube <= 0):
            raise ValueError(
                f"r_tube_trajectory must be strictly positive, got min={r_tube.min()}"
            )

        self._opti.set_value(self._par_x0, x0)
        self._opti.set_value(self._par_ptube, p_tube)
        self._opti.set_value(self._par_rtube, r_tube)

        if self.n_other > 0:
            assert self._par_pneighbors is not None
            assert self._par_dsafe is not None
            np_arr = np.asarray(neighbor_predictions, dtype=np.float64)
            if np_arr.shape != (self.n_other, 3, self.N + 1):
                raise ValueError(
                    f"neighbor_predictions must be ({self.n_other}, 3, {self.N + 1}), "
                    f"got {np_arr.shape}"
                )
            self._opti.set_value(
                self._par_pneighbors, np_arr.reshape(3 * self.n_other, self.N + 1)
            )
            d_arr = np.asarray(d_safe_per_neighbor, dtype=np.float64).reshape(self.n_other)
            self._opti.set_value(self._par_dsafe, d_arr)

        if (
            self.n_other > 0
            and self._par_zneighbors is not None
            and self._par_dual is not None
        ):
            if z_neighbors is None:
                z_arr = np.zeros((self.n_other, 3, self.N + 1), dtype=np.float64)
            else:
                z_arr = np.asarray(z_neighbors, dtype=np.float64)
                if z_arr.shape != (self.n_other, 3, self.N + 1):
                    raise ValueError(
                        f"z_neighbors must be ({self.n_other}, 3, {self.N + 1}), "
                        f"got {z_arr.shape}"
                    )
            if dual_neighbors is None:
                dual_arr = np.zeros((self.n_other, 3, self.N + 1), dtype=np.float64)
            else:
                dual_arr = np.asarray(dual_neighbors, dtype=np.float64)
                if dual_arr.shape != (self.n_other, 3, self.N + 1):
                    raise ValueError(
                        f"dual_neighbors must be ({self.n_other}, 3, {self.N + 1}), "
                        f"got {dual_arr.shape}"
                    )
            self._opti.set_value(
                self._par_zneighbors, z_arr.reshape(3 * self.n_other, self.N + 1)
            )
            self._opti.set_value(
                self._par_dual, dual_arr.reshape(3 * self.n_other, self.N + 1)
            )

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
    """Jacobi-style distributed MPC orchestrator (slalom formulation)."""

    def __init__(
        self,
        dynamics: DoubleIntegrator3D,
        dt: float,
        N: int,
        n_agents: int,
        d_rel_nom: NDArray[np.float64],
        R: ArrayLike,
        w_path: float,
        w_form: float,
        w_vel: float,
        w_path_term: float,
        w_form_term: float,
        u_min: ArrayLike,
        u_max: ArrayLike,
        d_safe: float,
        slack_penalty_tube: float,
        slack_penalty_collision: float,
        comm_graph: CommunicationGraph,
    ) -> None:
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if comm_graph.n_agents != n_agents:
            raise ValueError("comm_graph.n_agents mismatch")
        if d_safe < 0:
            raise ValueError(f"d_safe must be non-negative, got {d_safe}")
        d_rel = np.asarray(d_rel_nom, dtype=np.float64)
        if d_rel.shape != (n_agents, n_agents, 3):
            raise ValueError(
                f"d_rel_nom must have shape ({n_agents}, {n_agents}, 3), got {d_rel.shape}"
            )

        self.n_agents: int = n_agents
        self.dt: float = dt
        self.N: int = N
        self.d_safe: float = float(d_safe)
        self.comm_graph: CommunicationGraph = comm_graph

        self.local_mpcs: list[LocalMPC] = []
        for i in range(n_agents):
            others = [j for j in range(n_agents) if j != i]
            d_ij_nom_others = np.stack([d_rel[i, j] for j in others], axis=0)
            self.local_mpcs.append(
                LocalMPC(
                    agent_id=i,
                    n_other=n_agents - 1,
                    dynamics=dynamics,
                    dt=dt,
                    N=N,
                    d_ij_nom_others=d_ij_nom_others,
                    R=R,
                    w_path=w_path,
                    w_form=w_form,
                    w_vel=w_vel,
                    w_path_term=w_path_term,
                    w_form_term=w_form_term,
                    u_min=u_min,
                    u_max=u_max,
                    slack_penalty_tube=slack_penalty_tube,
                    slack_penalty_collision=slack_penalty_collision,
                )
            )
        self._predictions: list[NDArray[np.float64] | None] = [None] * n_agents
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
        p_tube_trajectory: ArrayLike,
        r_tube_trajectory: ArrayLike,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        x_arr = np.asarray(x_flat, dtype=np.float64).reshape(self.n_agents * 6)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64).reshape(
            self.n_agents * 3, self.N + 1
        )
        r_tube = np.asarray(r_tube_trajectory, dtype=np.float64).reshape(self.N + 1)

        positions = x_arr.reshape(self.n_agents, 6)[:, 0:3]
        self.comm_graph.update(positions)
        self._ensure_buffer(x_arr)

        assert all(p is not None for p in self._predictions), (
            "predictions buffer not initialized; call _ensure_buffer first"
        )
        snapshot = [pred.copy() for pred in self._predictions]  # type: ignore[union-attr]

        u_full = np.zeros(self.n_agents * 3, dtype=np.float64)
        new_predictions: list[NDArray[np.float64]] = [
            np.zeros((3, self.N + 1)) for _ in range(self.n_agents)
        ]
        full_state_predictions = np.zeros((self.n_agents, 6, self.N + 1), dtype=np.float64)
        solve_ms = np.zeros(self.n_agents, dtype=np.float64)
        n_neighbors = np.zeros(self.n_agents, dtype=np.int64)
        tube_slack_max = np.zeros(self.n_agents, dtype=np.float64)
        fallback_count = 0
        fallback_unsafe_count = 0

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
            p_tube_i = p_tube[i * 3: (i + 1) * 3, :]
            try:
                u_first, x_pred, info_i = self.local_mpcs[i].solve(
                    x_i, p_tube_i, r_tube, neighbor_preds, d_safe_vec
                )
                solve_ms[i] = float(info_i["solve_time_ms"])
                tube_slack_max[i] = float(info_i["tube_slack_max"])
            except Exception:
                u_first, x_pred = self._fallback(i, x_i)
                fallback_count += 1
                if _classify_fallback(
                    x_pred, p_tube_i, r_tube, neighbor_preds, self.d_safe
                ):
                    fallback_unsafe_count += 1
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

        disagreement = 0.0
        for i in range(self.n_agents):
            assert self._predictions[i] is not None
            disagreement += float(
                np.mean(np.linalg.norm(new_predictions[i] - snapshot[i], axis=0))
            )
        disagreement /= max(1, self.n_agents)

        self._predictions = list(new_predictions)
        self._fallback_total += fallback_count

        info: dict[str, Any] = {
            "t": float(t),
            "solve_time_ms": float(solve_ms.max()),
            "solve_time_per_agent_ms": solve_ms,
            "tube_slack": tube_slack_max[:, None],
            "collision_slack": np.zeros((0, self.N + 1)),
            "n_neighbors": n_neighbors,
            "disagreement": disagreement,
            "fallback_count": fallback_count,
            "fallback_unsafe_count": fallback_unsafe_count,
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


class ADMMDistributedMPC:
    """Distributed MPC with synchronous round-robin ADMM coordination.

    Each step runs up to ``max_iters`` ADMM iterations. Within an iteration:
    1. Each LocalMPC solves with the current consensus ``z`` and dual ``mu``.
    2. ``z_ij = (p_i_pred + p_j_pred)/2 + (mu_ji - mu_ij)/(2 rho)`` for every edge.
    3. ``mu_ij = mu_ij + rho * (p_i_pred - z_ij)`` per agent per neighbour.
    4. Stop early if ``r_prim < tol_prim`` AND ``r_dual < tol_dual``.

    Warm-starts ``z`` and ``mu`` across steps by shifting them one step forward.

    Args:
        dynamics, dt, N, n_agents, d_rel_nom, R, w_*, u_min, u_max, d_safe,
        slack_penalty_*: same as :class:`DistributedMPC`.
        comm_graph: :class:`CommunicationGraph` driving the active edge set.
        rho: ADMM penalty parameter (must be > 1e-6).
        max_iters: hard upper bound on ADMM iterations per step.
        tol_prim, tol_dual: early-stop residual tolerances.
    """

    def __init__(
        self,
        dynamics: DoubleIntegrator3D,
        dt: float,
        N: int,
        n_agents: int,
        d_rel_nom: NDArray[np.float64],
        R: ArrayLike,
        w_path: float,
        w_form: float,
        w_vel: float,
        w_path_term: float,
        w_form_term: float,
        u_min: ArrayLike,
        u_max: ArrayLike,
        d_safe: float,
        slack_penalty_tube: float,
        slack_penalty_collision: float,
        comm_graph: CommunicationGraph,
        rho: float,
        max_iters: int,
        tol_prim: float,
        tol_dual: float,
    ) -> None:
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if comm_graph.n_agents != n_agents:
            raise ValueError("comm_graph.n_agents mismatch")
        if d_safe < 0:
            raise ValueError(f"d_safe must be non-negative, got {d_safe}")
        if rho < 1e-6:
            raise ValueError(f"rho must be > 1e-6, got {rho}")
        if max_iters < 1:
            raise ValueError(f"max_iters must be >= 1, got {max_iters}")
        if tol_prim < 0 or tol_dual < 0:
            raise ValueError("tol_prim and tol_dual must be non-negative")
        d_rel = np.asarray(d_rel_nom, dtype=np.float64)
        if d_rel.shape != (n_agents, n_agents, 3):
            raise ValueError(
                f"d_rel_nom must have shape ({n_agents}, {n_agents}, 3), got {d_rel.shape}"
            )

        self.n_agents: int = n_agents
        self.dt: float = dt
        self.N: int = N
        self.d_safe: float = float(d_safe)
        self.comm_graph: CommunicationGraph = comm_graph
        self.rho: float = float(rho)
        self.max_iters: int = int(max_iters)
        self.tol_prim: float = float(tol_prim)
        self.tol_dual: float = float(tol_dual)

        self.local_mpcs: list[LocalMPC] = []
        for i in range(n_agents):
            others = [j for j in range(n_agents) if j != i]
            d_ij_nom_others = np.stack([d_rel[i, j] for j in others], axis=0)
            self.local_mpcs.append(
                LocalMPC(
                    agent_id=i,
                    n_other=n_agents - 1,
                    dynamics=dynamics,
                    dt=dt,
                    N=N,
                    d_ij_nom_others=d_ij_nom_others,
                    R=R,
                    w_path=w_path,
                    w_form=w_form,
                    w_vel=w_vel,
                    w_path_term=w_path_term,
                    w_form_term=w_form_term,
                    u_min=u_min,
                    u_max=u_max,
                    slack_penalty_tube=slack_penalty_tube,
                    slack_penalty_collision=slack_penalty_collision,
                    rho=rho,
                )
            )
        self._predictions: list[NDArray[np.float64] | None] = [None] * n_agents
        self._u_last: list[NDArray[np.float64] | None] = [None] * n_agents
        self._A: NDArray[np.float64] = dynamics.matrices(dt)[0]
        self._B: NDArray[np.float64] = dynamics.matrices(dt)[1]
        self._fallback_total: int = 0
        # ADMM consensus + dual state, shape (n, n, 3, N+1). [i, j] holds the
        # consensus / dual that LocalMPC i sees for neighbour j. _Z is symmetric
        # (_Z[i, j] == _Z[j, i]) by construction of the primal update.
        self._Z: NDArray[np.float64] | None = None
        self._M: NDArray[np.float64] | None = None

    def _other_indices(self, i: int) -> list[int]:
        return [j for j in range(self.n_agents) if j != i]

    def _ensure_buffer(self, x_flat: NDArray[np.float64]) -> None:
        for i in range(self.n_agents):
            if self._predictions[i] is None:
                p_i = x_flat[i * 6: i * 6 + 3]
                self._predictions[i] = np.tile(p_i[:, None], (1, self.N + 1))

    def _ensure_admm_buffer(self, x_flat: NDArray[np.float64]) -> None:
        if self._Z is None or self._M is None:
            n = self.n_agents
            self._Z = np.zeros((n, n, 3, self.N + 1), dtype=np.float64)
            self._M = np.zeros((n, n, 3, self.N + 1), dtype=np.float64)
            for i in range(n):
                p_i = x_flat[i * 6: i * 6 + 3]
                for j in range(n):
                    if i == j:
                        continue
                    p_j = x_flat[j * 6: j * 6 + 3]
                    midpoint = 0.5 * (p_i + p_j)
                    self._Z[i, j] = np.tile(midpoint[:, None], (1, self.N + 1))

    def _shift_admm_buffer(self) -> None:
        if self._Z is None or self._M is None:
            return
        for arr in (self._Z, self._M):
            arr[:, :, :, : self.N] = arr[:, :, :, 1:]
            # Last column repeats (no info about the future end).

    def _fallback(self, i: int, x_i: NDArray[np.float64]) -> tuple[
        NDArray[np.float64], NDArray[np.float64]
    ]:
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
        p_tube_trajectory: ArrayLike,
        r_tube_trajectory: ArrayLike,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        x_arr = np.asarray(x_flat, dtype=np.float64).reshape(self.n_agents * 6)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64).reshape(
            self.n_agents * 3, self.N + 1
        )
        r_tube = np.asarray(r_tube_trajectory, dtype=np.float64).reshape(self.N + 1)

        positions = x_arr.reshape(self.n_agents, 6)[:, 0:3]
        self.comm_graph.update(positions)
        self._ensure_buffer(x_arr)
        self._ensure_admm_buffer(x_arr)
        assert self._Z is not None
        assert self._M is not None

        n = self.n_agents
        N = self.N
        u_full = np.zeros(n * 3, dtype=np.float64)
        full_state_predictions = np.zeros((n, 6, N + 1), dtype=np.float64)
        solve_ms_max = 0.0
        solve_ms_per_agent = np.zeros(n, dtype=np.float64)
        tube_slack_max = np.zeros(n, dtype=np.float64)
        n_neighbors = np.zeros(n, dtype=np.int64)
        fallback_count = 0
        fallback_unsafe_count = 0

        # Track residuals across iterations.
        r_prim_final = float("inf")
        r_dual_final = float("inf")
        iters_used = 0

        # Predictions buffer for ADMM iterations (per iteration).
        pred_positions = np.zeros((n, 3, N + 1), dtype=np.float64)
        for i in range(n):
            prev_pred = self._predictions[i]
            assert prev_pred is not None
            pred_positions[i] = prev_pred

        for iter_idx in range(self.max_iters):
            iters_used = iter_idx + 1
            z_old = self._Z.copy()

            # Per-iteration agent solve (could be parallel; we do serial).
            for i in range(n):
                others = self._other_indices(i)
                neighbor_preds = np.stack(
                    [pred_positions[j] for j in others], axis=0
                )
                ngh = set(self.comm_graph.neighbors(i))
                d_safe_vec = np.array(
                    [self.d_safe if j in ngh else 0.0 for j in others],
                    dtype=np.float64,
                )
                z_for_i = np.stack([self._Z[i, j] for j in others], axis=0)
                dual_for_i = np.stack([self._M[i, j] for j in others], axis=0)
                if iter_idx == 0:
                    n_neighbors[i] = len(ngh)
                x_i = x_arr[i * 6: (i + 1) * 6]
                p_tube_i = p_tube[i * 3: (i + 1) * 3, :]
                try:
                    u_first, x_pred, info_i = self.local_mpcs[i].solve(
                        x_i, p_tube_i, r_tube, neighbor_preds, d_safe_vec,
                        z_neighbors=z_for_i, dual_neighbors=dual_for_i,
                    )
                    if iter_idx == self.max_iters - 1 or True:
                        solve_ms_per_agent[i] += float(info_i["solve_time_ms"])
                        tube_slack_max[i] = max(
                            tube_slack_max[i], float(info_i["tube_slack_max"])
                        )
                except Exception:
                    u_first, x_pred = self._fallback(i, x_i)
                    if iter_idx == self.max_iters - 1:
                        fallback_count += 1
                        if _classify_fallback(
                            x_pred, p_tube_i, r_tube, neighbor_preds, self.d_safe
                        ):
                            fallback_unsafe_count += 1
                pred_positions[i] = x_pred[0:3, :].copy()
                full_state_predictions[i] = x_pred
                u_full[i * 3: (i + 1) * 3] = u_first
                u_last = self._u_last[i]
                if u_last is not None:
                    u_last[:, : self.N - 1] = u_last[:, 1:]
                    u_last[:, -1] = u_first
                else:
                    u_buf = np.zeros((3, self.N))
                    u_buf[:, 0] = u_first
                    self._u_last[i] = u_buf

            # Primal update: z_ij(k) = (p_i + p_j)/2 + (M[i,j] + M[j,i])/(2*rho).
            # Derived from setting d/dz of the sum of both agents' augmented
            # Lagrangian terms ((rho/2)||p - z||^2 + (p - z)^T mu) to zero.
            for i in range(n):
                for j in range(i + 1, n):
                    midpoint = 0.5 * (pred_positions[i] + pred_positions[j])
                    dual_corr = (self._M[i, j] + self._M[j, i]) / (2.0 * self.rho)
                    z_new = midpoint + dual_corr
                    self._Z[i, j] = z_new
                    self._Z[j, i] = z_new

            # Dual update: M[i,j] += rho * (pred_positions[i] - Z[i,j]).
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    self._M[i, j] += self.rho * (pred_positions[i] - self._Z[i, j])

            # Residual check.
            r_prim = 0.0
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    diff = pred_positions[i] - self._Z[i, j]
                    r_prim = max(r_prim, float(np.linalg.norm(diff, axis=0).max()))
            r_dual = self.rho * float(
                np.linalg.norm(self._Z - z_old, axis=2).max()
            )
            r_prim_final = r_prim
            r_dual_final = r_dual
            if r_prim < self.tol_prim and r_dual < self.tol_dual:
                break

        # Commit final predictions.
        new_predictions: list[NDArray[np.float64]] = [
            pred_positions[i].copy() for i in range(n)
        ]
        # Disagreement metric (kept for parity with Jacobi).
        disagreement = 0.0
        for i in range(n):
            prev_pred = self._predictions[i]
            assert prev_pred is not None
            disagreement += float(
                np.mean(np.linalg.norm(new_predictions[i] - prev_pred, axis=0))
            )
        disagreement /= max(1, n)

        self._predictions = list(new_predictions)
        self._fallback_total += fallback_count
        self._shift_admm_buffer()
        solve_ms_max = float(solve_ms_per_agent.max())

        info: dict[str, Any] = {
            "t": float(t),
            "solve_time_ms": solve_ms_max,
            "solve_time_per_agent_ms": solve_ms_per_agent,
            "tube_slack": tube_slack_max[:, None],
            "collision_slack": np.zeros((0, self.N + 1)),
            "n_neighbors": n_neighbors,
            "disagreement": disagreement,
            "fallback_count": fallback_count,
            "fallback_unsafe_count": fallback_unsafe_count,
            "admm_iters": iters_used,
            "r_prim_final": r_prim_final,
            "r_dual_final": r_dual_final,
            "x_predicted": full_state_predictions,
            "adjacency": self.comm_graph.adjacency(),
        }
        return u_full, info

    @property
    def fallback_total(self) -> int:
        return self._fallback_total

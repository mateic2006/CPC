"""Centralized MPC oracle for an N-agent formation.

Solves a single CasADi NLP at every step that jointly optimises the inputs of
every agent. Used as the ground-truth baseline against which the distributed
scheme is benchmarked.

Decision variables
------------------
* ``X``                 — stacked states, shape ``(6 * n_agents, N + 1)``
* ``U``                 — stacked inputs, shape ``(3 * n_agents, N)``
* ``eps_tube``          — per-agent tube slack, shape ``(n_agents, N + 1)``
* ``delta_collision``   — per-pair collision slack, shape ``(n_pairs, N + 1)``

Constraints
-----------
* per-agent dynamics ``X_i[k+1] = A X_i[k] + B U_i[k]``
* per-agent input bounds
* tube membership: ``||p_i[k] - p_tube_i[k]||^2 <= (r_tube + eps_tube[i, k])^2``
* pairwise collision avoidance (non-convex, handled by IPOPT):
  ``||p_i[k] - p_j[k]||^2 >= d_safe^2 - delta_collision[ij, k]``
* ``eps_tube >= 0``, ``delta_collision >= 0``

Cost
----
Sum over agents of the standard tracking cost plus
``slack_penalty_tube * sum(eps_tube) + slack_penalty_collision *
sum(delta_collision)``.

Complexity
----------
The NLP has ``O((6 + 3) * n * N)`` variables and ``O(n^2 * N)`` pairwise
collision constraints. IPOPT solves this comfortably for ``n <= 6`` at
``N = 20``; beyond that the per-step cost grows quickly — that is exactly the
motivation for the distributed scheme.
"""

from __future__ import annotations

import time
from itertools import combinations
from typing import TYPE_CHECKING, Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D


class CentralizedMPC:
    """Joint MPC over every agent in the formation."""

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
    ) -> None:
        if N < 1:
            raise ValueError(f"Horizon N must be >= 1, got {N}")
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if r_tube <= 0:
            raise ValueError(f"r_tube must be positive, got {r_tube}")
        if d_safe < 0:
            raise ValueError(f"d_safe must be non-negative, got {d_safe}")

        self.nx_per: int = dynamics.nx
        self.nu_per: int = dynamics.nu
        self.n_agents: int = n_agents
        self.dt: float = dt
        self.N: int = N
        self.r_tube: float = float(r_tube)
        self.d_safe: float = float(d_safe)
        self.slack_penalty_tube: float = float(slack_penalty_tube)
        self.slack_penalty_collision: float = float(slack_penalty_collision)

        self.Q: NDArray[np.float64] = _as_square(Q, self.nx_per, "Q")
        self.R: NDArray[np.float64] = _as_square(R, self.nu_per, "R")
        self.Q_terminal: NDArray[np.float64] = _as_square(Q_terminal, self.nx_per, "Q_terminal")
        self.u_min: NDArray[np.float64] = np.asarray(u_min, dtype=np.float64).reshape(self.nu_per)
        self.u_max: NDArray[np.float64] = np.asarray(u_max, dtype=np.float64).reshape(self.nu_per)
        if np.any(self.u_min > self.u_max):
            raise ValueError("u_min must be <= u_max element-wise")

        a_d, b_d = dynamics.matrices(dt)
        self._A: NDArray[np.float64] = a_d
        self._B: NDArray[np.float64] = b_d
        self._pairs: list[tuple[int, int]] = list(combinations(range(n_agents), 2))

        self._build_opti()

        self._u_prev: NDArray[np.float64] | None = None
        self._x_prev: NDArray[np.float64] | None = None
        self._eps_tube_prev: NDArray[np.float64] | None = None
        self._delta_coll_prev: NDArray[np.float64] | None = None

    def _build_opti(self) -> None:
        n = self.n_agents
        nx = self.nx_per
        nu = self.nu_per
        N = self.N

        opti = ca.Opti()
        x = opti.variable(nx * n, N + 1)
        u = opti.variable(nu * n, N)
        eps_tube = opti.variable(n, N + 1)
        n_pairs = len(self._pairs)
        delta_coll = (
            opti.variable(n_pairs, N + 1) if n_pairs > 0 else ca.MX.zeros(0, N + 1)
        )

        x0 = opti.parameter(nx * n)
        x_ref = opti.parameter(nx * n, N + 1)
        p_tube = opti.parameter(3 * n, N + 1)

        a = ca.DM(self._A)
        b = ca.DM(self._B)
        q = ca.DM(self.Q)
        r = ca.DM(self.R)
        q_t = ca.DM(self.Q_terminal)

        cost = ca.MX(0)
        for i in range(n):
            xs = slice(i * nx, (i + 1) * nx)
            us = slice(i * nu, (i + 1) * nu)
            for k in range(N):
                err = x[xs, k] - x_ref[xs, k]
                cost = cost + err.T @ q @ err + u[us, k].T @ r @ u[us, k]
            err_n = x[xs, N] - x_ref[xs, N]
            cost = cost + err_n.T @ q_t @ err_n
        cost = cost + self.slack_penalty_tube * ca.sum1(ca.sum2(eps_tube))
        if n_pairs > 0:
            cost = cost + self.slack_penalty_collision * ca.sum1(ca.sum2(delta_coll))
        opti.minimize(cost)

        opti.subject_to(x[:, 0] == x0)
        for i in range(n):
            xs = slice(i * nx, (i + 1) * nx)
            us = slice(i * nu, (i + 1) * nu)
            ps = slice(i * 3, (i + 1) * 3)
            for k in range(N):
                opti.subject_to(x[xs, k + 1] == a @ x[xs, k] + b @ u[us, k])
                opti.subject_to(opti.bounded(self.u_min, u[us, k], self.u_max))
            for k in range(N + 1):
                dp = x[xs, k][0:3] - p_tube[ps, k]
                r_eff = self.r_tube + eps_tube[i, k]
                opti.subject_to(dp.T @ dp <= r_eff * r_eff)
                opti.subject_to(eps_tube[i, k] >= 0)

        for pair_idx, (i, j) in enumerate(self._pairs):
            xs_i = slice(i * nx, i * nx + 3)
            xs_j = slice(j * nx, j * nx + 3)
            for k in range(N + 1):
                dp = x[xs_i, k] - x[xs_j, k]
                opti.subject_to(
                    dp.T @ dp >= self.d_safe**2 - delta_coll[pair_idx, k]
                )
                opti.subject_to(delta_coll[pair_idx, k] >= 0)

        opts = {
            "print_time": False,
            "ipopt": {
                "print_level": 0,
                "sb": "yes",
                "max_iter": 500,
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

    def solve_step(
        self,
        t: float,
        x_flat: ArrayLike,
        x_ref_trajectory: ArrayLike,
        p_tube_trajectory: ArrayLike,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        """Solve and return ``(u_first_flat, info)``.

        Args:
            t: Current simulation time (logged in the info dict only).
            x_flat: Stacked state, shape ``(6 * n_agents,)``.
            x_ref_trajectory: Per-agent reference, shape ``(6 * n_agents, N + 1)``.
            p_tube_trajectory: Per-agent tube center, shape ``(3 * n_agents, N + 1)``.

        Returns:
            ``u_first_flat`` shape ``(3 * n_agents,)`` and an info dict with
            ``solve_time_ms``, ``tube_slack`` ``(n, N+1)``,
            ``collision_slack`` ``(n_pairs, N+1)``, and ``x_predicted``.
        """
        n = self.n_agents
        nx = self.nx_per
        nu = self.nu_per
        x0 = np.asarray(x_flat, dtype=np.float64).reshape(nx * n)
        x_ref = np.asarray(x_ref_trajectory, dtype=np.float64)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64)
        if x_ref.shape != (nx * n, self.N + 1):
            raise ValueError(
                f"x_ref must have shape ({nx * n}, {self.N + 1}), got {x_ref.shape}"
            )
        if p_tube.shape != (3 * n, self.N + 1):
            raise ValueError(
                f"p_tube must have shape ({3 * n}, {self.N + 1}), got {p_tube.shape}"
            )

        self._opti.set_value(self._par_x0, x0)
        self._opti.set_value(self._par_xref, x_ref)
        self._opti.set_value(self._par_ptube, p_tube)

        if self._u_prev is not None and self._x_prev is not None:
            u_warm = np.zeros((nu * n, self.N))
            u_warm[:, : self.N - 1] = self._u_prev[:, 1:]
            u_warm[:, -1] = self._u_prev[:, -1]
            x_warm = np.zeros((nx * n, self.N + 1))
            x_warm[:, : self.N] = self._x_prev[:, 1:]
            x_warm[:, -1] = self._block_propagate(self._x_prev[:, -1], u_warm[:, -1])
            self._opti.set_initial(self._var_u, u_warm)
            self._opti.set_initial(self._var_x, x_warm)
        else:
            self._opti.set_initial(self._var_x, np.tile(x0[:, None], (1, self.N + 1)))
            self._opti.set_initial(self._var_u, np.zeros((nu * n, self.N)))

        if self._eps_tube_prev is not None:
            eps_warm = np.zeros((n, self.N + 1))
            eps_warm[:, : self.N] = self._eps_tube_prev[:, 1:]
            eps_warm[:, -1] = self._eps_tube_prev[:, -1]
            self._opti.set_initial(self._var_eps, eps_warm)
        else:
            self._opti.set_initial(self._var_eps, np.zeros((n, self.N + 1)))

        if len(self._pairs) > 0:
            if self._delta_coll_prev is not None:
                d_warm = np.zeros((len(self._pairs), self.N + 1))
                d_warm[:, : self.N] = self._delta_coll_prev[:, 1:]
                d_warm[:, -1] = self._delta_coll_prev[:, -1]
                self._opti.set_initial(self._var_delta, d_warm)
            else:
                self._opti.set_initial(self._var_delta, np.zeros((len(self._pairs), self.N + 1)))

        t_start = time.perf_counter()
        sol = self._opti.solve()
        solve_ms = (time.perf_counter() - t_start) * 1000.0

        u_opt = np.asarray(sol.value(self._var_u), dtype=np.float64).reshape(nu * n, self.N)
        x_opt = np.asarray(sol.value(self._var_x), dtype=np.float64).reshape(nx * n, self.N + 1)
        eps_opt = np.asarray(sol.value(self._var_eps), dtype=np.float64).reshape(n, self.N + 1)
        if len(self._pairs) > 0:
            delta_opt = np.asarray(sol.value(self._var_delta), dtype=np.float64).reshape(
                len(self._pairs), self.N + 1
            )
        else:
            delta_opt = np.zeros((0, self.N + 1))

        self._u_prev = u_opt
        self._x_prev = x_opt
        self._eps_tube_prev = eps_opt
        self._delta_coll_prev = delta_opt

        x_pred_per_agent = x_opt.reshape(n, nx, self.N + 1)
        adjacency = np.ones((n, n), dtype=bool)
        np.fill_diagonal(adjacency, False)
        info: dict[str, Any] = {
            "t": float(t),
            "solve_time_ms": solve_ms,
            "tube_slack": eps_opt,
            "collision_slack": delta_opt,
            "x_predicted": x_pred_per_agent,
            "adjacency": adjacency,
        }
        return u_opt[:, 0].copy(), info

    def _block_propagate(
        self, x_flat: NDArray[np.float64], u_flat: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        n = self.n_agents
        out = np.zeros_like(x_flat)
        for i in range(n):
            xs = slice(i * self.nx_per, (i + 1) * self.nx_per)
            us = slice(i * self.nu_per, (i + 1) * self.nu_per)
            out[xs] = self._A @ x_flat[xs] + self._B @ u_flat[us]
        return out

    @property
    def pairs(self) -> list[tuple[int, int]]:
        return list(self._pairs)


def _as_square(value: ArrayLike, n: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (n,):
            raise ValueError(f"{name} as 1D must have length {n}, got {arr.shape}")
        return np.diag(arr)
    if arr.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n},{n}) or be length-{n} diagonal")
    return arr

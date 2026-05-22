"""Centralized MPC for the slalom formation scenario.

Solves a single CasADi NLP per step over all agents.

Cost (no per-agent x_ref):
    J = sum_i sum_k u_i(k)^T R u_i(k)
      + w_path  * sum_i sum_k ||p_i(k) - c(k)||^2
      + w_form  * sum_{(i,j) in pairs} sum_k ||(p_j - p_i) - d_ij_nom||^2
      + w_vel   * sum_i sum_k ||v_i(k)||^2
      + slack_penalty_tube * sum eps + slack_penalty_collision * sum delta
plus terminal cost on (path, form) with w_path_term, w_form_term.

Constraints: dynamics, input bounds, tube membership with variable r(k), and
pairwise collision avoidance. Slacks ε ≥ 0, δ ≥ 0.

Parameters set per ``solve_step`` call:
* x0                  — current stacked state (6*n,)
* p_tube              — replicated centerline (3*n, N+1)
* r_tube              — radius vector on the horizon (N+1,)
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
    """Joint MPC over every agent in the formation (slalom formulation)."""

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
    ) -> None:
        if N < 1:
            raise ValueError(f"Horizon N must be >= 1, got {N}")
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if d_safe < 0:
            raise ValueError(f"d_safe must be non-negative, got {d_safe}")
        d_rel = np.asarray(d_rel_nom, dtype=np.float64)
        if d_rel.shape != (n_agents, n_agents, 3):
            raise ValueError(
                f"d_rel_nom must have shape ({n_agents}, {n_agents}, 3), "
                f"got {d_rel.shape}"
            )

        self.nx_per: int = dynamics.nx
        self.nu_per: int = dynamics.nu
        self.n_agents: int = n_agents
        self.dt: float = dt
        self.N: int = N
        self.d_safe: float = float(d_safe)
        self.w_path: float = float(w_path)
        self.w_form: float = float(w_form)
        self.w_vel: float = float(w_vel)
        self.w_path_term: float = float(w_path_term)
        self.w_form_term: float = float(w_form_term)
        self.slack_penalty_tube: float = float(slack_penalty_tube)
        self.slack_penalty_collision: float = float(slack_penalty_collision)

        self.R: NDArray[np.float64] = _as_square(R, self.nu_per, "R")
        self.u_min: NDArray[np.float64] = np.asarray(u_min, dtype=np.float64).reshape(self.nu_per)
        self.u_max: NDArray[np.float64] = np.asarray(u_max, dtype=np.float64).reshape(self.nu_per)
        if np.any(self.u_min > self.u_max):
            raise ValueError("u_min must be <= u_max element-wise")
        self.d_rel_nom: NDArray[np.float64] = d_rel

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
        p_tube = opti.parameter(3 * n, N + 1)
        r_tube = opti.parameter(N + 1)

        a = ca.DM(self._A)
        b = ca.DM(self._B)
        r_mat = ca.DM(self.R)

        cost = ca.MX(0)
        # Input effort.
        for i in range(n):
            us = slice(i * nu, (i + 1) * nu)
            for k in range(N):
                cost = cost + u[us, k].T @ r_mat @ u[us, k]
        # Centerline attraction (stage + terminal) and velocity damping.
        for i in range(n):
            xs = slice(i * nx, (i + 1) * nx)
            ps = slice(i * 3, (i + 1) * 3)
            for k in range(N):
                dp = x[xs, k][0:3] - p_tube[ps, k]
                cost = cost + self.w_path * (dp.T @ dp)
                vi = x[xs, k][3:6]
                cost = cost + self.w_vel * (vi.T @ vi)
            dp_n = x[xs, N][0:3] - p_tube[ps, N]
            cost = cost + self.w_path_term * (dp_n.T @ dp_n)
            v_n = x[xs, N][3:6]
            cost = cost + self.w_vel * (v_n.T @ v_n)
        # Formation cost on unordered pairs.
        for (i, j) in self._pairs:
            xs_i = slice(i * nx, i * nx + 3)
            xs_j = slice(j * nx, j * nx + 3)
            d_ij_nom = ca.DM(self.d_rel_nom[i, j])
            for k in range(N):
                e = x[xs_j, k] - x[xs_i, k] - d_ij_nom
                cost = cost + self.w_form * (e.T @ e)
            e_n = x[xs_j, N] - x[xs_i, N] - d_ij_nom
            cost = cost + self.w_form_term * (e_n.T @ e_n)
        # Slack penalties.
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
                r_eff = r_tube[k] + eps_tube[i, k]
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
        self._par_ptube = p_tube
        self._par_rtube = r_tube

    def solve_step(
        self,
        t: float,
        x_flat: ArrayLike,
        p_tube_trajectory: ArrayLike,
        r_tube_trajectory: ArrayLike,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        """Solve and return ``(u_first_flat, info)``.

        Args:
            t: Current simulation time (logged in the info dict only).
            x_flat: Stacked state, shape ``(6 * n_agents,)``.
            p_tube_trajectory: Tube center replicated per agent,
                shape ``(3 * n_agents, N + 1)``.
            r_tube_trajectory: Tube radius along the horizon, shape
                ``(N + 1,)``. Must be strictly positive.

        Returns:
            ``(u_first_flat, info)`` where ``u_first_flat`` has shape
            ``(3 * n_agents,)`` and ``info`` contains ``solve_time_ms``,
            ``tube_slack``, ``collision_slack``, ``x_predicted``,
            ``adjacency``, and ``t``.
        """
        n = self.n_agents
        nx = self.nx_per
        nu = self.nu_per
        x0 = np.asarray(x_flat, dtype=np.float64).reshape(nx * n)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64)
        r_tube = np.asarray(r_tube_trajectory, dtype=np.float64)
        if p_tube.shape != (3 * n, self.N + 1):
            raise ValueError(
                f"p_tube_trajectory must have shape ({3 * n}, {self.N + 1}), "
                f"got {p_tube.shape}"
            )
        if r_tube.shape != (self.N + 1,):
            raise ValueError(
                f"r_tube_trajectory must have shape ({self.N + 1},), got {r_tube.shape}"
            )
        if np.any(r_tube <= 0):
            raise ValueError(
                f"r_tube_trajectory must be strictly positive, got min={r_tube.min()}"
            )

        self._opti.set_value(self._par_x0, x0)
        self._opti.set_value(self._par_ptube, p_tube)
        self._opti.set_value(self._par_rtube, r_tube)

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
                self._opti.set_initial(
                    self._var_delta, np.zeros((len(self._pairs), self.N + 1))
                )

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

"""Single-agent MPC with virtual-tube membership soft constraints.

Extends :class:`SingleAgentMPC` by adding, at each prediction step ``k``,

    || p[k] - p_tube[k] ||^2  <=  (r_tube + eps[k])^2,    eps[k] >= 0

with a linear penalty ``slack_penalty * eps[k]`` in the cost. Linear (L1) slack
acts as an exact-penalty term: when the tube can be respected, IPOPT drives
``eps`` to zero; if not (e.g. starting outside the tube), the slack absorbs the
infeasibility while the rest of the cost still steers the agent inward.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from dmpc_uav.controllers.mpc_single import SingleAgentMPC

if TYPE_CHECKING:
    from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D


class TubeMPC(SingleAgentMPC):
    """MPC with soft virtual-tube membership constraints."""

    def __init__(
        self,
        dynamics: DoubleIntegrator3D,
        dt: float,
        N: int,
        Q: ArrayLike,
        R: ArrayLike,
        Q_terminal: ArrayLike,
        u_min: ArrayLike,
        u_max: ArrayLike,
        r_tube: float,
        slack_penalty: float,
    ) -> None:
        """Build the tube MPC.

        Args:
            r_tube: Tube radius (constant over the horizon for one solve).
            slack_penalty: Cost weight on slack variables (typical: 1e2 - 1e4).
            (Other args identical to :class:`SingleAgentMPC`.)
        """
        if r_tube <= 0:
            raise ValueError(f"r_tube must be positive, got {r_tube}")
        if slack_penalty < 0:
            raise ValueError(f"slack_penalty must be non-negative, got {slack_penalty}")
        self.r_tube: float = float(r_tube)
        self.slack_penalty: float = float(slack_penalty)
        self._eps_prev: NDArray[np.float64] | None = None

        super().__init__(
            dynamics=dynamics,
            dt=dt,
            N=N,
            Q=Q,
            R=R,
            Q_terminal=Q_terminal,
            u_min=u_min,
            u_max=u_max,
        )

    def _build_opti(self) -> None:
        opti = ca.Opti()
        x = opti.variable(self.nx, self.N + 1)
        u = opti.variable(self.nu, self.N)
        eps = opti.variable(self.N + 1)
        x0 = opti.parameter(self.nx)
        x_ref = opti.parameter(self.nx, self.N + 1)
        p_tube = opti.parameter(3, self.N + 1)
        r_tube_par = opti.parameter()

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
        cost = cost + self.slack_penalty * ca.sum1(eps)
        opti.minimize(cost)

        opti.subject_to(x[:, 0] == x0)
        for k in range(self.N):
            opti.subject_to(x[:, k + 1] == a @ x[:, k] + b @ u[:, k])
            opti.subject_to(opti.bounded(self.u_min, u[:, k], self.u_max))
        for k in range(self.N + 1):
            dp = x[0:3, k] - p_tube[:, k]
            r_eff = r_tube_par + eps[k]
            opti.subject_to(dp.T @ dp <= r_eff * r_eff)
            opti.subject_to(eps[k] >= 0)

        opts = {
            "print_time": False,
            "ipopt": {
                "print_level": 0,
                "sb": "yes",
                "max_iter": 300,
            },
        }
        opti.solver("ipopt", opts)

        self._opti = opti
        self._var_x = x
        self._var_u = u
        self._var_eps = eps
        self._par_x0 = x0
        self._par_xref = x_ref
        self._par_ptube = p_tube
        self._par_rtube = r_tube_par

    def solve_with_tube(
        self,
        x_current: ArrayLike,
        x_ref_trajectory: ArrayLike,
        p_tube_trajectory: ArrayLike,
        r_tube: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Solve and return ``(u_first, x_predicted, eps)``.

        Args:
            x_current: Current state, shape ``(6,)``.
            x_ref_trajectory: Reference state, shape ``(6, N+1)``.
            p_tube_trajectory: Tube center positions, shape ``(3, N+1)``.
            r_tube: Override the constructor radius for this solve. Defaults
                to ``self.r_tube`` if ``None``.
        """
        x0 = np.asarray(x_current, dtype=np.float64).reshape(self.nx)
        x_ref = np.asarray(x_ref_trajectory, dtype=np.float64)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64)
        if x_ref.shape != (self.nx, self.N + 1):
            raise ValueError(
                f"x_ref_trajectory must have shape ({self.nx}, {self.N + 1}), got {x_ref.shape}"
            )
        if p_tube.shape != (3, self.N + 1):
            raise ValueError(
                f"p_tube_trajectory must have shape (3, {self.N + 1}), got {p_tube.shape}"
            )
        r_eff = self.r_tube if r_tube is None else float(r_tube)

        self._opti.set_value(self._par_x0, x0)
        self._opti.set_value(self._par_xref, x_ref)
        self._opti.set_value(self._par_ptube, p_tube)
        self._opti.set_value(self._par_rtube, r_eff)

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

        sol = self._opti.solve()
        u_opt = np.asarray(sol.value(self._var_u), dtype=np.float64).reshape(self.nu, self.N)
        x_opt = np.asarray(sol.value(self._var_x), dtype=np.float64).reshape(self.nx, self.N + 1)
        eps_opt = np.asarray(sol.value(self._var_eps), dtype=np.float64).reshape(self.N + 1)

        self._u_prev = u_opt
        self._x_prev = x_opt
        self._eps_prev = eps_opt

        return u_opt[:, 0].copy(), x_opt.copy(), eps_opt.copy()

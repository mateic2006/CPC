"""Single-agent linear MPC built on top of CasADi ``Opti``.

Solves at each call

    min  sum_{k=0..N-1}  (X_k - Xref_k)^T Q (X_k - Xref_k) + U_k^T R U_k
                       + (X_N - Xref_N)^T Q_terminal (X_N - Xref_N)
    s.t. X_{k+1} = A X_k + B U_k
         X_0 = x_current
         u_min <= U_k <= u_max

The dynamics matrices ``(A, B)`` come from
:meth:`DoubleIntegrator3D.matrices(dt)`. The horizon, weights, bounds and dt
are fixed at construction so the underlying NLP can be reused across calls;
``opti.set_initial`` is used as a warm start between consecutive solves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D


class SingleAgentMPC:
    """Quadratic-cost MPC for a single double-integrator agent."""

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
    ) -> None:
        """Build the MPC.

        Args:
            dynamics: The dynamics object exposing ``matrices(dt)``.
            dt: Sampling/discretization timestep.
            N: Prediction horizon (number of input steps; state has ``N+1``).
            Q: Stage state weight, ``(6, 6)`` or length-6 diagonal.
            R: Stage input weight, ``(3, 3)`` or length-3 diagonal.
            Q_terminal: Terminal state weight, ``(6, 6)`` or length-6 diagonal.
            u_min: Per-axis lower bound on input, length 3.
            u_max: Per-axis upper bound on input, length 3.
        """
        if N < 1:
            raise ValueError(f"Horizon N must be >= 1, got {N}")

        self.nx: int = dynamics.nx
        self.nu: int = dynamics.nu
        self.dt: float = dt
        self.N: int = N

        self.Q: NDArray[np.float64] = _as_square_matrix(Q, self.nx, "Q")
        self.R: NDArray[np.float64] = _as_square_matrix(R, self.nu, "R")
        self.Q_terminal: NDArray[np.float64] = _as_square_matrix(
            Q_terminal, self.nx, "Q_terminal"
        )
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

    def _build_opti(self) -> None:
        opti = ca.Opti()
        x = opti.variable(self.nx, self.N + 1)
        u = opti.variable(self.nu, self.N)
        x0 = opti.parameter(self.nx)
        x_ref = opti.parameter(self.nx, self.N + 1)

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
        opti.minimize(cost)

        opti.subject_to(x[:, 0] == x0)
        for k in range(self.N):
            opti.subject_to(x[:, k + 1] == a @ x[:, k] + b @ u[:, k])
            opti.subject_to(opti.bounded(self.u_min, u[:, k], self.u_max))

        opts = {
            "print_time": False,
            "ipopt": {
                "print_level": 0,
                "sb": "yes",
                "max_iter": 200,
            },
        }
        opti.solver("ipopt", opts)

        self._opti = opti
        self._var_x = x
        self._var_u = u
        self._par_x0 = x0
        self._par_xref = x_ref

    def solve(
        self,
        x_current: ArrayLike,
        x_ref_trajectory: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Solve the MPC for the current state and reference window.

        Args:
            x_current: Current state, shape ``(6,)``.
            x_ref_trajectory: Reference state, shape ``(6, N+1)``.

        Returns:
            ``(u_first, x_predicted)`` with shapes ``(3,)`` and ``(6, N+1)``.
        """
        x0 = np.asarray(x_current, dtype=np.float64).reshape(self.nx)
        x_ref = np.asarray(x_ref_trajectory, dtype=np.float64)
        if x_ref.shape != (self.nx, self.N + 1):
            raise ValueError(
                f"x_ref_trajectory must have shape ({self.nx}, {self.N + 1}), "
                f"got {x_ref.shape}"
            )

        self._opti.set_value(self._par_x0, x0)
        self._opti.set_value(self._par_xref, x_ref)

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

        sol = self._opti.solve()
        u_opt: NDArray[np.float64] = np.asarray(sol.value(self._var_u), dtype=np.float64).reshape(
            self.nu, self.N
        )
        x_opt: NDArray[np.float64] = np.asarray(sol.value(self._var_x), dtype=np.float64).reshape(
            self.nx, self.N + 1
        )

        self._u_prev = u_opt
        self._x_prev = x_opt

        return u_opt[:, 0].copy(), x_opt.copy()


def _as_square_matrix(value: ArrayLike, n: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (n,):
            raise ValueError(f"{name} as 1D must have length {n}, got {arr.shape}")
        return np.diag(arr)
    if arr.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n},{n}) or be length-{n} diagonal")
    return arr

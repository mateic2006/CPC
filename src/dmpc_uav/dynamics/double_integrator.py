"""3D double-integrator surrogate model.

State: ``x = [px, py, pz, vx, vy, vz]``.
Input: ``u = [ax, ay, az]`` (per-axis acceleration command).

The continuous-time dynamics are

    p_dot = v
    v_dot = u

so the ZOH discretization admits a closed form:

    A_d(dt) = [[I3, dt * I3], [0,  I3]]
    B_d(dt) = [[0.5 * dt^2 * I3], [dt * I3]]
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

STATE_DIM: int = 6
INPUT_DIM: int = 3


class DoubleIntegrator3D:
    """Discrete-time 3D double integrator with optional per-axis input bounds."""

    def __init__(
        self,
        u_min: ArrayLike | None = None,
        u_max: ArrayLike | None = None,
    ) -> None:
        """Build the model.

        Args:
            u_min: Lower bound on the acceleration vector (length 3). Optional.
            u_max: Upper bound on the acceleration vector (length 3). Optional.
        """
        self.nx: int = STATE_DIM
        self.nu: int = INPUT_DIM
        self.u_min: NDArray[np.float64] | None = (
            np.asarray(u_min, dtype=np.float64) if u_min is not None else None
        )
        self.u_max: NDArray[np.float64] | None = (
            np.asarray(u_max, dtype=np.float64) if u_max is not None else None
        )
        if self.u_min is not None and self.u_min.shape != (INPUT_DIM,):
            raise ValueError(f"u_min must have shape ({INPUT_DIM},), got {self.u_min.shape}")
        if self.u_max is not None and self.u_max.shape != (INPUT_DIM,):
            raise ValueError(f"u_max must have shape ({INPUT_DIM},), got {self.u_max.shape}")

    @staticmethod
    def matrices(dt: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the ZOH-discretized ``(A, B)`` pair for the given timestep.

        Args:
            dt: Discretization step in seconds (must be positive).

        Returns:
            ``(A, B)`` with shapes ``(6, 6)`` and ``(6, 3)``.
        """
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        i3 = np.eye(3, dtype=np.float64)
        z3 = np.zeros((3, 3), dtype=np.float64)
        a = np.block([[i3, dt * i3], [z3, i3]])
        b = np.vstack([0.5 * dt * dt * i3, dt * i3])
        return a, b

    def step(
        self, x: ArrayLike, u: ArrayLike, dt: float
    ) -> NDArray[np.float64]:
        """Advance the state by one ZOH step: ``x_next = A(dt) x + B(dt) u``.

        Args:
            x: Current state, shape ``(6,)``.
            u: Constant input over ``[t, t+dt]``, shape ``(3,)``.
            dt: Step length in seconds.

        Returns:
            Next state, shape ``(6,)``.
        """
        x_arr = np.asarray(x, dtype=np.float64).reshape(STATE_DIM)
        u_arr = np.asarray(u, dtype=np.float64).reshape(INPUT_DIM)
        a, b = self.matrices(dt)
        return a @ x_arr + b @ u_arr

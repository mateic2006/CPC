"""Reference-trajectory builders for single-agent MPC tests.

Each function returns a reference array shaped ``(6, T)`` whose rows are
``[px, py, pz, vx, vy, vz]`` so the values can be fed directly to the MPC.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def step_reference(
    t_array: ArrayLike,
    step_pos: ArrayLike,
) -> NDArray[np.float64]:
    """Constant position reference for ``t >= 0`` with zero velocity.

    Args:
        t_array: Time samples, shape ``(T,)``.
        step_pos: Target position ``[px, py, pz]``.

    Returns:
        Reference array shaped ``(6, T)``.
    """
    t = np.asarray(t_array, dtype=np.float64).reshape(-1)
    pos = np.asarray(step_pos, dtype=np.float64).reshape(3)
    n = t.size
    ref = np.zeros((6, n), dtype=np.float64)
    ref[0:3, :] = pos[:, None]
    return ref


def circular_reference(
    t_array: ArrayLike,
    radius: float,
    omega: float,
    center: ArrayLike,
) -> NDArray[np.float64]:
    """Circular xy-plane reference at constant altitude.

    The reference satisfies ``p_dot = v`` exactly, so feeding it to a perfect
    tracker gives zero error.

    Args:
        t_array: Time samples, shape ``(T,)``.
        radius: Circle radius in meters.
        omega: Angular velocity in rad/s.
        center: Circle center ``[cx, cy, cz]``.

    Returns:
        Reference array shaped ``(6, T)``.
    """
    t = np.asarray(t_array, dtype=np.float64).reshape(-1)
    c = np.asarray(center, dtype=np.float64).reshape(3)
    n = t.size
    ref = np.zeros((6, n), dtype=np.float64)
    ref[0, :] = c[0] + radius * np.cos(omega * t)
    ref[1, :] = c[1] + radius * np.sin(omega * t)
    ref[2, :] = c[2]
    ref[3, :] = -radius * omega * np.sin(omega * t)
    ref[4, :] = radius * omega * np.cos(omega * t)
    ref[5, :] = 0.0
    return ref

"""Formation offset patterns relative to the formation centroid.

All offsets are returned in the global frame (xy-plane, z=0). Geometry-frame
alignment along a path tangent is left to the caller (or to a future stage
that wires a moving Frenet frame).

Patterns
--------
``"triangle"``
    Equilateral triangle with side ``spacing``, vertices on a circle of radius
    ``spacing / sqrt(3)`` around the centroid.

``"line"``
    Agents on the x-axis at uniform ``spacing``, centered.

``"v"``
    Wedge opening backwards: ``i=0`` is the leader at the apex; agents
    ``1, 2, 3, ...`` alternate right/left along arms of slope 0.5 (longitudinal
    step ``spacing``, lateral step ``spacing / 2``).

``"grid"``
    Rectangular grid with ``cols = ceil(sqrt(n))`` columns, row-major, centered
    around origin, ``spacing`` between adjacent cells.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray


def formation_offsets(
    pattern: str,
    n_agents: int,
    spacing: float,
) -> NDArray[np.float64]:
    """Return per-agent offsets (n_agents, 3) for the given pattern."""
    if n_agents < 1:
        raise ValueError(f"n_agents must be >= 1, got {n_agents}")
    if spacing <= 0:
        raise ValueError(f"spacing must be positive, got {spacing}")

    if pattern == "triangle":
        return _triangle(n_agents, spacing)
    if pattern == "line":
        return _line(n_agents, spacing)
    if pattern == "v":
        return _v(n_agents, spacing)
    if pattern == "grid":
        return _grid(n_agents, spacing)
    raise ValueError(
        f"unknown pattern '{pattern}'; expected one of "
        "'triangle', 'line', 'v', 'grid'"
    )


def _triangle(n: int, spacing: float) -> NDArray[np.float64]:
    if n != 3:
        raise ValueError(f"'triangle' requires n_agents == 3, got {n}")
    r = spacing / math.sqrt(3.0)
    angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0])
    out = np.zeros((n, 3), dtype=np.float64)
    out[:, 0] = r * np.cos(angles)
    out[:, 1] = r * np.sin(angles)
    return out


def _line(n: int, spacing: float) -> NDArray[np.float64]:
    out = np.zeros((n, 3), dtype=np.float64)
    out[:, 0] = (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) * spacing
    return out


def _v(n: int, spacing: float) -> NDArray[np.float64]:
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(1, n):
        rank = (i + 1) // 2
        side = 1.0 if i % 2 == 1 else -1.0
        out[i, 0] = -rank * spacing
        out[i, 1] = side * rank * (spacing / 2.0)
    return out


def _grid(n: int, spacing: float) -> NDArray[np.float64]:
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        r = i // cols
        c = i % cols
        out[i, 0] = (c - (cols - 1) / 2.0) * spacing
        out[i, 1] = (r - (rows - 1) / 2.0) * spacing
    return out


def relative_offsets(
    pattern: str,
    n_agents: int,
    spacing: float,
) -> NDArray[np.float64]:
    """Return ``(n, n, 3)`` matrix where ``[i, j] = o_j - o_i`` is the nominal
    relative offset from agent ``i`` to agent ``j`` in the given pattern.

    Skew-symmetric: ``[i, j] == -[j, i]``. Diagonal is zero.
    """
    offsets = formation_offsets(pattern, n_agents, spacing)
    return offsets[None, :, :] - offsets[:, None, :]

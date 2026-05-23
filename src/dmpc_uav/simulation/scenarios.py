"""Scenario builders.

Two flavours coexist here:

* ``step_reference`` / ``circular_reference`` — single-agent reference
  trajectories used by Stage 1 tests. Each returns ``(6, T)`` arrays whose
  rows are ``[px, py, pz, vx, vy, vz]``.
* ``SlalomScenario`` + ``build_default_slalom`` — full multi-agent scenario
  config (waypoints, strangulations, formation pattern, horizon) consumed
  by Stage 2 (centralized) and Stage 3 (DMPC) entry points.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dmpc_uav.tube.radius_profile import Strangulation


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


@dataclass
class SlalomScenario:
    """End-to-end scenario for the strangulation + reconfig demo."""

    waypoints: NDArray[np.float64]
    strangulations: list[Strangulation]
    r_max: float
    v_nominal: float
    formation_pattern: str
    n_agents: int
    spacing: float
    T_final: float
    d_safe: float
    comm_radius: float
    extras: dict[str, Any] = field(default_factory=dict)


def build_default_slalom(n_agents: int = 4) -> SlalomScenario:
    """Default slalom scenario per Spec 1 (4-waypoint zigzag, 3 dips)."""
    waypoints = np.array(
        [
            [0.0, 0.0, 2.0],
            [3.0, 2.0, 2.0],
            [6.0, -2.0, 2.0],
            [9.0, 2.0, 2.0],
            [12.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    strangulations = [
        Strangulation(s_center=3.5, r_min=0.5, sigma=0.7),
        Strangulation(s_center=8.0, r_min=0.4, sigma=0.7),
        Strangulation(s_center=12.5, r_min=0.5, sigma=0.7),
    ]
    return SlalomScenario(
        waypoints=waypoints,
        strangulations=strangulations,
        r_max=1.5,
        v_nominal=0.8,
        formation_pattern="v",
        n_agents=n_agents,
        spacing=1.0,
        # Path arc length ~17.2 m; at v_nominal=0.8 m/s a full traversal takes
        # ~21.5 s. T_final=22.0 leaves ~0.5 s buffer at the last waypoint and
        # ensures all three strangulations (s_center=3.5/8.0/12.5) are crossed.
        T_final=22.0,
        d_safe=0.6,
        comm_radius=5.0,
    )

"""Distributed MPC for the UAV formation.

Each agent solves its own MPC subproblem and exchanges predicted trajectories
with its neighbours. Three coordination schemes are planned:

* ``"sequential"`` - agents solve in a fixed priority order, each one taking
  the previously-solved trajectories of higher-priority neighbours as hard
  constraints.
* ``"parallel"``   - one Jacobi-style sweep per timestep using cached
  predictions from the previous round.
* ``"admm"``       - consensus ADMM on the coupling (collision avoidance and
  formation) constraints.
"""

from __future__ import annotations

from typing import Any


class DistributedMPC:
    """Distributed MPC controller managing one agent and its neighbour view."""

    def __init__(
        self,
        agent_id: int,
        mpc_cfg: Any,
        tube_cfg: Any,
        dmpc_cfg: Any,
        collision_cfg: Any,
        dynamics: Any,
    ) -> None:
        """Build the per-agent NLP and coordination state."""
        raise NotImplementedError

    def solve(self, x0: Any, neighbor_predictions: Any, t: float) -> Any:
        """Compute the next control input given neighbour predictions.

        Args:
            x0: Local state of this agent.
            neighbor_predictions: Mapping ``agent_id -> predicted trajectory``.
            t: Current simulation time.

        Returns:
            ``(u_apply, x_predicted)`` where ``x_predicted`` is broadcast to
            neighbours for the next coordination round.
        """
        raise NotImplementedError

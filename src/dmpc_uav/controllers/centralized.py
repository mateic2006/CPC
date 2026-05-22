"""Centralized MPC oracle for the full UAV formation.

Solves a single CasADi NLP at every step, jointly optimising the inputs of all
agents. Used as a ground truth to benchmark the distributed scheme against.
"""

from __future__ import annotations

from typing import Any


class CentralizedMPC:
    """Joint MPC over every agent in the formation."""

    def __init__(
        self,
        mpc_cfg: Any,
        tube_cfg: Any,
        formation_cfg: Any,
        collision_cfg: Any,
        dynamics: Any,
    ) -> None:
        """Build the joint NLP from validated configuration models."""
        raise NotImplementedError

    def solve(self, x0: Any, t: float) -> Any:
        """Solve the joint NLP for the current global state.

        Args:
            x0: Stacked state for every agent.
            t: Current simulation time.

        Returns:
            Stacked control vector for every agent.
        """
        raise NotImplementedError

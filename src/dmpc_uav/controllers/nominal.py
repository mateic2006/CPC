"""Single-agent nominal tracking controller.

Used as a baseline for one UAV inside the tube, ignoring formation and
inter-agent coupling. Useful as a sanity check for dynamics + tube.
"""

from __future__ import annotations

from typing import Any


class NominalController:
    """Open-loop / nominal MPC for a single agent inside the virtual tube."""

    def __init__(self, mpc_cfg: Any, tube_cfg: Any, dynamics: Any) -> None:
        """Build the controller from validated config models."""
        raise NotImplementedError

    def solve(self, x0: Any, t: float) -> Any:
        """Compute the next control input for the current state.

        Args:
            x0: Current state.
            t: Current simulation time (used to query the tube reference).

        Returns:
            Control vector to apply over the next sampling interval.
        """
        raise NotImplementedError

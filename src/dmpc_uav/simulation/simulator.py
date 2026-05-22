"""Closed-loop simulator and result container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SimulationResult:
    """Container for a simulation run.

    Fields will include time vector, per-agent states and inputs, predicted
    trajectories, slack values, solver stats, and a copy of the config used to
    produce the run.
    """

    config: Any
    time: Any
    states: Any
    inputs: Any
    diagnostics: dict[str, Any]


class Simulator:
    """Run a :class:`Scenario` to completion and return a result object."""

    def __init__(self, scenario: Any) -> None:
        """Build the simulator from a scenario."""
        raise NotImplementedError

    def run(self) -> SimulationResult:
        """Run the closed-loop simulation."""
        raise NotImplementedError

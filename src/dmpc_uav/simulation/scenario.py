"""Scenario specification: config + initial conditions + controller factory."""

from __future__ import annotations

from typing import Any


class Scenario:
    """Self-contained description of a simulation experiment."""

    def __init__(self, config: Any, initial_states: Any, controller_factory: Any) -> None:
        """Build the scenario.

        Args:
            config: Validated :class:`dmpc_uav.config.Config`.
            initial_states: Stacked initial state for every agent.
            controller_factory: Callable that produces controller instances
                from the validated config.
        """
        raise NotImplementedError

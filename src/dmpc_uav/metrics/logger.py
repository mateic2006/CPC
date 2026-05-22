"""Per-step diagnostic logger used by the simulator."""

from __future__ import annotations

from typing import Any


class RunLogger:
    """Append-only logger collecting per-step diagnostics during a run."""

    def __init__(self) -> None:
        """Initialise empty buffers."""
        raise NotImplementedError

    def log(self, t: float, **fields: Any) -> None:
        """Record one timestep's diagnostics."""
        raise NotImplementedError

    def to_result(self, config: Any) -> Any:
        """Materialise the buffers into a :class:`SimulationResult`."""
        raise NotImplementedError

"""KPI computation from a :class:`SimulationResult`."""

from __future__ import annotations

from typing import Any


def compute_kpis(result: Any) -> dict[str, float]:
    """Compute the standard KPI dictionary for a simulation run.

    Returns:
        Dictionary keyed by KPI name (see :mod:`dmpc_uav.metrics`).
    """
    raise NotImplementedError

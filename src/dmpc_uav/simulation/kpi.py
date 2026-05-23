"""KPI extraction from a SimulationLog.

Pure functions - no filesystem or YAML dependency. Used by the Stage 4
comparison driver and integration tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dmpc_uav.simulation.runner import SimulationLog


@dataclass
class ControllerKPI:
    """Aggregated KPIs for one controller run.

    DMPC-specific fields are ``NaN`` for controllers that don't emit them
    (e.g. Centralized).
    """

    label: str

    # Formation
    formation_dev_max: float
    formation_dev_mean: float
    formation_dev_rmse: float

    # Safety
    min_pairwise_dist: float
    tube_excursion_max: float

    # Compute
    solve_time_p50_ms: float
    solve_time_p95_ms: float
    solve_time_total_s: float

    # DMPC-specific (NaN when not applicable)
    fallback_count_total: float
    fallback_unsafe_count_total: float
    admm_iters_avg: float


def compute_kpi(log: SimulationLog, label: str) -> ControllerKPI:
    """Compute aggregate KPIs from a closed-loop simulation log."""
    dev = log.formation_deviation
    formation_dev_max = float(dev.max()) if dev.size else 0.0
    formation_dev_mean = float(dev.mean()) if dev.size else 0.0
    formation_dev_rmse = float(np.sqrt(np.mean(np.square(dev)))) if dev.size else 0.0

    pair = log.pairwise_distances
    min_pairwise_dist = float(pair.min()) if pair.size else math.inf

    slack = log.tube_slack_max
    tube_excursion_max = float(slack.max()) if slack.size else 0.0

    solve = log.solve_times_ms
    if solve.size:
        solve_time_p50_ms = float(np.percentile(solve, 50))
        solve_time_p95_ms = float(np.percentile(solve, 95))
        solve_time_total_s = float(solve.sum()) / 1000.0
    else:
        solve_time_p50_ms = 0.0
        solve_time_p95_ms = 0.0
        solve_time_total_s = 0.0

    if log.fallback_count_per_step is not None:
        fallback_count_total = float(int(log.fallback_count_per_step.sum()))
    else:
        fallback_count_total = math.nan

    if log.fallback_unsafe_count_per_step is not None:
        fallback_unsafe_count_total = float(int(log.fallback_unsafe_count_per_step.sum()))
    else:
        fallback_unsafe_count_total = math.nan

    if log.admm_iters_per_step is not None and log.admm_iters_per_step.size:
        admm_iters_avg = float(log.admm_iters_per_step.mean())
    else:
        admm_iters_avg = math.nan

    return ControllerKPI(
        label=label,
        formation_dev_max=formation_dev_max,
        formation_dev_mean=formation_dev_mean,
        formation_dev_rmse=formation_dev_rmse,
        min_pairwise_dist=min_pairwise_dist,
        tube_excursion_max=tube_excursion_max,
        solve_time_p50_ms=solve_time_p50_ms,
        solve_time_p95_ms=solve_time_p95_ms,
        solve_time_total_s=solve_time_total_s,
        fallback_count_total=fallback_count_total,
        fallback_unsafe_count_total=fallback_unsafe_count_total,
        admm_iters_avg=admm_iters_avg,
    )


__all__ = ["ControllerKPI", "compute_kpi"]

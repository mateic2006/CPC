"""Tests for compute_kpi."""

from __future__ import annotations

import math

import numpy as np

from dmpc_uav.simulation.kpi import ControllerKPI, compute_kpi
from dmpc_uav.simulation.runner import SimulationLog


def _empty_log(
    n_steps: int = 5,
    n_agents: int = 3,
    *,
    formation_deviation: np.ndarray | None = None,
    tube_distances: np.ndarray | None = None,
    tube_radius: np.ndarray | None = None,
    pairwise: np.ndarray | None = None,
    tube_slack_max: np.ndarray | None = None,
    solve_times_ms: np.ndarray | None = None,
    fallback_per_step: np.ndarray | None = None,
    fallback_unsafe_per_step: np.ndarray | None = None,
    admm_iters_per_step: np.ndarray | None = None,
) -> SimulationLog:
    T = n_steps
    states = np.zeros((T + 1, n_agents, 6), dtype=np.float64)
    inputs = np.zeros((T, n_agents, 3), dtype=np.float64)
    n_pairs = n_agents * (n_agents - 1) // 2
    return SimulationLog(
        t=np.arange(T + 1, dtype=np.float64) * 0.1,
        states=states,
        inputs=inputs,
        tube_distances=tube_distances if tube_distances is not None else np.zeros((T + 1, n_agents)),
        pairwise_distances=pairwise if pairwise is not None else np.full((T + 1, n_pairs), 1.0),
        pair_indices=np.zeros((n_pairs, 2), dtype=np.int64),
        solve_times_ms=solve_times_ms if solve_times_ms is not None else np.zeros(T),
        tube_slack_max=tube_slack_max if tube_slack_max is not None else np.zeros(T),
        collision_slack_max=np.zeros(T),
        formation_deviation=(
            formation_deviation if formation_deviation is not None else np.zeros(T + 1)
        ),
        tube_radius_trajectory=(
            tube_radius if tube_radius is not None else np.full(T + 1, 1.5)
        ),
        r_max=1.5,
        d_safe=0.6,
        dt=0.1,
        fallback_count_per_step=fallback_per_step,
        fallback_unsafe_count_per_step=fallback_unsafe_per_step,
        admm_iters_per_step=admm_iters_per_step,
    )


class TestComputeKpiBasic:
    def test_centralized_log_returns_nan_on_dmpc_fields(self) -> None:
        log = _empty_log(n_steps=5)
        kpi = compute_kpi(log, label="centralized")
        assert isinstance(kpi, ControllerKPI)
        assert kpi.label == "centralized"
        assert math.isnan(kpi.fallback_count_total)
        assert math.isnan(kpi.fallback_unsafe_count_total)
        assert math.isnan(kpi.admm_iters_avg)

    def test_dmpc_log_populates_fallback_totals(self) -> None:
        log = _empty_log(
            n_steps=3,
            fallback_per_step=np.array([2, 3, 0], dtype=np.int64),
            fallback_unsafe_per_step=np.array([1, 1, 0], dtype=np.int64),
        )
        kpi = compute_kpi(log, label="dmpc_jacobi")
        assert kpi.fallback_count_total == 5.0
        assert kpi.fallback_unsafe_count_total == 2.0
        assert math.isnan(kpi.admm_iters_avg)

    def test_admm_log_populates_iters_avg(self) -> None:
        log = _empty_log(
            n_steps=4,
            fallback_per_step=np.zeros(4, dtype=np.int64),
            fallback_unsafe_per_step=np.zeros(4, dtype=np.int64),
            admm_iters_per_step=np.array([3, 5, 2, 4], dtype=np.int64),
        )
        kpi = compute_kpi(log, label="dmpc_admm")
        assert math.isclose(kpi.admm_iters_avg, 3.5)


class TestComputeKpiFormation:
    def test_rmse_vs_mean(self) -> None:
        dev = np.array([0.0, 0.0, 1.0, 1.0])
        log = _empty_log(n_steps=3, formation_deviation=dev)
        kpi = compute_kpi(log, label="x")
        assert math.isclose(kpi.formation_dev_mean, 0.5)
        assert math.isclose(kpi.formation_dev_rmse, math.sqrt(0.5), abs_tol=1e-9)
        assert kpi.formation_dev_max == 1.0


class TestComputeKpiSafety:
    def test_min_pairwise_distance(self) -> None:
        pairwise = np.array([[1.0, 0.8], [0.5, 1.2], [0.9, 0.6]])  # (T+1=3, n_pairs=2)
        log = _empty_log(n_steps=2, n_agents=3, pairwise=pairwise)
        kpi = compute_kpi(log, label="x")
        assert kpi.min_pairwise_dist == 0.5

    def test_tube_excursion_from_tube_slack_max(self) -> None:
        # tube_slack_max is (T,) = (5,). max over time -> excursion KPI.
        log = _empty_log(
            n_steps=5,
            tube_slack_max=np.array([0.0, 0.02, 0.0, 0.05, 0.01], dtype=np.float64),
        )
        kpi = compute_kpi(log, label="x")
        assert math.isclose(kpi.tube_excursion_max, 0.05)


class TestComputeKpiCompute:
    def test_p50_p95_total(self) -> None:
        solve = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 100.0, 200.0])
        log = _empty_log(n_steps=7, solve_times_ms=solve)
        kpi = compute_kpi(log, label="x")
        # p50 of 7 values sorted: median = 40
        assert math.isclose(kpi.solve_time_p50_ms, 40.0)
        # numpy.percentile 95 of [10,20,30,40,50,100,200] uses linear interp.
        assert kpi.solve_time_p95_ms > 100.0
        # total in seconds
        assert math.isclose(kpi.solve_time_total_s, sum(solve) / 1000.0, abs_tol=1e-6)

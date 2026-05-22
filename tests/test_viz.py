"""Smoke tests for the visualization layer.

These exercise the public API end-to-end on a tiny synthetic log so the test
suite does not need to run a full MPC simulation.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from dmpc_uav.simulation.runner import SimulationLog
from dmpc_uav.tube import LinePath, VirtualTube
from dmpc_uav.viz import (
    Animator2D,
    Animator3D,
    plot_formation_deviation,
    plot_inter_agent_distances,
    plot_predictions_disagreement,
    plot_solve_times,
    plot_tracking_error,
    plot_tube_violations,
)


def _make_log(n_agents: int = 3, n_steps: int = 6, n_horizon: int = 4) -> SimulationLog:
    rng = np.random.default_rng(0)
    t = np.arange(n_steps + 1, dtype=np.float64) * 0.1
    states = np.zeros((n_steps + 1, n_agents, 6))
    states[:, :, 0] = np.linspace(0.0, 1.0, n_steps + 1)[:, None]
    states[:, :, 1] = 0.5 * np.arange(n_agents)[None, :]
    states[:, :, 2] = 1.0
    inputs = rng.normal(scale=0.1, size=(n_steps, n_agents, 3))
    tube_distances = np.zeros((n_steps + 1, n_agents))
    pair_idx = np.array(
        [(i, j) for i in range(n_agents) for j in range(i + 1, n_agents)],
        dtype=np.int64,
    )
    n_pairs = pair_idx.shape[0]
    pairwise = np.zeros((n_steps + 1, n_pairs))
    for k, (i, j) in enumerate(pair_idx):
        pairwise[:, k] = np.linalg.norm(
            states[:, i, 0:3] - states[:, j, 0:3], axis=1
        )
    predictions = np.tile(
        states[:n_steps, :, 0:3, None], (1, 1, 1, n_horizon + 1)
    )
    adjacency = np.zeros((n_steps, n_agents, n_agents), dtype=bool)
    for k in range(n_steps):
        for i in range(n_agents):
            for j in range(n_agents):
                if i != j:
                    adjacency[k, i, j] = True
    formation_deviation = np.zeros(n_steps + 1)
    tube_radius_trajectory = np.full(n_steps + 1, 2.0)
    return SimulationLog(
        t=t,
        states=states,
        inputs=inputs,
        tube_distances=tube_distances,
        pairwise_distances=pairwise,
        pair_indices=pair_idx,
        solve_times_ms=np.full(n_steps, 5.0),
        tube_slack_max=np.zeros(n_steps),
        collision_slack_max=np.zeros(n_steps),
        formation_deviation=formation_deviation,
        tube_radius_trajectory=tube_radius_trajectory,
        r_max=2.0,
        d_safe=0.3,
        dt=0.1,
        predictions=predictions,
        adjacency=adjacency,
    )


def test_static_plots_emit_pdf_and_png(tmp_path: Path) -> None:
    log = _make_log()
    p1 = plot_tracking_error(log, tmp_path / "track")
    p2 = plot_inter_agent_distances(log, log.d_safe, tmp_path / "pair")
    p3 = plot_tube_violations(log, log.r_max, tmp_path / "tube")
    p4 = plot_solve_times(
        log_centralized=log,
        log_dmpc=log,
        out=tmp_path / "solve",
        dmpc_per_agent_ms=np.tile(log.solve_times_ms[:, None], (1, log.states.shape[1])),
    )
    p5 = plot_predictions_disagreement(
        log, np.full(log.t.size - 1, 0.01), tmp_path / "diss"
    )
    p6 = plot_formation_deviation(log, tmp_path / "form_dev")
    for p in [p1, p2, p3, p4, p5, p6]:
        assert p.suffix == ".pdf"
        assert p.exists() and p.stat().st_size > 0
        png = p.with_suffix(".png")
        assert png.exists() and png.stat().st_size > 0


def test_animator_2d_saves_gif(tmp_path: Path) -> None:
    log = _make_log()
    tube = VirtualTube(LinePath([0, 0, 1.0], [1, 0, 1.0]), radius=0.5, v_nominal=1.0)
    out = Animator2D(log=log, tube=tube, decimate=1).save(tmp_path / "anim2d.gif", fps=10)
    assert out.exists() and out.stat().st_size > 0


def test_animator_3d_saves_gif(tmp_path: Path) -> None:
    log = _make_log()
    tube = VirtualTube(LinePath([0, 0, 1.0], [1, 0, 1.0]), radius=0.5, v_nominal=1.0)
    out = Animator3D(log=log, tube=tube, decimate=1).save(tmp_path / "anim3d.gif", fps=10)
    assert out.exists() and out.stat().st_size > 0


def test_animator_2d_decimates(tmp_path: Path) -> None:
    log = _make_log(n_steps=20)
    tube = VirtualTube(LinePath([0, 0, 1.0], [1, 0, 1.0]), radius=0.5, v_nominal=1.0)
    a = Animator2D(log=log, tube=tube, decimate=4)
    assert a.n_frames == (log.t.size + 3) // 4


def test_plot_formation_deviation_saves_png(tmp_path: Path) -> None:
    log = _make_log()
    p = plot_formation_deviation(log, tmp_path / "form_dev2")
    assert p.suffix == ".pdf"
    assert p.exists() and p.stat().st_size > 0
    png = p.with_suffix(".png")
    assert png.exists() and png.stat().st_size > 0

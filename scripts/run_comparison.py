"""Stage 4 entry point: side-by-side comparison of all controllers.

Runs Centralized, DMPC-Jacobi, and DMPC-ADMM on the same slalom scenario
and emits:
    outputs/comparison/comparison_kpi.csv
    outputs/comparison/formation_deviation_overlay.png
    outputs/comparison/animation_3way_3d.mp4   (if ffmpeg is available)
    outputs/comparison/animation_3way_2d.mp4   (if ffmpeg is available)
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC, DistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.kpi import ControllerKPI, compute_kpi
from dmpc_uav.simulation.runner import SimulationLog, SimulationRunner
from dmpc_uav.simulation.scenarios import build_default_slalom
from dmpc_uav.tube import VirtualTube, WaypointPath
from dmpc_uav.tube.radius_profile import multi_gaussian_strangulation
from dmpc_uav.viz.multi_animator import make_side_by_side_2d, make_side_by_side_3d

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "comparison"


class _Recorder:
    """Forward solve_step calls + accumulate per-step info dicts."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.records: list[dict[str, Any]] = []
        self.N: int = inner.N

    def solve_step(
        self,
        t: float,
        x_flat: np.ndarray,
        p_tube_trajectory: np.ndarray,
        r_tube_trajectory: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        u, info = self._inner.solve_step(t, x_flat, p_tube_trajectory, r_tube_trajectory)
        self.records.append(info)
        return u, info


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    return data


def _build_common(cfg: dict[str, Any]) -> tuple[Any, ...]:
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    coll_cfg = cfg["collision"]
    dmpc_cfg = cfg["dmpc"]

    dt = float(sim["dt"])
    u_min = np.asarray(dyn_cfg["u_min"], dtype=np.float64)
    u_max = np.asarray(dyn_cfg["u_max"], dtype=np.float64)
    d_safe = float(coll_cfg["d_safe"])

    scenario = build_default_slalom(n_agents=int(cfg["formation"]["n_agents"]))

    path = WaypointPath(scenario.waypoints)
    r_fn = multi_gaussian_strangulation(
        r_max=scenario.r_max,
        strangulations=scenario.strangulations,
        d_safe_floor=d_safe,
    )
    tube = VirtualTube(path=path, radius=r_fn, v_nominal=scenario.v_nominal)
    dynamics = DoubleIntegrator3D(u_min=u_min, u_max=u_max)

    offs_abs = formation_offsets(
        scenario.formation_pattern, scenario.n_agents, scenario.spacing
    )
    d_rel = relative_offsets(
        scenario.formation_pattern, scenario.n_agents, scenario.spacing
    )
    graph_radius = float(dmpc_cfg["comm_radius"])
    initial_states = np.zeros((scenario.n_agents, 6), dtype=np.float64)
    initial_states[:, 0:3] = scenario.waypoints[0] + offs_abs

    return (
        scenario,
        tube,
        dynamics,
        dt,
        u_min,
        u_max,
        d_safe,
        offs_abs,
        d_rel,
        graph_radius,
        initial_states,
    )


def _make_centralized(
    cfg: dict[str, Any],
    scenario: Any,
    dynamics: DoubleIntegrator3D,
    d_rel: np.ndarray,
    d_safe: float,
    u_min: np.ndarray,
    u_max: np.ndarray,
    dt: float,
) -> CentralizedMPC:
    mpc_cfg = cfg["mpc"]
    return CentralizedMPC(
        dynamics=dynamics,
        dt=dt,
        N=int(mpc_cfg["N"]),
        n_agents=scenario.n_agents,
        d_rel_nom=d_rel,
        R=np.asarray(mpc_cfg["R"], dtype=np.float64),
        w_path=float(mpc_cfg["w_path"]),
        w_form=float(mpc_cfg["w_form"]),
        w_vel=float(mpc_cfg["w_vel"]),
        w_path_term=float(mpc_cfg["w_path_term"]),
        w_form_term=float(mpc_cfg["w_form_term"]),
        u_min=u_min,
        u_max=u_max,
        d_safe=d_safe,
        slack_penalty_tube=float(mpc_cfg["slack_penalty_tube"]),
        slack_penalty_collision=float(mpc_cfg["slack_penalty_collision"]),
    )


def _make_dmpc(
    cfg: dict[str, Any],
    scenario: Any,
    dynamics: DoubleIntegrator3D,
    d_rel: np.ndarray,
    d_safe: float,
    u_min: np.ndarray,
    u_max: np.ndarray,
    dt: float,
    graph_radius: float,
    scheme: str,
) -> DistributedMPC | ADMMDistributedMPC:
    mpc_cfg = cfg["mpc"]
    dmpc_cfg = cfg["dmpc"]
    graph = CommunicationGraph(scenario.n_agents, comm_radius=graph_radius)
    common: dict[str, Any] = dict(
        dynamics=dynamics,
        dt=dt,
        N=int(mpc_cfg["N"]),
        n_agents=scenario.n_agents,
        d_rel_nom=d_rel,
        R=np.asarray(mpc_cfg["R"], dtype=np.float64),
        w_path=float(mpc_cfg["w_path"]),
        w_form=float(mpc_cfg["w_form"]),
        w_vel=float(mpc_cfg["w_vel"]),
        w_path_term=float(mpc_cfg["w_path_term"]),
        w_form_term=float(mpc_cfg["w_form_term"]),
        u_min=u_min,
        u_max=u_max,
        d_safe=d_safe,
        slack_penalty_tube=float(mpc_cfg["slack_penalty_tube"]),
        slack_penalty_collision=float(mpc_cfg["slack_penalty_collision"]),
        comm_graph=graph,
    )
    if scheme == "parallel":
        return DistributedMPC(**common)
    admm_cfg = dmpc_cfg["admm"]
    return ADMMDistributedMPC(
        **common,
        rho=float(admm_cfg["rho"]),
        max_iters=int(admm_cfg["max_iters"]),
        tol_prim=float(admm_cfg["tol_prim"]),
        tol_dual=float(admm_cfg["tol_dual"]),
    )


def _nan_kpi(label: str) -> ControllerKPI:
    return ControllerKPI(
        label=label,
        formation_dev_max=math.nan,
        formation_dev_mean=math.nan,
        formation_dev_rmse=math.nan,
        min_pairwise_dist=math.nan,
        tube_excursion_max=math.nan,
        solve_time_p50_ms=math.nan,
        solve_time_p95_ms=math.nan,
        solve_time_total_s=math.nan,
        fallback_count_total=math.nan,
        fallback_unsafe_count_total=math.nan,
        admm_iters_avg=math.nan,
    )


def _emit_table_csv(kpis: list[ControllerKPI], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "label",
        "formation_dev_max",
        "formation_dev_mean",
        "formation_dev_rmse",
        "min_pairwise_dist",
        "tube_excursion_max",
        "solve_time_p50_ms",
        "solve_time_p95_ms",
        "solve_time_total_s",
        "fallback_count",
        "fallback_unsafe_count",
        "admm_iters_avg",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for k in kpis:
            row: list[str] = [
                k.label,
                f"{k.formation_dev_max:.6g}",
                f"{k.formation_dev_mean:.6g}",
                f"{k.formation_dev_rmse:.6g}",
                f"{k.min_pairwise_dist:.6g}",
                f"{k.tube_excursion_max:.6g}",
                f"{k.solve_time_p50_ms:.6g}",
                f"{k.solve_time_p95_ms:.6g}",
                f"{k.solve_time_total_s:.6g}",
            ]
            for v in (
                k.fallback_count_total,
                k.fallback_unsafe_count_total,
                k.admm_iters_avg,
            ):
                row.append("" if math.isnan(v) else f"{v:.6g}")
            w.writerow(row)


def _emit_table_stdout(kpis: list[ControllerKPI], d_safe: float) -> None:
    cols = [k.label for k in kpis]
    rows: list[tuple[str, list[str], str]] = [
        ("formation max_dev", [f"{k.formation_dev_max:.3f}" for k in kpis], "m"),
        ("formation mean_dev", [f"{k.formation_dev_mean:.3f}" for k in kpis], "m"),
        ("formation RMSE", [f"{k.formation_dev_rmse:.3f}" for k in kpis], "m"),
        (
            "min pair dist",
            [f"{k.min_pairwise_dist:.3f}" for k in kpis],
            f"m  (d_safe={d_safe:.2f})",
        ),
        ("tube excursion max", [f"{k.tube_excursion_max:.3f}" for k in kpis], "m"),
        ("solve time p50", [f"{k.solve_time_p50_ms:.1f}" for k in kpis], "ms"),
        ("solve time p95", [f"{k.solve_time_p95_ms:.1f}" for k in kpis], "ms"),
        ("solve time total", [f"{k.solve_time_total_s:.2f}" for k in kpis], "s"),
        (
            "fallback (total)",
            [
                "-" if math.isnan(k.fallback_count_total) else f"{int(k.fallback_count_total)}"
                for k in kpis
            ],
            "",
        ),
        (
            "fallback unsafe",
            [
                "-"
                if math.isnan(k.fallback_unsafe_count_total)
                else f"{int(k.fallback_unsafe_count_total)}"
                for k in kpis
            ],
            "",
        ),
        (
            "admm iters avg",
            ["-" if math.isnan(k.admm_iters_avg) else f"{k.admm_iters_avg:.1f}" for k in kpis],
            "",
        ),
    ]
    header_cells = " ".join(f"{c:>16}" for c in cols)
    print("=" * (20 + len(cols) * 17))
    print(f"{'':<22}{header_cells}")
    for label, values, unit in rows:
        print(f"{label:<22}" + " ".join(f"{v:>16}" for v in values) + f"   {unit}")
    print("=" * (20 + len(cols) * 17))


def _emit_overlay_figure(logs: dict[str, SimulationLog], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["C0", "C1", "C2", "C3", "C4"]
    for idx, (label, log) in enumerate(logs.items()):
        ax.plot(
            log.t,
            log.formation_deviation,
            color=colors[idx % len(colors)],
            lw=1.2,
            label=label,
        )
    # Shade strangulation bands using the first log's tube radius trajectory.
    first = next(iter(logs.values()))
    r_thresh = (
        0.7 * first.r_max
        if first.r_max > 0
        else 0.7 * first.tube_radius_trajectory.max()
    )
    in_band = first.tube_radius_trajectory < r_thresh
    band_start: int | None = None
    for k in range(in_band.shape[0]):
        if in_band[k] and band_start is None:
            band_start = k
        elif not in_band[k] and band_start is not None:
            ax.axvspan(first.t[band_start], first.t[k], color="grey", alpha=0.1)
            band_start = None
    if band_start is not None:
        ax.axvspan(first.t[band_start], first.t[-1], color="grey", alpha=0.1)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("formation deviation [m]")
    title_bits = [
        f"{lbl}: max={log.formation_deviation.max():.3f}m"
        for lbl, log in logs.items()
    ]
    ax.set_title(" | ".join(title_bits))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(config_path: Path = DEFAULT_CONFIG) -> int:
    cfg = load_yaml(config_path)
    (
        scenario,
        tube,
        dynamics,
        dt,
        u_min,
        u_max,
        d_safe,
        offs_abs,
        d_rel,
        graph_radius,
        initial_states,
    ) = _build_common(cfg)

    runs: list[tuple[str, Any]] = [
        (
            "centralized",
            _make_centralized(cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt),
        ),
        (
            "dmpc_jacobi",
            _make_dmpc(
                cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt, graph_radius,
                "parallel",
            ),
        ),
        (
            "dmpc_admm",
            _make_dmpc(
                cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt, graph_radius,
                "admm",
            ),
        ),
    ]

    logs: dict[str, SimulationLog] = {}
    kpis: list[ControllerKPI] = []
    exit_code = 0

    for label, controller in runs:
        recorder = _Recorder(controller)
        runner = SimulationRunner(
            controller=recorder,
            dynamics=dynamics,
            tube=tube,
            offsets=offs_abs,
            initial_states=initial_states,
            T_final=scenario.T_final,
            dt=dt,
            r_tube=scenario.r_max,
            d_safe=d_safe,
        )
        try:
            log = runner.run()
        except Exception as e:
            print(f"[{label}] failed: {e}", file=sys.stderr)
            kpis.append(_nan_kpi(label))
            exit_code = 1
            continue
        logs[label] = log
        kpis.append(compute_kpi(log, label=label))
        print(f"[{label}] done - formation max_dev={kpis[-1].formation_dev_max:.3f}m")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _emit_table_csv(kpis, OUTPUT_DIR / "comparison_kpi.csv")
    _emit_table_stdout(kpis, d_safe)

    if logs:
        _emit_overlay_figure(logs, OUTPUT_DIR / "formation_deviation_overlay.png")
        wrote_3d = make_side_by_side_3d(
            logs, tube, OUTPUT_DIR / "animation_3way_3d.mp4", fps=20, decimate=4
        )
        wrote_2d = make_side_by_side_2d(
            logs, tube, OUTPUT_DIR / "animation_3way_2d.mp4", fps=20, decimate=4
        )
        if not wrote_3d or not wrote_2d:
            print("[warn] ffmpeg not available; animations skipped", file=sys.stderr)

    print(f"Outputs written to {OUTPUT_DIR}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

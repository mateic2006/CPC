"""Stage 3 entry point: distributed MPC on the slalom scenario."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC, DistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.simulation.scenarios import build_default_slalom
from dmpc_uav.tube import VirtualTube, WaypointPath
from dmpc_uav.tube.radius_profile import multi_gaussian_strangulation
from dmpc_uav.viz import Animator2D, Animator3D, plot_inter_agent_distances

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "dmpc"


class _Recorder:
    def __init__(self, inner: DistributedMPC | ADMMDistributedMPC) -> None:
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


def main(
    config_path: Path = DEFAULT_CONFIG,
    scheme_override: str | None = None,
) -> int:
    cfg = load_yaml(config_path)
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    mpc_cfg = cfg["mpc"]
    coll_cfg = cfg["collision"]
    dmpc_cfg = cfg["dmpc"]

    scheme = scheme_override or dmpc_cfg.get("scheme", "parallel")
    if scheme not in {"parallel", "admm"}:
        raise ValueError(
            f"Unknown dmpc.scheme {scheme!r}; expected 'parallel' or 'admm'."
        )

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

    graph = CommunicationGraph(scenario.n_agents, comm_radius=float(dmpc_cfg["comm_radius"]))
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
    dmpc: DistributedMPC | ADMMDistributedMPC
    if scheme == "parallel":
        dmpc = DistributedMPC(**common)
    else:
        admm_cfg = dmpc_cfg.get("admm", {})
        dmpc = ADMMDistributedMPC(
            **common,
            rho=float(admm_cfg.get("rho", 1.0)),
            max_iters=int(admm_cfg.get("max_iters", 5)),
            tol_prim=float(admm_cfg.get("tol_prim", 0.01)),
            tol_dual=float(admm_cfg.get("tol_dual", 0.1)),
        )

    initial_states = np.zeros((scenario.n_agents, 6), dtype=np.float64)
    initial_states[:, 0:3] = scenario.waypoints[0] + offs_abs

    recorder = _Recorder(dmpc)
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
    log = runner.run()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log.save_npz(OUTPUT_DIR / "dmpc_log.npz")

    n_steps = runner.n_steps
    solve_per_agent = np.zeros((n_steps, scenario.n_agents), dtype=np.float64)
    disagreement = np.zeros(n_steps, dtype=np.float64)
    fallback_per_step = np.zeros(n_steps, dtype=np.int64)
    fallback_unsafe_per_step = np.zeros(n_steps, dtype=np.int64)
    has_admm_iters = bool(recorder.records) and "admm_iters" in recorder.records[0]
    admm_iters_per_step = (
        np.zeros(n_steps, dtype=np.int64) if has_admm_iters else None
    )
    for k, rec in enumerate(recorder.records):
        solve_per_agent[k] = rec["solve_time_per_agent_ms"]
        disagreement[k] = float(rec["disagreement"])
        fallback_per_step[k] = int(rec["fallback_count"])
        fallback_unsafe_per_step[k] = int(rec.get("fallback_unsafe_count", 0))
        if admm_iters_per_step is not None and "admm_iters" in rec:
            admm_iters_per_step[k] = int(rec["admm_iters"])
    if admm_iters_per_step is not None:
        np.savez(
            OUTPUT_DIR / "dmpc_extras.npz",
            solve_time_per_agent_ms=solve_per_agent,
            disagreement=disagreement,
            fallback_count=fallback_per_step,
            fallback_unsafe_count=fallback_unsafe_per_step,
            admm_iters=admm_iters_per_step,
        )
    else:
        np.savez(
            OUTPUT_DIR / "dmpc_extras.npz",
            solve_time_per_agent_ms=solve_per_agent,
            disagreement=disagreement,
            fallback_count=fallback_per_step,
            fallback_unsafe_count=fallback_unsafe_per_step,
        )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(log.t, log.formation_deviation, "C0-", lw=1.2)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("formation deviation [m]")
    ax.set_title(
        f"DMPC formation deviation "
        f"(mean={log.formation_deviation.mean():.3f}, "
        f"max={log.formation_deviation.max():.3f}, "
        f"fallbacks={int(fallback_per_step.sum())})"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "formation_deviation.png", dpi=130)
    plt.close(fig)

    plot_inter_agent_distances(log, d_safe, OUTPUT_DIR / "inter_agent_distances")

    decimate = max(1, runner.n_steps // 140)
    Animator2D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_2d.mp4", fps=20
    )
    Animator3D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_3d.mp4", fps=20
    )

    min_pair = float(log.pairwise_distances.min())
    max_tube = float(log.tube_distances.max())
    max_dev = float(log.formation_deviation.max())
    summary = (
        f"[dmpc/{scheme}] n_agents={scenario.n_agents}, n_steps={n_steps}, "
        f"min pair dist={min_pair:.3f} m, "
        f"max tube dist={max_tube:.3f} m, "
        f"max formation dev={max_dev:.3f} m, "
        f"solve mean (per agent)={solve_per_agent.mean():.1f} ms, "
        f"fallbacks={int(fallback_per_step.sum())}, "
        f"unsafe={int(fallback_unsafe_per_step.sum())}"
    )
    if admm_iters_per_step is not None:
        summary += f", admm_iters_avg={float(admm_iters_per_step.mean()):.2f}"
    print(summary)
    print(f"Log + figures written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run distributed MPC slalom scenario")
    parser.add_argument(
        "--scheme",
        choices=["parallel", "admm"],
        default=None,
        help="Override dmpc.scheme from configs/default.yaml.",
    )
    args = parser.parse_args()
    sys.exit(main(scheme_override=args.scheme))

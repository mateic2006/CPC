"""Stage 3 entry point: distributed MPC for the formation.

Runs the same scenario as ``run_centralized.py`` (4 UAV V-formation, waypoint
path with 90 degree turn) so the resulting log can be diff-ed directly against
the centralized baseline.

DMPC-specific fields stored alongside the standard log:

* ``solve_time_per_agent_ms``  shape ``(T, n)``
* ``n_neighbors``              shape ``(T, n)``
* ``disagreement``             shape ``(T,)`` — average prediction shift
* ``fallback_count``           shape ``(T,)`` — number of agents that fell
  back to a shifted previous-input on this step
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from numpy.typing import NDArray

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_dmpc import DistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets
from dmpc_uav.simulation.runner import SimulationLog, SimulationRunner, StepController
from dmpc_uav.tube import VirtualTube, WaypointPath
from dmpc_uav.viz import (
    Animator2D,
    Animator3D,
    plot_inter_agent_distances,
    plot_predictions_disagreement,
    plot_tracking_error,
    plot_tube_violations,
)
from dmpc_uav.viz import (
    plot_solve_times as plot_solve_times_compare,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "dmpc"

WAYPOINTS = np.array(
    [
        [0.0, 0.0, 2.0],
        [6.0, 0.0, 2.0],
        [6.0, 6.0, 2.0],
    ]
)
V_NOMINAL = 1.0
N_AGENTS = 4
PATTERN = "v"
T_FINAL = 14.0


class _Recorder:
    """Wraps a step-controller and stores every ``info`` dict it returns."""

    def __init__(self, inner: StepController) -> None:
        self._inner = inner
        self.records: list[dict[str, Any]] = []
        self.N: int = inner.N

    def solve_step(
        self,
        t: float,
        x_flat: NDArray[np.float64],
        x_ref_trajectory: NDArray[np.float64],
        p_tube_trajectory: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        u, info = self._inner.solve_step(t, x_flat, x_ref_trajectory, p_tube_trajectory)
        self.records.append(info)
        return u, info


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    return data


def build_initial_states(
    offsets: NDArray[np.float64], path_start: NDArray[np.float64]
) -> NDArray[np.float64]:
    n = offsets.shape[0]
    states = np.zeros((n, 6), dtype=np.float64)
    states[:, 0:3] = path_start[None, :] + offsets
    return states


def plot_xy_trajectories(log: SimulationLog, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    n = log.states.shape[1]
    colors = [f"C{i}" for i in range(n)]
    for i in range(n):
        ax.plot(
            log.states[:, i, 0], log.states[:, i, 1],
            "-", color=colors[i], lw=1.4, label=f"agent {i}",
        )
        ax.plot(
            log.references[:, i, 0], log.references[:, i, 1],
            ":", color=colors[i], lw=0.9, alpha=0.6,
        )
        ax.scatter(log.states[0, i, 0], log.states[0, i, 1], c=colors[i], s=30)
    ax.plot(WAYPOINTS[:, 0], WAYPOINTS[:, 1], "k-", lw=1.0, alpha=0.5, label="path")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", "box")
    ax.set_title("DMPC: xy trajectories (solid) vs references (dotted)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_pairwise(log: SimulationLog, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, (i, j) in enumerate(log.pair_indices):
        ax.plot(log.t, log.pairwise_distances[:, k], lw=1.1, label=f"({i},{j})")
    ax.axhline(log.d_safe, color="r", ls="--", lw=1.0, label=f"d_safe={log.d_safe}")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("pairwise distance [m]")
    ax.set_title("DMPC: inter-agent distances")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_tube(log: SimulationLog, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    n = log.tube_distances.shape[1]
    for i in range(n):
        ax.plot(log.t, log.tube_distances[:, i], lw=1.1, label=f"agent {i}")
    ax.axhline(log.r_tube, color="r", ls="--", lw=1.0, label=f"r_tube={log.r_tube:.2f}")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("distance to tube center [m]")
    ax.set_title("DMPC: tube membership")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_solve_per_agent(
    t: NDArray[np.float64],
    solve_per_agent: NDArray[np.float64],
    centralized_solve_ms: NDArray[np.float64] | None,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    n = solve_per_agent.shape[1]
    for i in range(n):
        ax.plot(t, solve_per_agent[:, i], lw=1.0, alpha=0.85, label=f"agent {i}")
    ax.plot(t, solve_per_agent.max(axis=1), "k-", lw=1.5, label="max per agent")
    if centralized_solve_ms is not None:
        ax.plot(t, centralized_solve_ms, "r--", lw=1.0, alpha=0.7, label="centralized total")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("solve time [ms]")
    ax.set_title(
        f"DMPC solve time per agent "
        f"(max-of-max={solve_per_agent.max():.0f} ms, "
        f"mean={solve_per_agent.mean():.1f} ms)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_disagreement(
    t: NDArray[np.float64],
    disagreement: NDArray[np.float64],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, disagreement, "C2-", lw=1.1)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("disagreement [m]")
    ax.set_title(
        f"Inter-agent prediction disagreement "
        f"(mean={disagreement.mean():.4f} m, max={disagreement.max():.4f} m)"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(config_path: Path = DEFAULT_CONFIG) -> int:
    cfg = load_yaml(config_path)
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    mpc_cfg = cfg["mpc"]
    tube_cfg = cfg["tube"]
    coll_cfg = cfg["collision"]
    dmpc_cfg = cfg["dmpc"]

    dt = float(sim["dt"])
    u_min = np.asarray(dyn_cfg["u_min"], dtype=np.float64)
    u_max = np.asarray(dyn_cfg["u_max"], dtype=np.float64)
    d_safe = float(coll_cfg["d_safe"])
    spacing = float(cfg["formation"]["spacing"])

    offsets = formation_offsets(PATTERN, N_AGENTS, spacing)
    formation_extent = float(np.max(np.linalg.norm(offsets, axis=1)))
    r_tube = max(float(tube_cfg["radius"]), formation_extent + 0.5)
    initial_states = build_initial_states(offsets, WAYPOINTS[0])

    path = WaypointPath(WAYPOINTS)
    tube = VirtualTube(path=path, radius=r_tube, v_nominal=V_NOMINAL)
    dynamics = DoubleIntegrator3D(u_min=u_min, u_max=u_max)
    graph = CommunicationGraph(N_AGENTS, comm_radius=float(dmpc_cfg["comm_radius"]))

    dmpc = DistributedMPC(
        dynamics=dynamics,
        dt=dt,
        N=int(mpc_cfg["N"]),
        n_agents=N_AGENTS,
        Q=np.asarray(mpc_cfg["Q"], dtype=np.float64),
        R=np.asarray(mpc_cfg["R"], dtype=np.float64),
        Q_terminal=np.asarray(mpc_cfg["Q_terminal"], dtype=np.float64),
        u_min=u_min,
        u_max=u_max,
        r_tube=r_tube,
        d_safe=d_safe,
        slack_penalty_tube=float(mpc_cfg["slack_penalty"]),
        slack_penalty_collision=float(mpc_cfg["slack_penalty"]) * 10.0,
        comm_graph=graph,
    )

    recorder = _Recorder(dmpc)
    runner = SimulationRunner(
        controller=recorder,
        dynamics=dynamics,
        tube=tube,
        offsets=offsets,
        initial_states=initial_states,
        T_final=T_FINAL,
        dt=dt,
        r_tube=r_tube,
        d_safe=d_safe,
    )
    log = runner.run()

    n_steps = runner.n_steps
    solve_per_agent = np.zeros((n_steps, N_AGENTS), dtype=np.float64)
    n_neighbors = np.zeros((n_steps, N_AGENTS), dtype=np.int64)
    disagreement = np.zeros(n_steps, dtype=np.float64)
    fallback_per_step = np.zeros(n_steps, dtype=np.int64)
    for k, rec in enumerate(recorder.records):
        solve_per_agent[k] = rec["solve_time_per_agent_ms"]
        n_neighbors[k] = rec["n_neighbors"]
        disagreement[k] = float(rec["disagreement"])
        fallback_per_step[k] = int(rec["fallback_count"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log.save_npz(OUTPUT_DIR / "dmpc_log.npz")
    np.savez(
        OUTPUT_DIR / "dmpc_extras.npz",
        solve_time_per_agent_ms=solve_per_agent,
        n_neighbors=n_neighbors,
        disagreement=disagreement,
        fallback_count=fallback_per_step,
    )

    plot_xy_trajectories(log, OUTPUT_DIR / "xy_trajectories.png")
    plot_pairwise(log, OUTPUT_DIR / "pairwise_distances.png")
    plot_tube(log, OUTPUT_DIR / "tube_distances.png")

    plot_tracking_error(log, OUTPUT_DIR / "tracking_error")
    plot_inter_agent_distances(log, d_safe, OUTPUT_DIR / "inter_agent_distances")
    plot_tube_violations(log, r_tube, OUTPUT_DIR / "tube_violations")
    plot_predictions_disagreement(log, disagreement, OUTPUT_DIR / "disagreement_pdf")

    centralized_log_npz_path = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "centralized"
        / "centralized_log.npz"
    )
    centralized_log: SimulationLog | None = None
    if centralized_log_npz_path.exists():
        with np.load(centralized_log_npz_path) as cdata:
            from dmpc_uav.simulation.runner import SimulationLog as _Log
            scalars = cdata["scalars"]
            centralized_log = _Log(
                t=cdata["t"],
                states=cdata["states"],
                inputs=cdata["inputs"],
                references=cdata["references"],
                tube_distances=cdata["tube_distances"],
                pairwise_distances=cdata["pairwise_distances"],
                pair_indices=cdata["pair_indices"],
                solve_times_ms=cdata["solve_times_ms"],
                tube_slack_max=cdata["tube_slack_max"],
                collision_slack_max=cdata["collision_slack_max"],
                r_tube=float(scalars[0]),
                d_safe=float(scalars[1]),
                dt=float(scalars[2]),
            )
    plot_solve_times_compare(
        log_centralized=centralized_log,
        log_dmpc=log,
        out=OUTPUT_DIR / "solve_times_compare",
        dmpc_per_agent_ms=solve_per_agent,
    )

    decimate = max(1, runner.n_steps // 80)
    anim2d_path = Animator2D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_2d.mp4", fps=20
    )
    anim3d_path = Animator3D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_3d.mp4", fps=20
    )
    print(f"[dmpc] animations: {anim2d_path.name}, {anim3d_path.name}")

    centralized_log_path = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "centralized"
        / "centralized_log.npz"
    )
    centralized_solve = None
    if centralized_log_path.exists():
        with np.load(centralized_log_path) as cent:
            centralized_solve = cent["solve_times_ms"]
    plot_solve_per_agent(log.t[:-1], solve_per_agent, centralized_solve, OUTPUT_DIR / "solve_per_agent.png")
    plot_disagreement(log.t[:-1], disagreement, OUTPUT_DIR / "disagreement.png")

    min_pair = float(log.pairwise_distances.min())
    max_tube = float(log.tube_distances.max())
    max_solve_per_agent = float(solve_per_agent.max())
    print(
        f"[dmpc] n_agents={N_AGENTS}, n_steps={n_steps}, "
        f"min pair dist={min_pair:.3f} m (d_safe={d_safe}), "
        f"max tube dist={max_tube:.3f} m (r_tube={r_tube:.2f}), "
        f"solve mean (per-agent)={solve_per_agent.mean():.1f} ms, "
        f"max per-agent solve={max_solve_per_agent:.1f} ms, "
        f"mean disagreement={disagreement.mean():.4f} m, "
        f"fallbacks={int(fallback_per_step.sum())}"
    )
    print(f"Log + figures written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

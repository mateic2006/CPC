"""Stage 2 entry point: centralized MPC over the full formation.

Runs four UAVs in a V formation along a waypoint path with a 90 degree turn,
producing the ground-truth trajectory the distributed scheme will be compared
against.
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

from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets
from dmpc_uav.simulation.runner import SimulationLog, SimulationRunner
from dmpc_uav.tube import VirtualTube, WaypointPath
from dmpc_uav.viz import (
    Animator2D,
    Animator3D,
    plot_inter_agent_distances,
    plot_tracking_error,
    plot_tube_violations,
)

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "centralized"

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
            log.states[:, i, 0],
            log.states[:, i, 1],
            "-",
            color=colors[i],
            lw=1.4,
            label=f"agent {i}",
        )
        ax.plot(
            log.references[:, i, 0],
            log.references[:, i, 1],
            ":",
            color=colors[i],
            lw=0.9,
            alpha=0.6,
        )
        ax.scatter(log.states[0, i, 0], log.states[0, i, 1], c=colors[i], s=30)
    ax.plot(WAYPOINTS[:, 0], WAYPOINTS[:, 1], "k-", lw=1.0, alpha=0.5, label="path")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", "box")
    ax.set_title("Centralized MPC: xy trajectories (solid) vs references (dotted)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_pairwise_distances(log: SimulationLog, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for k, (i, j) in enumerate(log.pair_indices):
        ax.plot(log.t, log.pairwise_distances[:, k], lw=1.1, label=f"({i},{j})")
    ax.axhline(log.d_safe, color="r", ls="--", lw=1.0, label=f"d_safe={log.d_safe}")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("pairwise distance [m]")
    ax.set_title("Inter-agent distances")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_tube_distances(log: SimulationLog, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    n = log.tube_distances.shape[1]
    for i in range(n):
        ax.plot(log.t, log.tube_distances[:, i], lw=1.1, label=f"agent {i}")
    ax.axhline(log.r_tube, color="r", ls="--", lw=1.0, label=f"r_tube={log.r_tube}")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("distance to tube center [m]")
    ax.set_title("Tube membership")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_inputs(log: SimulationLog, u_min: NDArray[np.float64], u_max: NDArray[np.float64], out_path: Path) -> None:
    n = log.inputs.shape[1]
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    labels = ["ax", "ay", "az"]
    t = log.t[:-1]
    for axis_i in range(3):
        ax = axes[axis_i]
        for i in range(n):
            ax.plot(t, log.inputs[:, i, axis_i], lw=1.0, label=f"agent {i}", alpha=0.85)
        ax.axhline(u_max[axis_i], color="r", ls=":", lw=0.9)
        ax.axhline(u_min[axis_i], color="r", ls=":", lw=0.9)
        ax.set_ylabel(f"{labels[axis_i]} [m/s^2]")
        ax.grid(True, alpha=0.3)
        if axis_i == 0:
            ax.legend(loc="best", fontsize=8, ncol=n)
    axes[-1].set_xlabel("t [s]")
    fig.suptitle("Centralized MPC: control inputs")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_solve_times(log: SimulationLog, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    t = log.t[:-1]
    ax.plot(t, log.solve_times_ms, "C2-", lw=1.0)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("solve time [ms]")
    ax.set_title(
        f"Centralized solve time per iter "
        f"(mean={log.solve_times_ms.mean():.1f} ms, "
        f"max={log.solve_times_ms.max():.1f} ms)"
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

    dt = float(sim["dt"])
    u_min = np.asarray(dyn_cfg["u_min"], dtype=np.float64)
    u_max = np.asarray(dyn_cfg["u_max"], dtype=np.float64)
    d_safe = float(coll_cfg["d_safe"])
    spacing = float(cfg["formation"]["spacing"])

    offsets = formation_offsets(PATTERN, N_AGENTS, spacing)
    formation_extent = float(np.max(np.linalg.norm(offsets, axis=1)))
    # Tube must contain the whole formation plus a tracking margin.
    r_tube = max(float(tube_cfg["radius"]), formation_extent + 0.5)
    initial_states = build_initial_states(offsets, WAYPOINTS[0])

    path = WaypointPath(WAYPOINTS)
    tube = VirtualTube(path=path, radius=r_tube, v_nominal=V_NOMINAL)
    dynamics = DoubleIntegrator3D(u_min=u_min, u_max=u_max)
    controller = CentralizedMPC(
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
    )

    runner = SimulationRunner(
        controller=controller,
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log.save_npz(OUTPUT_DIR / "centralized_log.npz")
    plot_xy_trajectories(log, OUTPUT_DIR / "xy_trajectories.png")
    plot_pairwise_distances(log, OUTPUT_DIR / "pairwise_distances.png")
    plot_tube_distances(log, OUTPUT_DIR / "tube_distances.png")
    plot_inputs(log, u_min, u_max, OUTPUT_DIR / "inputs.png")
    plot_solve_times(log, OUTPUT_DIR / "solve_times.png")

    plot_tracking_error(log, OUTPUT_DIR / "tracking_error")
    plot_inter_agent_distances(log, d_safe, OUTPUT_DIR / "inter_agent_distances")
    plot_tube_violations(log, r_tube, OUTPUT_DIR / "tube_violations")

    decimate = max(1, runner.n_steps // 80)
    anim2d_path = Animator2D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_2d.mp4", fps=20
    )
    anim3d_path = Animator3D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_3d.mp4", fps=20
    )
    print(f"[centralized] animations: {anim2d_path.name}, {anim3d_path.name}")

    min_pair = float(log.pairwise_distances.min())
    max_tube = float(log.tube_distances.max())
    print(
        f"[centralized] n_agents={N_AGENTS}, n_steps={runner.n_steps}, "
        f"min pair dist={min_pair:.3f} m (d_safe={d_safe}), "
        f"max tube dist={max_tube:.3f} m (r_tube={r_tube}), "
        f"solve mean={log.solve_times_ms.mean():.1f} ms, "
        f"solve max={log.solve_times_ms.max():.1f} ms"
    )
    print(f"Log + figures written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

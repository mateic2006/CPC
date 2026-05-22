"""Stage 2 entry point: centralized MPC on the slalom scenario.

Reads `configs/default.yaml` and `scenarios.build_default_slalom()` to
build a single CasADi NLP per step (CentralizedMPC). Saves log + plots
to outputs/centralized/.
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

from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.simulation.scenarios import build_default_slalom
from dmpc_uav.tube import VirtualTube, WaypointPath
from dmpc_uav.tube.radius_profile import multi_gaussian_strangulation
from dmpc_uav.viz import Animator2D, Animator3D, plot_inter_agent_distances

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "centralized"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    return data


def main(config_path: Path = DEFAULT_CONFIG) -> int:
    cfg = load_yaml(config_path)
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    mpc_cfg = cfg["mpc"]
    coll_cfg = cfg["collision"]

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

    mpc = CentralizedMPC(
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

    initial_states = np.zeros((scenario.n_agents, 6), dtype=np.float64)
    initial_states[:, 0:3] = scenario.waypoints[0] + offs_abs

    runner = SimulationRunner(
        controller=mpc,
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
    log.save_npz(OUTPUT_DIR / "centralized_log.npz")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(log.t, log.formation_deviation, "C0-", lw=1.2)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("formation deviation [m]")
    ax.set_title(
        f"Centralized formation deviation "
        f"(mean={log.formation_deviation.mean():.3f}, max={log.formation_deviation.max():.3f})"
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
    print(
        f"[centralized] n_agents={scenario.n_agents}, n_steps={runner.n_steps}, "
        f"min pair dist={min_pair:.3f} m (d_safe={d_safe}), "
        f"max tube dist={max_tube:.3f} m, "
        f"max formation dev={max_dev:.3f} m, "
        f"solve mean={log.solve_times_ms.mean():.1f} ms"
    )
    print(f"Log + figures written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

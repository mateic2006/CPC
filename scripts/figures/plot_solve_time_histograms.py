"""Solve-time histograms per controller from the Stage 4 comparison run.

Re-runs the 3 controllers on the default slalom (does not depend on a
prior `make run-comparison` having been executed) and writes
``outputs/figures/solve_time_histograms.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Reuse the same builders as the comparison driver.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmpc_uav.simulation.runner import SimulationRunner
from run_comparison import (  # type: ignore[import-not-found]
    _build_common,
    _make_centralized,
    _make_dmpc,
    load_yaml,
)

OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "figures" / "solve_time_histograms.png"
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def main() -> int:
    cfg = load_yaml(CONFIG)
    (
        scenario, tube, dynamics, dt, u_min, u_max, d_safe,
        offs_abs, d_rel, graph_radius, initial_states,
    ) = _build_common(cfg)

    controllers = {
        "centralized": _make_centralized(cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt),
        "dmpc_jacobi": _make_dmpc(cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt, graph_radius, "parallel"),
        "dmpc_admm":   _make_dmpc(cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt, graph_radius, "admm"),
    }
    solve_times: dict[str, np.ndarray] = {}
    for label, ctrl in controllers.items():
        runner = SimulationRunner(
            controller=ctrl, dynamics=dynamics, tube=tube,
            offsets=offs_abs, initial_states=initial_states,
            T_final=scenario.T_final, dt=dt,
            r_tube=scenario.r_max, d_safe=d_safe,
        )
        log = runner.run()
        solve_times[label] = log.solve_times_ms
        print(f"[{label}] mean={log.solve_times_ms.mean():.1f} ms, "
              f"p95={np.percentile(log.solve_times_ms, 95):.1f} ms")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    bins = np.linspace(0.0, max(s.max() for s in solve_times.values()) * 1.05, 40)
    for ax, (label, ts), color in zip(axes, solve_times.items(), ["C0", "C1", "C2"], strict=True):
        ax.hist(ts, bins=bins, color=color, alpha=0.85, edgecolor="black", lw=0.4)
        ax.axvline(float(np.percentile(ts, 50)), color="black", ls="--", lw=0.8, label="p50")
        ax.axvline(float(np.percentile(ts, 95)), color="red", ls="--", lw=0.8, label="p95")
        ax.set_title(label)
        ax.set_xlabel("solve time per step [ms]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("count")
    fig.suptitle("Per-step solve-time distribution by controller", y=1.02)
    fig.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

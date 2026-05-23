"""Per-strangulation max formation deviation, bar chart per controller.

Slices each controller's formation_deviation log on the time windows
where the tube radius is below 0.7 * r_max (i.e. inside a strangulation)
and reports max(formation_deviation) in each window.

Re-runs the comparison; writes
``outputs/figures/deviation_per_strangulation.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmpc_uav.simulation.runner import SimulationRunner
from run_comparison import (  # type: ignore[import-not-found]
    _build_common,
    _make_centralized,
    _make_dmpc,
    load_yaml,
)

OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "figures" / "deviation_per_strangulation.png"
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

# Threshold (fraction of r_max) used to identify "inside a strangulation".
R_THRESHOLD_FRAC = 0.7


def _strangulation_windows(r_traj: np.ndarray, r_max: float) -> list[tuple[int, int]]:
    """Return (start, stop) index pairs where r_traj < threshold."""
    threshold = R_THRESHOLD_FRAC * r_max
    inside = r_traj < threshold
    windows: list[tuple[int, int]] = []
    start: int | None = None
    for k in range(inside.size):
        if inside[k] and start is None:
            start = k
        elif not inside[k] and start is not None:
            windows.append((start, k))
            start = None
    if start is not None:
        windows.append((start, inside.size))
    return windows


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
    logs = {}
    for label, ctrl in controllers.items():
        runner = SimulationRunner(
            controller=ctrl, dynamics=dynamics, tube=tube,
            offsets=offs_abs, initial_states=initial_states,
            T_final=scenario.T_final, dt=dt,
            r_tube=scenario.r_max, d_safe=d_safe,
        )
        logs[label] = runner.run()

    ref_log = logs["centralized"]
    windows = _strangulation_windows(ref_log.tube_radius_trajectory, ref_log.r_max)
    if not windows:
        print("No strangulation windows detected; skipping.", file=sys.stderr)
        return 1

    print(f"Detected {len(windows)} strangulation windows:")
    for k, (lo, hi) in enumerate(windows):
        print(f"  #{k+1}: t in [{ref_log.t[lo]:.2f}, {ref_log.t[hi-1]:.2f}] s")

    n_windows = len(windows)
    x = np.arange(n_windows)
    width = 0.27
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for idx, (label, log) in enumerate(logs.items()):
        peaks = [float(log.formation_deviation[lo:hi].max()) for lo, hi in windows]
        offset = (idx - 1) * width
        bars = ax.bar(x + offset, peaks, width, label=label, color=f"C{idx}")
        for bar, peak in zip(bars, peaks, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, peak + 0.02,
                    f"{peak:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"strangulation #{i+1}" for i in range(n_windows)])
    ax.set_ylabel("max formation deviation [m]")
    ax.set_title("Peak formation deviation per strangulation window")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

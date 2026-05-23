"""Plot the tube radius r(s) along arc length s for the default slalom.

Emits ``outputs/figures/tube_radius_profile.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dmpc_uav.simulation.scenarios import build_default_slalom
from dmpc_uav.tube import WaypointPath
from dmpc_uav.tube.radius_profile import multi_gaussian_strangulation

OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "figures" / "tube_radius_profile.png"


def main() -> int:
    scenario = build_default_slalom()
    path = WaypointPath(scenario.waypoints)
    r_fn = multi_gaussian_strangulation(
        r_max=scenario.r_max,
        strangulations=scenario.strangulations,
        d_safe_floor=scenario.d_safe,
    )
    s_grid = np.linspace(0.0, path.total_length(), 600)
    r_vals = np.array([r_fn(float(s)) for s in s_grid])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(s_grid, r_vals, "C0-", lw=1.6, label=r"$r(s)$")
    ax.axhline(scenario.r_max, color="grey", ls=":", lw=0.8, label=fr"$r_{{max}} = {scenario.r_max}$ m")
    ax.axhline(scenario.d_safe, color="C3", ls=":", lw=0.8, label=fr"$d_{{safe}} = {scenario.d_safe}$ m (floor)")
    for k, str_ in enumerate(scenario.strangulations):
        ax.axvline(str_.s_center, color="C1", ls="--", lw=0.6, alpha=0.6)
        ax.annotate(
            fr"$s_{{c,{k+1}}} = {str_.s_center}$" + "\n" + fr"$r_{{min}} = {str_.r_min}$",
            xy=(str_.s_center, str_.r_min),
            xytext=(str_.s_center, str_.r_min - 0.25),
            ha="center", fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.6, color="C1"),
        )
    ax.set_xlabel("arc length s [m]")
    ax.set_ylabel("tube radius r(s) [m]")
    ax.set_title(
        f"Slalom tube radius profile (path length = {path.total_length():.2f} m)"
    )
    ax.set_ylim(0.0, scenario.r_max + 0.15)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=130)
    plt.close(fig)
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""ADMM (multi-iter Jacobi) intra-step convergence at representative steps.

Re-runs the ADMM controller on the default slalom; while running, records
the per-iteration primal residual (``info["r_prim_per_iter"]``) at every
step. Then plots residual-vs-iteration curves for 4 representative steps:
the start, before the first strangulation, inside it, and after exit.

Writes ``outputs/figures/admm_convergence.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmpc_uav.simulation.runner import SimulationRunner
from run_comparison import (  # type: ignore[import-not-found]
    _build_common,
    _make_dmpc,
    load_yaml,
)

OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "figures" / "admm_convergence.png"
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


class _ResidualRecorder:
    """Step-controller adapter that captures ``r_prim_per_iter`` each step."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.N: int = inner.N
        self.records: list[list[float]] = []

    def solve_step(self, t, x_flat, p_tube, r_tube):  # type: ignore[no-untyped-def]
        u, info = self._inner.solve_step(t, x_flat, p_tube, r_tube)
        self.records.append(list(info.get("r_prim_per_iter", [])))
        return u, info


def main() -> int:
    cfg = load_yaml(CONFIG)
    (
        scenario, tube, dynamics, dt, u_min, u_max, d_safe,
        offs_abs, d_rel, graph_radius, initial_states,
    ) = _build_common(cfg)
    admm = _make_dmpc(cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt, graph_radius, "admm")
    recorder = _ResidualRecorder(admm)
    runner = SimulationRunner(
        controller=recorder, dynamics=dynamics, tube=tube,
        offsets=offs_abs, initial_states=initial_states,
        T_final=scenario.T_final, dt=dt,
        r_tube=scenario.r_max, d_safe=d_safe,
    )
    log = runner.run()

    # Find representative step indices.
    r_traj = log.tube_radius_trajectory
    threshold = 0.7 * log.r_max
    inside = r_traj < threshold
    inside_indices = np.where(inside)[0]
    # Take the centre of the first strangulation as the canonical "inside" step.
    if inside_indices.size:
        first_in = int(inside_indices[0])
        first_out = int(inside_indices[-1])
        inside_mid = int(inside_indices[inside_indices.size // 2])
    else:
        first_in = first_out = inside_mid = log.t.size // 2
    candidates = {
        "step 0 (start)": 0,
        f"step {first_in} (entering S1)": first_in,
        f"step {inside_mid} (mid strangulation)": inside_mid,
        f"step {first_out} (exiting last S)": first_out,
    }

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, k in candidates.items():
        # The recorder stores at solve_step time, indexed 0..T-1.
        if k >= len(recorder.records):
            continue
        residuals = recorder.records[k]
        if not residuals:
            continue
        iters = np.arange(1, len(residuals) + 1)
        ax.plot(iters, residuals, marker="o", lw=1.4, label=f"{label}, t={log.t[k]:.2f} s")

    ax.axhline(cfg["dmpc"]["admm"]["tol_prim"], color="grey", ls=":", lw=0.8,
               label=fr"$tol_{{prim}} = {cfg['dmpc']['admm']['tol_prim']}$ m")
    ax.set_xlabel("ADMM iteration")
    ax.set_ylabel(r"primal residual $\max_i\|p_i^{new} - p_i^{old}\|$ [m]")
    ax.set_title("ADMM (multi-iter Jacobi) intra-step convergence")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

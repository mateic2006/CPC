"""Static plots produced from a :class:`SimulationLog`.

All plots use a consistent sans-serif style with an alpha=0.3 grid and emit
both a vector PDF (for the report) and a PNG (for quick inspection).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

if TYPE_CHECKING:
    from dmpc_uav.simulation.runner import SimulationLog


_RC = {
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.bbox": "tight",
}


def _saved(fig: Figure, out: str | Path) -> Path:
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_path.with_suffix(".pdf")
    png_path = out_path.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)
    return pdf_path


def plot_tracking_error(log: SimulationLog, out: str | Path) -> Path:
    """Per-agent position tracking error (distance to tube centerline + offset) vs time."""
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        n = log.tube_distances.shape[1]
        for i in range(n):
            ax.plot(log.t, log.tube_distances[:, i], lw=1.2, label=f"agent {i}")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("position error [m]")
        ax.set_title("Tracking error per agent (distance to assigned setpoint)")
        ax.legend(loc="best", fontsize=9)
        return _saved(fig, out)


def plot_inter_agent_distances(
    log: SimulationLog, d_safe: float, out: str | Path
) -> Path:
    """Pairwise distances vs time, with ``d_safe`` reference line."""
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for k, (i, j) in enumerate(log.pair_indices):
            ax.plot(log.t, log.pairwise_distances[:, k], lw=1.1, label=f"({i},{j})")
        ax.axhline(d_safe, color="r", ls="--", lw=1.0, label=f"d_safe = {d_safe}")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("pairwise distance [m]")
        ax.set_title("Inter-agent distances")
        ax.legend(loc="best", fontsize=9)
        return _saved(fig, out)


def plot_tube_violations(
    log: SimulationLog, r_tube: float, out: str | Path
) -> Path:
    """Per-agent distance to tube center vs ``r_tube``."""
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        n = log.tube_distances.shape[1]
        for i in range(n):
            ax.plot(log.t, log.tube_distances[:, i], lw=1.1, label=f"agent {i}")
        ax.axhline(r_tube, color="r", ls="--", lw=1.0, label=f"r_tube = {r_tube:.2f}")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("distance to tube center [m]")
        ax.set_title("Tube membership")
        ax.legend(loc="best", fontsize=9)
        return _saved(fig, out)


def plot_solve_times(
    log_centralized: SimulationLog | None,
    log_dmpc: SimulationLog | None,
    out: str | Path,
    dmpc_per_agent_ms: NDArray[np.float64] | None = None,
) -> Path:
    """Compare centralized total solve time vs DMPC per-agent times.

    Args:
        dmpc_per_agent_ms: Optional ``(T, n)`` array. If supplied alongside
            ``log_dmpc``, ``max(axis=1)`` and ``mean(axis=1)`` curves are drawn.
    """
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        if log_centralized is not None:
            ax.plot(
                log_centralized.t[:-1],
                log_centralized.solve_times_ms,
                "C3-",
                lw=1.2,
                label="centralized total",
            )
        if log_dmpc is not None:
            if dmpc_per_agent_ms is not None:
                ax.plot(
                    log_dmpc.t[:-1],
                    dmpc_per_agent_ms.max(axis=1),
                    "C0-",
                    lw=1.4,
                    label="DMPC max per agent",
                )
                ax.plot(
                    log_dmpc.t[:-1],
                    dmpc_per_agent_ms.mean(axis=1),
                    "C0--",
                    lw=1.0,
                    alpha=0.7,
                    label="DMPC mean per agent",
                )
            else:
                ax.plot(
                    log_dmpc.t[:-1],
                    log_dmpc.solve_times_ms,
                    "C0-",
                    lw=1.2,
                    label="DMPC max per agent",
                )
        ax.set_xlabel("t [s]")
        ax.set_ylabel("solve time [ms]")
        ax.set_title("Solve time: centralized vs distributed")
        ax.legend(loc="best", fontsize=9)
        return _saved(fig, out)


def plot_formation_deviation(log: SimulationLog, out: str | Path) -> Path:
    """Plot mean inter-agent formation deviation over time."""
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(log.t, log.formation_deviation, "C0-", lw=1.2)
        ax.set_xlabel("t [s]")
        ax.set_ylabel("mean pairwise deviation [m]")
        ax.set_title(
            f"Formation deviation — mean={log.formation_deviation.mean():.3f}, "
            f"max={log.formation_deviation.max():.3f}"
        )
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return _saved(fig, out)


def plot_predictions_disagreement(
    log: SimulationLog,
    disagreement: NDArray[np.float64],
    out: str | Path,
) -> Path:
    """DMPC inter-agent prediction disagreement over time.

    The ``disagreement`` array must have shape ``(T,)`` matching the
    inputs. Typically pulled from the orchestrator's per-step ``info`` dict.
    """
    if disagreement.shape != (log.t.size - 1,):
        raise ValueError(
            f"disagreement must have shape ({log.t.size - 1},), got {disagreement.shape}"
        )
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(9, 4.0))
        ax.plot(log.t[:-1], disagreement, "C2-", lw=1.2)
        ax.set_xlabel("t [s]")
        ax.set_ylabel("disagreement [m]")
        ax.set_title(
            f"DMPC prediction disagreement "
            f"(mean = {disagreement.mean():.4f} m, max = {disagreement.max():.4f} m)"
        )
        return _saved(fig, out)

"""Side-by-side animations of multiple controllers in one mp4.

Each subfigure renders one ``SimulationLog`` with the shared
:class:`VirtualTube` overlay (centerline + per-frame radius). Frames
across subfigures are synchronized; all logs must share the same time
axis (``dt`` and ``n_steps``).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from dmpc_uav.simulation.runner import SimulationLog
from dmpc_uav.tube.virtual_tube import VirtualTube


def _draw_tube_circle_3d(ax: Any, center: np.ndarray, radius: float, axis: str = "z") -> None:
    """Draw a horizontal circle of given radius at given center."""
    theta = np.linspace(0, 2 * np.pi, 64)
    if axis == "z":
        x = center[0] + radius * np.cos(theta)
        y = center[1] + radius * np.sin(theta)
        z = np.full_like(theta, center[2])
        ax.plot(x, y, z, color="grey", alpha=0.35, lw=0.7)


def _validate_logs(logs: Mapping[str, SimulationLog]) -> None:
    if not logs:
        raise ValueError("logs must be non-empty")
    first = next(iter(logs.values()))
    for lbl, lg in logs.items():
        if lg.states.shape != first.states.shape:
            raise ValueError(
                f"log {lbl!r} has shape {lg.states.shape}, expected {first.states.shape}"
            )
        if not np.allclose(lg.t, first.t):
            raise ValueError(f"log {lbl!r} has a different time axis")


def make_side_by_side_3d(
    logs: Mapping[str, SimulationLog],
    tube: VirtualTube,
    output_path: Path,
    fps: int = 20,
    decimate: int = 1,
) -> bool:
    """Render a side-by-side mp4 of all controllers.

    Args:
        logs: mapping ``label -> SimulationLog``. Insertion order is preserved
            in the subfigure layout. All logs must share the same ``t`` axis.
        tube: shared :class:`VirtualTube` (same scenario for all runs).
        output_path: target mp4 path (parent created if needed).
        fps: frames per second.
        decimate: pick every n-th step (1 = keep every step).

    Returns:
        ``True`` if the mp4 was written, ``False`` if ffmpeg is unavailable
        and we silently skipped.
    """
    _validate_logs(logs)
    n_panels = len(logs)
    fig = plt.figure(figsize=(6 * n_panels, 5))
    axes = []
    scatters = []
    labels = list(logs.keys())
    log_list = [logs[lbl] for lbl in labels]
    for idx, lbl in enumerate(labels):
        ax = fig.add_subplot(1, n_panels, idx + 1, projection="3d")
        ax.set_title(lbl)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        # Use the first log's bounds + a small margin (shared scenario).
        positions = log_list[0].states[..., 0:3]
        mins = positions.reshape(-1, 3).min(axis=0) - 1.0
        maxs = positions.reshape(-1, 3).max(axis=0) + 1.0
        ax.set_xlim(mins[0], maxs[0])
        ax.set_ylim(mins[1], maxs[1])
        ax.set_zlim(mins[2], maxs[2])
        axes.append(ax)
        # Scatter handle for agents.
        states_t0 = log_list[idx].states[0, :, 0:3]
        sc = ax.scatter(
            states_t0[:, 0], states_t0[:, 1], states_t0[:, 2], s=40, color=f"C{idx % 10}"
        )
        scatters.append(sc)

    t_axis = log_list[0].t
    n_steps_total = t_axis.shape[0]
    frame_indices = list(range(0, n_steps_total, max(1, decimate)))

    def update(frame: int) -> list[Any]:
        for idx, ax in enumerate(axes):
            log = log_list[idx]
            pts = log.states[frame, :, 0:3]
            scatters[idx]._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
            # Redraw tube circle at this t.
            for line in list(ax.lines):
                line.remove()
            center = tube.center(t_axis[frame])
            radius = tube.radius(t_axis[frame])
            _draw_tube_circle_3d(ax, center, radius)
        return scatters

    ani = animation.FuncAnimation(
        fig, update, frames=frame_indices, interval=1000.0 / fps, blit=False
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        writer = animation.FFMpegWriter(fps=fps)
        ani.save(str(output_path), writer=writer)
        plt.close(fig)
        return True
    except (FileNotFoundError, RuntimeError):
        plt.close(fig)
        return False


def make_side_by_side_2d(
    logs: Mapping[str, SimulationLog],
    tube: VirtualTube,
    output_path: Path,
    fps: int = 20,
    decimate: int = 1,
) -> bool:
    """Top-down 2D side-by-side variant (x-y plane)."""
    _validate_logs(logs)
    n_panels = len(logs)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    labels = list(logs.keys())
    log_list = [logs[lbl] for lbl in labels]
    scatters = []
    tube_lines: list[Any] = []
    for idx, lbl in enumerate(labels):
        ax = axes[idx]
        ax.set_title(lbl)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        positions = log_list[0].states[..., 0:2]
        mins = positions.reshape(-1, 2).min(axis=0) - 1.0
        maxs = positions.reshape(-1, 2).max(axis=0) + 1.0
        ax.set_xlim(mins[0], maxs[0])
        ax.set_ylim(mins[1], maxs[1])
        states_t0 = log_list[idx].states[0, :, 0:3]
        sc = ax.scatter(states_t0[:, 0], states_t0[:, 1], s=40, color=f"C{idx % 10}")
        scatters.append(sc)
        tube_lines.append(None)

    t_axis = log_list[0].t
    n_steps_total = t_axis.shape[0]
    frame_indices = list(range(0, n_steps_total, max(1, decimate)))
    theta = np.linspace(0, 2 * np.pi, 64)

    def update(frame: int) -> list[Any]:
        for idx, ax in enumerate(axes):
            log = log_list[idx]
            pts = log.states[frame, :, 0:2]
            scatters[idx].set_offsets(pts)
            center = tube.center(t_axis[frame])
            radius = tube.radius(t_axis[frame])
            cx = center[0] + radius * np.cos(theta)
            cy = center[1] + radius * np.sin(theta)
            if tube_lines[idx] is not None:
                tube_lines[idx].remove()
            line, = ax.plot(cx, cy, color="grey", alpha=0.35, lw=0.7)
            tube_lines[idx] = line
        return scatters

    ani = animation.FuncAnimation(
        fig, update, frames=frame_indices, interval=1000.0 / fps, blit=False
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        writer = animation.FFMpegWriter(fps=fps)
        ani.save(str(output_path), writer=writer)
        plt.close(fig)
        return True
    except (FileNotFoundError, RuntimeError):
        plt.close(fig)
        return False


__all__ = ["make_side_by_side_2d", "make_side_by_side_3d"]

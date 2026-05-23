"""Side-by-side animations of multiple controllers in one mp4.

Each subfigure renders one ``SimulationLog`` with the shared
:class:`VirtualTube` overlay (full cylindrical surface in 3D, swept
envelope polygon in 2D, plus a dynamic ring/strip showing the
time-varying tube radius at the current centerline position). Frames
across subfigures are synchronised; all logs must share the same time
axis (``dt`` and ``n_steps``).

Reuses the helpers from :mod:`dmpc_uav.viz.animator_3d` and
:mod:`dmpc_uav.viz.animator_2d` so the tube rendering matches the
single-controller animators.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from dmpc_uav.simulation.runner import SimulationLog
from dmpc_uav.tube.virtual_tube import VirtualTube
from dmpc_uav.viz.animator_2d import _tube_envelope_xy
from dmpc_uav.viz.animator_3d import _circle_xyz, _tube_surface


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
    """Render a 3D side-by-side mp4 of all controllers.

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
    labels = list(logs.keys())
    log_list = [logs[lbl] for lbl in labels]
    n_panels = len(labels)
    n_agents = log_list[0].states.shape[1]

    # Sample the full tube surface ONCE (same scenario in every subplot).
    tube_x, tube_y, tube_z = _tube_surface(tube)
    centerline = np.array(
        [tube.path.position(float(s)) for s in np.linspace(0.0, tube.path.total_length(), 200)]
    )

    # Shared limits across panels so they're visually comparable.
    all_xyz = np.vstack(
        [
            log_list[0].states[..., 0:3].reshape(-1, 3),
            np.column_stack([tube_x.ravel(), tube_y.ravel(), tube_z.ravel()]),
        ]
    )
    margin = 0.3
    lo = all_xyz.min(axis=0) - margin
    hi = all_xyz.max(axis=0) + margin

    fig = plt.figure(figsize=(7.5 * n_panels, 6.5))
    axes: list[Any] = []
    radius_circles: list[Any] = []
    agent_dots_per_panel: list[list[Any]] = []
    agent_trails_per_panel: list[list[Any]] = []
    hud_texts: list[Any] = []

    for idx, lbl in enumerate(labels):
        ax = fig.add_subplot(1, n_panels, idx + 1, projection="3d")
        ax.plot_surface(
            tube_x, tube_y, tube_z, color="C0", alpha=0.15, linewidth=0,
            rstride=1, cstride=1, antialiased=False,
        )
        ax.plot(
            centerline[:, 0], centerline[:, 1], centerline[:, 2],
            "k--", lw=0.8, alpha=0.5,
        )
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
        ax.view_init(elev=22, azim=-65)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.set_title(lbl)

        r0 = float(log_list[idx].tube_radius_trajectory[0])
        c0 = tube.center(0.0)
        tang0 = tube.path.tangent(0.0)
        cx, cy, cz = _circle_xyz(c0, tang0, r0)
        (ring,) = ax.plot(cx, cy, cz, "C0-", lw=1.5, alpha=0.7, zorder=6)
        radius_circles.append(ring)

        # Agents use C1..Cn so they're distinct from the tube colour C0.
        dots: list[Any] = []
        trails: list[Any] = []
        for i in range(n_agents):
            color = f"C{i + 1}"
            (dot,) = ax.plot(
                [], [], [], "o", color=color, markersize=6, label=f"agent {i}",
            )
            (trail,) = ax.plot([], [], [], "-", color=color, lw=1.0, alpha=0.5)
            dots.append(dot)
            trails.append(trail)
        agent_dots_per_panel.append(dots)
        agent_trails_per_panel.append(trails)

        hud = ax.text2D(
            0.02, 0.98, "", transform=ax.transAxes,
            ha="left", va="top", fontsize=8, family="monospace",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )
        hud_texts.append(hud)
        axes.append(ax)

    t_axis = log_list[0].t
    frame_indices = list(range(0, t_axis.shape[0], max(1, decimate)))

    def update(frame: int) -> list[Any]:
        t = float(t_axis[frame])
        c_now = tube.center(t)
        tang_now = tube.path.tangent(tube.s_of_t(t))
        for idx in range(n_panels):
            log = log_list[idx]
            r_now = float(log.tube_radius_trajectory[frame])
            cx, cy, cz = _circle_xyz(c_now, tang_now, r_now)
            radius_circles[idx].set_data(cx, cy)
            radius_circles[idx].set_3d_properties(cz)
            for i in range(n_agents):
                xi = log.states[frame, i, 0]
                yi = log.states[frame, i, 1]
                zi = log.states[frame, i, 2]
                agent_dots_per_panel[idx][i].set_data([xi], [yi])
                agent_dots_per_panel[idx][i].set_3d_properties([zi])
                trail = log.states[: frame + 1, i, 0:3]
                agent_trails_per_panel[idx][i].set_data(trail[:, 0], trail[:, 1])
                agent_trails_per_panel[idx][i].set_3d_properties(trail[:, 2])
            solve_ms = (
                float(log.solve_times_ms[frame])
                if frame < log.solve_times_ms.size
                else 0.0
            )
            hud_texts[idx].set_text(
                f"t = {t:5.2f} s\nr = {r_now:.3f} m\nsolve = {solve_ms:5.1f} ms"
            )
        return [*radius_circles, *hud_texts]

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
    """Top-down 2D side-by-side variant (xy plane).

    Tube envelope is drawn as a swept ``+/- r(s)`` polygon (rebuilt each
    frame from the current radius) so strangulations show as the corridor
    narrowing along the path.
    """
    _validate_logs(logs)
    labels = list(logs.keys())
    log_list = [logs[lbl] for lbl in labels]
    n_panels = len(labels)
    n_agents = log_list[0].states.shape[1]

    # Stable axis limits from the maximum-radius envelope.
    r_max = float(log_list[0].tube_radius_trajectory.max())
    centerline_xy, env_max = _tube_envelope_xy(tube, r_max)
    all_xy = log_list[0].states[..., 0:2].reshape(-1, 2)
    all_pts = np.vstack([all_xy, env_max])
    margin = 0.5
    xlim = (all_pts[:, 0].min() - margin, all_pts[:, 0].max() + margin)
    ylim = (all_pts[:, 1].min() - margin, all_pts[:, 1].max() + margin)

    fig, axes_raw = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 6))
    axes: list[Any] = list(axes_raw) if n_panels > 1 else [axes_raw]

    polygons: list[Polygon] = []
    agent_dots_per_panel: list[list[Any]] = []
    agent_trails_per_panel: list[list[Any]] = []
    hud_texts: list[Any] = []

    for idx, lbl in enumerate(labels):
        ax = axes[idx]
        ax.plot(centerline_xy[:, 0], centerline_xy[:, 1], "k--", lw=0.8, alpha=0.6, zorder=1)
        r0 = float(log_list[idx].tube_radius_trajectory[0])
        _, env0 = _tube_envelope_xy(tube, r0)
        poly = Polygon(env0, alpha=0.15, color="C0", zorder=0)
        ax.add_patch(poly)
        polygons.append(poly)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", "box")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(lbl)

        dots: list[Any] = []
        trails: list[Any] = []
        for i in range(n_agents):
            color = f"C{i + 1}"
            (dot,) = ax.plot(
                [], [], "o", color=color, markersize=8, zorder=5, label=f"agent {i}",
            )
            (trail,) = ax.plot([], [], "-", color=color, lw=1.0, alpha=0.5, zorder=3)
            dots.append(dot)
            trails.append(trail)
        agent_dots_per_panel.append(dots)
        agent_trails_per_panel.append(trails)

        hud = ax.text(
            0.02, 0.98, "", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, family="monospace",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )
        hud_texts.append(hud)

    t_axis = log_list[0].t
    frame_indices = list(range(0, t_axis.shape[0], max(1, decimate)))

    def update(frame: int) -> list[Any]:
        t = float(t_axis[frame])
        for idx in range(n_panels):
            log = log_list[idx]
            r_now = float(log.tube_radius_trajectory[frame])
            _, envelope = _tube_envelope_xy(tube, r_now)
            polygons[idx].set_xy(envelope)
            for i in range(n_agents):
                pi = log.states[frame, i, 0:2]
                agent_dots_per_panel[idx][i].set_data([pi[0]], [pi[1]])
                trail = log.states[: frame + 1, i, 0:2]
                agent_trails_per_panel[idx][i].set_data(trail[:, 0], trail[:, 1])
            solve_ms = (
                float(log.solve_times_ms[frame])
                if frame < log.solve_times_ms.size
                else 0.0
            )
            hud_texts[idx].set_text(
                f"t = {t:5.2f} s\nr = {r_now:.3f} m\nsolve = {solve_ms:5.1f} ms"
            )
        return [*polygons, *hud_texts]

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

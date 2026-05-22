"""2D xy animation of the formation evolving inside the virtual tube.

Renders, for each frame:

* Path centerline (xy projection) as a faint dashed black line.
* Tube envelope as a translucent corridor of width ``2 * r_tube``, built
  each frame using the time-varying radius from
  ``log.tube_radius_trajectory`` so strangulations are visually apparent.
* Each agent as a coloured circle plus a thinner trail.
* MPC predictions for every agent as a dashed line emanating from the agent.
* Communication-graph edges as light-grey lines between connected agents.
* A small HUD showing simulated time and the per-step solve time.

Output is written via :meth:`Animator2D.save`. ``ffmpeg`` is used when
available; otherwise the file extension is forced to ``.gif`` and Pillow is
used.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.animation as anim
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from numpy.typing import NDArray

if TYPE_CHECKING:
    from dmpc_uav.simulation.runner import SimulationLog
    from dmpc_uav.tube.virtual_tube import VirtualTube


def _tube_envelope_xy(
    tube: VirtualTube, r: float, n_samples: int = 200
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample the path centerline in xy and build a +/- radius envelope.

    ``r`` is the (time-varying) radius used uniformly along the path for this
    frame. Returns ``(centerline_xy, envelope_polygon_xy)``.
    """
    length = tube.path.total_length()
    s = np.linspace(0.0, length, n_samples)
    centerline = np.array([tube.path.position(float(si))[0:2] for si in s])
    tangents = np.array([tube.path.tangent(float(si))[0:2] for si in s])
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-12)
    normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    left = centerline + normals * r
    right = centerline - normals * r
    polygon = np.vstack([left, right[::-1]])
    return centerline, polygon


class Animator2D:
    """2D xy animator for a :class:`SimulationLog` and matching :class:`VirtualTube`."""

    def __init__(
        self,
        log: SimulationLog,
        tube: VirtualTube,
        decimate: int = 1,
        figsize: tuple[float, float] = (8.0, 7.0),
        agent_marker_size: float = 8.0,
        trail_alpha: float = 0.5,
    ) -> None:
        if decimate < 1:
            raise ValueError(f"decimate must be >= 1, got {decimate}")
        self.log = log
        self.tube = tube
        self.decimate = decimate
        self.frame_indices: NDArray[np.int64] = np.arange(0, log.t.size, decimate)
        self.n_frames: int = self.frame_indices.size
        self.n_agents: int = log.states.shape[1]
        self._fig, self._ax = plt.subplots(figsize=figsize)
        self._agent_marker_size = agent_marker_size
        self._trail_alpha = trail_alpha
        self._setup_static()
        self._setup_dynamic()

    def _setup_static(self) -> None:
        ax = self._ax
        # Use the initial (maximum) radius to set axis limits.
        r0 = float(self.log.tube_radius_trajectory[0])
        centerline, envelope = _tube_envelope_xy(self.tube, r0)
        self._centerline_xy = centerline
        # Draw a placeholder polygon that _update() will replace each frame.
        self._tube_polygon = Polygon(envelope, alpha=0.12, color="C0", zorder=0)
        ax.add_patch(self._tube_polygon)
        ax.plot(centerline[:, 0], centerline[:, 1], "k--", lw=0.8, alpha=0.6, zorder=1)
        # Use the maximum radius envelope for axis limits so the view is stable.
        r_max = float(self.log.tube_radius_trajectory.max())
        _, env_max = _tube_envelope_xy(self.tube, r_max)
        all_xy = self.log.states[:, :, 0:2].reshape(-1, 2)
        all_pts = np.vstack([all_xy, env_max])
        margin = 0.5
        ax.set_xlim(all_pts[:, 0].min() - margin, all_pts[:, 0].max() + margin)
        ax.set_ylim(all_pts[:, 1].min() - margin, all_pts[:, 1].max() + margin)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", "box")
        ax.grid(True, alpha=0.3)
        ax.set_title("Formation in the virtual tube (xy projection)")

    def _setup_dynamic(self) -> None:
        n = self.n_agents
        colors = [f"C{i + 1}" for i in range(n)]  # skip C0 (used by tube)
        self._colors = colors
        self._agent_dots: list[Line2D] = []
        self._agent_trails: list[Line2D] = []
        self._agent_predictions: list[Line2D] = []
        for i in range(n):
            (dot,) = self._ax.plot(
                [], [], "o", color=colors[i], markersize=self._agent_marker_size,
                zorder=5, label=f"agent {i}",
            )
            (trail,) = self._ax.plot(
                [], [], "-", color=colors[i], lw=1.2, alpha=self._trail_alpha, zorder=3,
            )
            (pred,) = self._ax.plot(
                [], [], "--", color=colors[i], lw=1.0, alpha=0.7, zorder=4,
            )
            self._agent_dots.append(dot)
            self._agent_trails.append(trail)
            self._agent_predictions.append(pred)
        self._comm_edges = LineCollection(
            [], colors="gray", linewidths=0.6, alpha=0.6, zorder=2
        )
        self._ax.add_collection(self._comm_edges)
        self._hud_text = self._ax.text(
            0.02, 0.98, "", transform=self._ax.transAxes,
            ha="left", va="top", fontsize=9,
            family="monospace",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )
        self._ax.legend(loc="upper right", fontsize=8)

    def _update(self, frame: int) -> list[Any]:
        idx = int(self.frame_indices[frame])
        t = float(self.log.t[idx])

        # Update tube envelope using the time-varying radius from the log.
        r_now = float(self.log.tube_radius_trajectory[idx])
        _, envelope = _tube_envelope_xy(self.tube, r_now)
        self._tube_polygon.set_xy(envelope)

        for i in range(self.n_agents):
            x_i = self.log.states[idx, i, 0]
            y_i = self.log.states[idx, i, 1]
            self._agent_dots[i].set_data([x_i], [y_i])
            self._agent_trails[i].set_data(
                self.log.states[: idx + 1, i, 0],
                self.log.states[: idx + 1, i, 1],
            )
            if self.log.predictions is not None and idx < self.log.predictions.shape[0]:
                pred = self.log.predictions[idx, i]
                self._agent_predictions[i].set_data(pred[0, :], pred[1, :])
            else:
                self._agent_predictions[i].set_data([], [])
        if self.log.adjacency is not None and idx < self.log.adjacency.shape[0]:
            adj = self.log.adjacency[idx]
            segments = []
            for i in range(self.n_agents):
                for j in range(i + 1, self.n_agents):
                    if adj[i, j]:
                        segments.append(
                            (self.log.states[idx, i, 0:2], self.log.states[idx, j, 0:2])
                        )
            self._comm_edges.set_segments(segments)
        solve_ms = (
            float(self.log.solve_times_ms[idx])
            if idx < self.log.solve_times_ms.size
            else 0.0
        )
        self._hud_text.set_text(
            f"t = {t:5.2f} s\nsolve = {solve_ms:5.1f} ms\nr = {r_now:.3f} m"
        )
        return [
            self._tube_polygon,
            *self._agent_dots,
            *self._agent_trails,
            *self._agent_predictions,
            self._comm_edges,
            self._hud_text,
        ]

    def build(self, fps: int = 30) -> anim.FuncAnimation:
        return anim.FuncAnimation(
            self._fig,
            self._update,
            frames=self.n_frames,
            interval=1000.0 / fps,
            blit=False,
        )

    def save(self, path: str | Path, fps: int = 30) -> Path:
        """Save the animation. Falls back to ``.gif`` if ``ffmpeg`` is missing."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        animation = self.build(fps=fps)
        if out.suffix.lower() == ".mp4" and anim.FFMpegWriter.isAvailable():
            animation.save(str(out), writer=anim.FFMpegWriter(fps=fps), dpi=120)
        else:
            if out.suffix.lower() == ".mp4":
                out = out.with_suffix(".gif")
            animation.save(str(out), writer=anim.PillowWriter(fps=fps), dpi=100)
        plt.close(self._fig)
        return out

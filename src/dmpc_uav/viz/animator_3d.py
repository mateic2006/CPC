"""3D animation of the formation evolving inside the virtual tube.

The tube is rendered as a concatenated cylindrical surface using
``plot_surface`` with a parallel-transport-style frame attached to the path
(local tangent + a default "up" axis). A dynamic circle is drawn each frame
at the tube center position (interpolated from the log centerline) with the
time-varying radius ``log.tube_radius_trajectory[frame_idx]``, making
strangulations visually apparent as the circle shrinks. The remaining elements
(agents, trails, predictions, communication graph) mirror the 2D animator.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.animation as anim
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from dmpc_uav.simulation.runner import SimulationLog
    from dmpc_uav.tube.virtual_tube import VirtualTube


def _frame_along(tangent: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    t = tangent / max(float(np.linalg.norm(tangent)), 1e-12)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(t, up))) > 0.95:
        up = np.array([1.0, 0.0, 0.0])
    e1 = up - np.dot(up, t) * t
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(t, e1)
    return e1, e2


def _tube_surface(
    tube: VirtualTube, n_along: int = 80, n_around: int = 24
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    length = tube.path.total_length()
    s_vals = np.linspace(0.0, length, n_along)
    theta = np.linspace(0.0, 2.0 * np.pi, n_around)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    x = np.zeros((n_along, n_around), dtype=np.float64)
    y = np.zeros_like(x)
    z = np.zeros_like(x)
    for j, s in enumerate(s_vals):
        c = tube.path.position(float(s))
        e1, e2 = _frame_along(tube.path.tangent(float(s)))
        r = float(tube.radius(float(s) / max(tube.v_nominal, 1e-12)))
        for k in range(n_around):
            p = c + r * (cos_t[k] * e1 + sin_t[k] * e2)
            x[j, k] = p[0]
            y[j, k] = p[1]
            z[j, k] = p[2]
    return x, y, z


def _circle_xyz(
    center: NDArray[np.float64],
    tangent: NDArray[np.float64],
    r: float,
    n_pts: int = 40,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return x, y, z arrays for a circle of radius ``r`` centred at
    ``center`` in the plane perpendicular to ``tangent``."""
    e1, e2 = _frame_along(tangent)
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
    pts = center[:, None] + r * (np.outer(e1, np.cos(theta)) + np.outer(e2, np.sin(theta)))
    return pts[0], pts[1], pts[2]


class Animator3D:
    """3D animator for a :class:`SimulationLog` and matching :class:`VirtualTube`."""

    def __init__(
        self,
        log: SimulationLog,
        tube: VirtualTube,
        decimate: int = 1,
        figsize: tuple[float, float] = (9.0, 7.0),
    ) -> None:
        if decimate < 1:
            raise ValueError(f"decimate must be >= 1, got {decimate}")
        self.log = log
        self.tube = tube
        self.decimate = decimate
        self.frame_indices: NDArray[np.int64] = np.arange(0, log.t.size, decimate)
        self.n_frames: int = self.frame_indices.size
        self.n_agents: int = log.states.shape[1]
        self._fig = plt.figure(figsize=figsize)
        self._ax = self._fig.add_subplot(111, projection="3d")
        self._setup()

    def _setup(self) -> None:
        ax = self._ax
        x, y, z = _tube_surface(self.tube)
        ax.plot_surface(
            x, y, z, color="C0", alpha=0.15, linewidth=0,
            rstride=1, cstride=1, antialiased=False,
        )
        n_samples = 200
        s_vals = np.linspace(0.0, self.tube.path.total_length(), n_samples)
        center = np.array([self.tube.path.position(float(si)) for si in s_vals])
        ax.plot(center[:, 0], center[:, 1], center[:, 2], "k--", lw=0.8, alpha=0.5)

        # Limits cover both states and tube envelope.
        all_xyz = np.vstack(
            [
                self.log.states[:, :, 0:3].reshape(-1, 3),
                np.column_stack([x.ravel(), y.ravel(), z.ravel()]),
            ]
        )
        margin = 0.3
        xlo, xhi = all_xyz[:, 0].min() - margin, all_xyz[:, 0].max() + margin
        ylo, yhi = all_xyz[:, 1].min() - margin, all_xyz[:, 1].max() + margin
        zlo, zhi = all_xyz[:, 2].min() - margin, all_xyz[:, 2].max() + margin
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.set_zlim(zlo, zhi)
        # Box aspect proportional to physical extents so the long slalom axis
        # is rendered visibly longer than the cross-section axes.
        ax.set_box_aspect((xhi - xlo, yhi - ylo, zhi - zlo))
        # Camera closer to the action: lower elevation reveals the cross-section
        # ring narrowing inside strangulations.
        ax.view_init(elev=22, azim=-65)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.set_title("Formation in the virtual tube (3D)")

        n = self.n_agents
        colors = [f"C{i + 1}" for i in range(n)]
        self._colors = colors
        self._agent_dots: list[Any] = []
        self._agent_trails: list[Any] = []
        self._agent_predictions: list[Any] = []
        for i in range(n):
            (dot,) = ax.plot(
                [], [], [], "o", color=colors[i], markersize=6, label=f"agent {i}"
            )
            (trail,) = ax.plot([], [], [], "-", color=colors[i], lw=1.0, alpha=0.5)
            (pred,) = ax.plot([], [], [], "--", color=colors[i], lw=0.9, alpha=0.7)
            self._agent_dots.append(dot)
            self._agent_trails.append(trail)
            self._agent_predictions.append(pred)
        self._comm_lines: list[Any] = []

        # Dynamic circle that shows the time-varying tube radius at the current
        # tube center position.  Initialise with the first-frame values.
        r0 = float(self.log.tube_radius_trajectory[0])
        c0 = self.tube.center(0.0)
        tang0 = self.tube.path.tangent(0.0)
        cx, cy, cz = _circle_xyz(c0, tang0, r0)
        (self._radius_circle,) = ax.plot(cx, cy, cz, "C0-", lw=1.5, alpha=0.7, zorder=6)

        self._hud_text = ax.text2D(
            0.02, 0.98, "", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, family="monospace",
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )
        ax.legend(loc="upper right", fontsize=8)

    def _update(self, frame: int) -> list[Any]:
        idx = int(self.frame_indices[frame])
        t = float(self.log.t[idx])

        # Update the dynamic radius circle using the per-frame tube radius.
        r_now = float(self.log.tube_radius_trajectory[idx])
        c_now = self.tube.center(t)
        tang_now = self.tube.path.tangent(self.tube.s_of_t(t))
        cx, cy, cz = _circle_xyz(c_now, tang_now, r_now)
        self._radius_circle.set_data(cx, cy)
        self._radius_circle.set_3d_properties(cz)

        for i in range(self.n_agents):
            xi = self.log.states[idx, i, 0]
            yi = self.log.states[idx, i, 1]
            zi = self.log.states[idx, i, 2]
            self._agent_dots[i].set_data([xi], [yi])
            self._agent_dots[i].set_3d_properties([zi])
            trail = self.log.states[: idx + 1, i, 0:3]
            self._agent_trails[i].set_data(trail[:, 0], trail[:, 1])
            self._agent_trails[i].set_3d_properties(trail[:, 2])
            if self.log.predictions is not None and idx < self.log.predictions.shape[0]:
                p = self.log.predictions[idx, i]
                self._agent_predictions[i].set_data(p[0, :], p[1, :])
                self._agent_predictions[i].set_3d_properties(p[2, :])
            else:
                self._agent_predictions[i].set_data([], [])
                self._agent_predictions[i].set_3d_properties([])

        for line in self._comm_lines:
            line.remove()
        self._comm_lines = []
        if self.log.adjacency is not None and idx < self.log.adjacency.shape[0]:
            adj = self.log.adjacency[idx]
            for i in range(self.n_agents):
                for j in range(i + 1, self.n_agents):
                    if adj[i, j]:
                        pi = self.log.states[idx, i, 0:3]
                        pj = self.log.states[idx, j, 0:3]
                        (ln,) = self._ax.plot(
                            [pi[0], pj[0]], [pi[1], pj[1]], [pi[2], pj[2]],
                            color="gray", lw=0.6, alpha=0.5,
                        )
                        self._comm_lines.append(ln)

        solve_ms = (
            float(self.log.solve_times_ms[idx])
            if idx < self.log.solve_times_ms.size
            else 0.0
        )
        self._hud_text.set_text(
            f"t = {t:5.2f} s\nsolve = {solve_ms:5.1f} ms\nr = {r_now:.3f} m"
        )
        return [
            self._radius_circle,
            *self._agent_dots,
            *self._agent_trails,
            *self._agent_predictions,
            *self._comm_lines,
            self._hud_text,
        ]

    def build(self, fps: int = 30) -> anim.FuncAnimation:
        return anim.FuncAnimation(
            self._fig, self._update, frames=self.n_frames,
            interval=1000.0 / fps, blit=False,
        )

    def save(self, path: str | Path, fps: int = 30) -> Path:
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

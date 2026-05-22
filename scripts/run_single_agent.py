"""Stage 1 entry point: single UAV under linear MPC.

Runs two closed-loop scenarios (step and circular reference) for 10 simulated
seconds each, plots tracking and command/timing diagnostics, and saves the
figures under ``outputs/single_agent/``.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from numpy.typing import NDArray

from dmpc_uav.controllers.mpc_single import SingleAgentMPC
from dmpc_uav.controllers.mpc_tube import TubeMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.scenarios import circular_reference, step_reference
from dmpc_uav.tube import CircularPath, VirtualTube

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "single_agent"

T_FINAL = 10.0
STEP_TARGET = np.array([1.0, 1.0, 2.0])
CIRCLE_RADIUS = 2.0
CIRCLE_OMEGA = 1.0
CIRCLE_CENTER = np.array([0.0, 0.0, 2.0])
TUBE_RADIUS = 0.5
TUBE_START = np.array([3.0, 0.0, 2.0, 0.0, 0.0, 0.0])  # 1 m off the tube center


@dataclass
class RunResult:
    name: str
    time: NDArray[np.float64]
    states: NDArray[np.float64]
    inputs: NDArray[np.float64]
    reference: NDArray[np.float64]
    solve_times_ms: NDArray[np.float64]
    u_min: NDArray[np.float64]
    u_max: NDArray[np.float64]


@dataclass
class TubeRunResult(RunResult):
    tube_centers: NDArray[np.float64] = None  # type: ignore[assignment]
    r_tube: float = 0.0
    slack_max_per_step: NDArray[np.float64] = None  # type: ignore[assignment]


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    return data


def build_mpc(cfg: dict[str, Any]) -> tuple[SingleAgentMPC, DoubleIntegrator3D, float]:
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    mpc_cfg = cfg["mpc"]
    dt = float(sim["dt"])
    u_min = np.asarray(dyn_cfg["u_min"], dtype=np.float64)
    u_max = np.asarray(dyn_cfg["u_max"], dtype=np.float64)
    dynamics = DoubleIntegrator3D(u_min=u_min, u_max=u_max)
    mpc = SingleAgentMPC(
        dynamics=dynamics,
        dt=dt,
        N=int(mpc_cfg["N"]),
        Q=np.asarray(mpc_cfg["Q"], dtype=np.float64),
        R=np.asarray(mpc_cfg["R"], dtype=np.float64),
        Q_terminal=np.asarray(mpc_cfg["Q_terminal"], dtype=np.float64),
        u_min=u_min,
        u_max=u_max,
    )
    return mpc, dynamics, dt


def reference_window(
    full_ref: NDArray[np.float64], k: int, n_horizon: int
) -> NDArray[np.float64]:
    """Slice the reference trajectory for the MPC horizon, padding the tail."""
    t_total = full_ref.shape[1]
    end = min(k + n_horizon + 1, t_total)
    window = full_ref[:, k:end]
    if window.shape[1] < n_horizon + 1:
        pad = np.tile(full_ref[:, -1:], (1, n_horizon + 1 - window.shape[1]))
        window = np.concatenate([window, pad], axis=1)
    return window


def closed_loop_tube(
    name: str,
    x0: NDArray[np.float64],
    tube: VirtualTube,
    cfg: dict[str, Any],
    n_steps: int,
) -> TubeRunResult:
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    mpc_cfg = cfg["mpc"]
    dt = float(sim["dt"])
    n_horizon = int(mpc_cfg["N"])
    u_min = np.asarray(dyn_cfg["u_min"], dtype=np.float64)
    u_max = np.asarray(dyn_cfg["u_max"], dtype=np.float64)
    dynamics = DoubleIntegrator3D(u_min=u_min, u_max=u_max)
    mpc = TubeMPC(
        dynamics=dynamics,
        dt=dt,
        N=n_horizon,
        Q=np.asarray(mpc_cfg["Q"], dtype=np.float64),
        R=np.asarray(mpc_cfg["R"], dtype=np.float64),
        Q_terminal=np.asarray(mpc_cfg["Q_terminal"], dtype=np.float64),
        u_min=u_min,
        u_max=u_max,
        r_tube=tube.radius(0.0),
        slack_penalty=float(mpc_cfg["slack_penalty"]),
    )

    states = np.zeros((6, n_steps + 1))
    inputs = np.zeros((3, n_steps))
    solve_ms = np.zeros(n_steps)
    slack_max = np.zeros(n_steps)
    states[:, 0] = x0
    x = x0.copy()
    tube_centers_full = tube.center_trajectory(0.0, dt, n_steps + 1)

    for k in range(n_steps):
        t_k = k * dt
        ptube_win = tube.center_trajectory(t_k, dt, n_horizon + 1)
        xref_win = np.zeros((6, n_horizon + 1))
        xref_win[0:3, :] = ptube_win
        for j in range(n_horizon + 1):
            xref_win[3:6, j] = tube.path.tangent(tube.s_of_t(t_k + j * dt)) * tube.v_nominal
        t0 = time.perf_counter()
        u_first, _, eps = mpc.solve_with_tube(x, xref_win, ptube_win)
        solve_ms[k] = (time.perf_counter() - t0) * 1000.0
        slack_max[k] = float(np.max(eps))
        inputs[:, k] = u_first
        x = dynamics.step(x, u_first, dt)
        states[:, k + 1] = x

    t = np.arange(n_steps + 1, dtype=np.float64) * dt
    reference = np.zeros((6, n_steps + 1))
    reference[0:3, :] = tube_centers_full
    return TubeRunResult(
        name=name,
        time=t,
        states=states,
        inputs=inputs,
        reference=reference,
        solve_times_ms=solve_ms,
        u_min=mpc.u_min.copy(),
        u_max=mpc.u_max.copy(),
        tube_centers=tube_centers_full,
        r_tube=tube.radius(0.0),
        slack_max_per_step=slack_max,
    )


def closed_loop(
    name: str,
    x0: NDArray[np.float64],
    full_ref: NDArray[np.float64],
    mpc: SingleAgentMPC,
    dynamics: DoubleIntegrator3D,
    dt: float,
    n_steps: int,
) -> RunResult:
    nx, nu, n_horizon = mpc.nx, mpc.nu, mpc.N
    states = np.zeros((nx, n_steps + 1))
    inputs = np.zeros((nu, n_steps))
    solve_ms = np.zeros(n_steps)
    states[:, 0] = x0
    x = x0.copy()
    for k in range(n_steps):
        ref_win = reference_window(full_ref, k, n_horizon)
        t0 = time.perf_counter()
        u_first, _ = mpc.solve(x, ref_win)
        solve_ms[k] = (time.perf_counter() - t0) * 1000.0
        inputs[:, k] = u_first
        x = dynamics.step(x, u_first, dt)
        states[:, k + 1] = x
    t = np.arange(n_steps + 1, dtype=np.float64) * dt
    return RunResult(
        name=name,
        time=t,
        states=states,
        inputs=inputs,
        reference=full_ref[:, : n_steps + 1],
        solve_times_ms=solve_ms,
        u_min=mpc.u_min.copy(),
        u_max=mpc.u_max.copy(),
    )


def plot_3d_trajectory(result: RunResult, out_path: Path) -> None:
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(
        result.reference[0],
        result.reference[1],
        result.reference[2],
        "k--",
        lw=1.5,
        label="reference",
    )
    ax.plot(
        result.states[0],
        result.states[1],
        result.states[2],
        "C0-",
        lw=1.5,
        label="actual",
    )
    ax.scatter(
        result.states[0, 0],
        result.states[1, 0],
        result.states[2, 0],
        c="g",
        s=40,
        label="start",
    )
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(f"{result.name}: 3D trajectory")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_tracking(result: RunResult, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    pos_labels = ["x [m]", "y [m]", "z [m]"]
    vel_labels = ["vx [m/s]", "vy [m/s]", "vz [m/s]"]
    t = result.time
    for i in range(3):
        ax = axes[0, i]
        ax.plot(t, result.reference[i], "k--", lw=1.2, label="ref")
        ax.plot(t, result.states[i], "C0-", lw=1.2, label="actual")
        ax.set_ylabel(pos_labels[i])
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="best")
    for i in range(3):
        ax = axes[1, i]
        ax.plot(t, result.reference[3 + i], "k--", lw=1.2)
        ax.plot(t, result.states[3 + i], "C0-", lw=1.2)
        ax.set_ylabel(vel_labels[i])
        ax.set_xlabel("t [s]")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"{result.name}: per-axis tracking")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_control(result: RunResult, out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    labels = ["ax [m/s^2]", "ay [m/s^2]", "az [m/s^2]"]
    t = result.time[:-1]
    for i in range(3):
        ax = axes[i]
        ax.plot(t, result.inputs[i], "C1-", lw=1.2, label="u")
        ax.axhline(result.u_max[i], color="r", ls=":", lw=1.0, label="bounds")
        ax.axhline(result.u_min[i], color="r", ls=":", lw=1.0)
        ax.set_ylabel(labels[i])
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="best")
    axes[-1].set_xlabel("t [s]")
    fig.suptitle(f"{result.name}: control input")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_tube_distance(result: TubeRunResult, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    t = result.time
    centers = result.tube_centers
    dist = np.linalg.norm(result.states[0:3, :] - centers, axis=0)
    ax = axes[0]
    ax.plot(t, dist, "C0-", lw=1.3, label="|p - p_tube|")
    ax.axhline(result.r_tube, color="r", ls="--", lw=1.0, label="r_tube")
    ax.set_ylabel("distance to tube center [m]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax = axes[1]
    ax.plot(result.time[:-1], result.slack_max_per_step, "C3-", lw=1.0)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("max slack ε over horizon")
    ax.grid(True, alpha=0.3)
    fig.suptitle(f"{result.name}: tube membership")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_tube_3d(result: TubeRunResult, out_path: Path) -> None:
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(
        result.tube_centers[0],
        result.tube_centers[1],
        result.tube_centers[2],
        "k--",
        lw=1.5,
        label="tube center",
    )
    ax.plot(
        result.states[0],
        result.states[1],
        result.states[2],
        "C0-",
        lw=1.5,
        label="actual",
    )
    ax.scatter(
        result.states[0, 0],
        result.states[1, 0],
        result.states[2, 0],
        c="g",
        s=40,
        label="start",
    )
    theta = np.linspace(0, 2 * np.pi, 24)
    for k in range(0, result.tube_centers.shape[1], 20):
        c = result.tube_centers[:, k]
        circle_x = c[0] + result.r_tube * np.cos(theta)
        circle_y = c[1] + result.r_tube * np.sin(theta)
        circle_z = np.full_like(theta, c[2])
        ax.plot(circle_x, circle_y, circle_z, color="C1", alpha=0.25, lw=0.8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(f"{result.name}: 3D trajectory + tube cross-sections")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_solve_times(result: RunResult, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    t = result.time[:-1]
    ax.plot(t, result.solve_times_ms, "C2-", lw=1.0)
    ax.axhline(50.0, color="r", ls=":", lw=1.0, label="50 ms target")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("solve time [ms]")
    ax.set_title(
        f"{result.name}: solve time per iter "
        f"(mean={result.solve_times_ms.mean():.1f} ms, "
        f"max={result.solve_times_ms.max():.1f} ms)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(config_path: Path = DEFAULT_CONFIG) -> int:
    cfg = load_yaml(config_path)
    dt = float(cfg["simulation"]["dt"])
    n_steps = round(T_FINAL / dt)
    t_full = np.arange(n_steps + 1 + cfg["mpc"]["N"]) * dt

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    scenarios: list[tuple[str, NDArray[np.float64], NDArray[np.float64]]] = [
        (
            "step",
            np.zeros(6),
            step_reference(t_full, STEP_TARGET),
        ),
        (
            "circle",
            np.array(
                [
                    CIRCLE_CENTER[0] + CIRCLE_RADIUS,
                    CIRCLE_CENTER[1],
                    CIRCLE_CENTER[2],
                    0.0,
                    CIRCLE_RADIUS * CIRCLE_OMEGA,
                    0.0,
                ]
            ),
            circular_reference(t_full, CIRCLE_RADIUS, CIRCLE_OMEGA, CIRCLE_CENTER),
        ),
    ]

    for name, x0, full_ref in scenarios:
        mpc, dynamics, _ = build_mpc(cfg)
        result = closed_loop(name, x0, full_ref, mpc, dynamics, dt, n_steps)
        plot_3d_trajectory(result, OUTPUT_DIR / f"{name}_3d.png")
        plot_tracking(result, OUTPUT_DIR / f"{name}_tracking.png")
        plot_control(result, OUTPUT_DIR / f"{name}_control.png")
        plot_solve_times(result, OUTPUT_DIR / f"{name}_solvetime.png")

        err = np.linalg.norm(result.states[0:3, 1:] - result.reference[0:3, 1:], axis=0)
        print(
            f"[{name}] mean pos err={err.mean():.4f} m, "
            f"final pos err={err[-1]:.4f} m, "
            f"solve mean={result.solve_times_ms.mean():.1f} ms, "
            f"solve max={result.solve_times_ms.max():.1f} ms"
        )

    tube_path = CircularPath(center=CIRCLE_CENTER, radius=CIRCLE_RADIUS)
    tube = VirtualTube(
        path=tube_path,
        radius=TUBE_RADIUS,
        v_nominal=CIRCLE_RADIUS * CIRCLE_OMEGA,
    )
    tube_result = closed_loop_tube("tube", TUBE_START, tube, cfg, n_steps)
    plot_tube_3d(tube_result, OUTPUT_DIR / "tube_3d.png")
    plot_tracking(tube_result, OUTPUT_DIR / "tube_tracking.png")
    plot_control(tube_result, OUTPUT_DIR / "tube_control.png")
    plot_solve_times(tube_result, OUTPUT_DIR / "tube_solvetime.png")
    plot_tube_distance(tube_result, OUTPUT_DIR / "tube_distance.png")

    centers = tube_result.tube_centers
    dist = np.linalg.norm(tube_result.states[0:3, :] - centers, axis=0)
    settle_idx = next(
        (i for i, d in enumerate(dist) if d <= TUBE_RADIUS),
        None,
    )
    settle_time = settle_idx * dt if settle_idx is not None else float("inf")
    inside_after_settle = (
        bool(np.all(dist[settle_idx:] <= TUBE_RADIUS + 1e-6))
        if settle_idx is not None
        else False
    )
    print(
        f"[tube] start dist={dist[0]:.3f} m, max dist={dist.max():.3f} m, "
        f"r_tube={TUBE_RADIUS}, time-to-tube={settle_time:.2f}s, "
        f"stays inside after settle={inside_after_settle}, "
        f"solve mean={tube_result.solve_times_ms.mean():.1f} ms"
    )

    print(f"Figures written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

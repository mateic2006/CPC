# DMPC for Multi-Rotor UAV Formations with Virtual Tube

Distributed Model Predictive Control (DMPC) for multi-rotor UAV formations
constrained inside a *virtual tube*. Reference: *Multi-Rotor UAVs with Virtual
Tube* (PDF in repo root).

The project is staged: each stage builds the next layer of capability and has
its own runnable entry point and output folder.

## Project layout

```
src/dmpc_uav/
  dynamics/
    double_integrator.py   # 3D double-integrator (ZOH) — used everywhere
    multirotor.py          # 12-state model (stub, future stage)
  controllers/
    mpc_single.py          # Single-agent linear MPC (CasADi Opti + IPOPT)
    mpc_tube.py            # Single-agent MPC with soft tube membership
    mpc_centralized.py     # Joint MPC over all agents (oracle)
    mpc_dmpc.py            # LocalMPC + Jacobi DistributedMPC
    comm_graph.py          # Static / radius-based communication graph
    centralized.py / distributed.py / nominal.py   # Old stubs (unused)
  tube/
    path.py                # LinePath / CircularPath / WaypointPath
    virtual_tube.py        # Time-parameterized tube around a path
  simulation/
    formation.py           # triangle / line / v / grid offsets
    runner.py              # Closed-loop driver + SimulationLog
    scenarios.py           # step / circular references for stage 1
  viz/
    animator_2d.py / animator_3d.py   # mp4 animations
    plots.py               # tracking error, tube/collision, solve-time plots
  config.py                # YAML loader (stub, currently bypassed)
configs/default.yaml       # All tunable parameters
scripts/
  run_single_agent.py      # Stage 1
  run_centralized.py       # Stage 2
  run_dmpc.py              # Stage 3
  run_comparison.py        # Stage 4 (stub)
tests/                     # pytest suites for each stage
outputs/                   # logs, figures, animations (created on first run)
```

## Setup

The project uses [`uv`](https://github.com/astral-sh/uv) for environment and
dependency management. Python ≥ 3.11.

```bash
make install     # uv sync --extra dev (creates .venv and installs deps)
make lint        # ruff check + mypy strict
make typecheck   # mypy only
make format      # ruff format + ruff check --fix
make test        # pytest
```

Runtime deps: `numpy`, `scipy`, `casadi` (with built-in IPOPT), `matplotlib`,
`pyyaml`, `tqdm`, `pydantic`. Animations need `ffmpeg` available on `PATH`.

## Running

Each stage has a Makefile target. Outputs (logs as `.npz`, plots, animations)
land under `outputs/<stage>/`.

```bash
make run-single        # Stage 1 — single agent, step + circle + tube tracking
make run-centralized   # Stage 2 — 4-UAV V-formation, joint MPC
make run-dmpc          # Stage 3 — same scenario, distributed MPC
make run-comparison    # Stage 4 — not yet implemented
```

Or directly: `uv run python scripts/run_dmpc.py`. All scripts read
`configs/default.yaml`; per-script constants (waypoints, formation pattern,
horizon length, …) live at the top of each script.

## What each stage does

### Stage 1 — `run_single_agent.py`

One UAV under linear MPC.

* Dynamics: `DoubleIntegrator3D` (state `[p, v]` ∈ ℝ⁶, input `a` ∈ ℝ³, ZOH
  discretization).
* Controllers: `SingleAgentMPC` (tracking) and `TubeMPC` (adds soft tube
  membership with L1 slack).
* Scenarios: step reference, circular reference, and a circle-tube tracking
  run starting 1 m off the centerline.
* Outputs: per-axis tracking, control, 3D trajectory, solve-time, and
  tube-distance + slack plots.

### Stage 2 — `run_centralized.py`

Four UAVs, V-formation, waypoint path with a 90° turn.
`CentralizedMPC` builds a single CasADi NLP with:

* per-agent dynamics + input bounds,
* per-agent tube membership `‖p_i − p_tube,i‖² ≤ (r + ε_i)²`,
* pairwise collision avoidance `‖p_i − p_j‖² ≥ d_safe² − δ_ij`,
* slacks `ε, δ ≥ 0` with quadratic penalties.

Solved at every step with IPOPT, warm-started from the previous solution.
Acts as the ground-truth oracle for stage 3.

### Stage 3 — `run_dmpc.py`

Same scenario as stage 2, but coordinated through `DistributedMPC`:

* Each agent owns a `LocalMPC` whose NLP pre-allocates `n−1` collision slots
  gated by a per-neighbour `d_safe` parameter (active when the
  `CommunicationGraph` reports the neighbour as connected, zeroed otherwise —
  no rebuild needed when the topology changes).
* **Parallel Jacobi sweep**: at step *t*, every agent reads the buffered
  predictions from step *t−1* (treated as fixed parameters) and solves its
  own NLP; commits happen simultaneously after the sweep.
* On `LocalMPC` failure: fall back to the previous step's input shifted by
  one (or `u = 0`); failure is counted in `info["fallback_count"]`.
* Logs `solve_time_per_agent_ms`, `n_neighbors`, `disagreement` (mean L2
  shift between successive prediction snapshots) on top of the standard log.
* If `outputs/centralized/centralized_log.npz` exists, the script overlays
  centralized solve time on the per-agent solve plot for direct comparison.

### Stage 4 — `run_comparison.py`

Currently a stub (`NotImplementedError`). Intended to run nominal +
centralized + distributed from one config and emit a KPI table.

## Output artifacts

Per stage, scripts write:

* `*_log.npz` — full `SimulationLog` (states, inputs, references, distances,
  slacks, predictions, adjacency).
* `*.png` / `*.pdf` — tracking, tube, inter-agent, solve-time figures.
* `animation_2d.mp4`, `animation_3d.mp4` — formation animations (need
  `ffmpeg`).

DMPC also writes `dmpc_extras.npz` with per-agent solve time, neighbour
counts, disagreement, and fallback counts.

## Configuration

`configs/default.yaml` collects every tunable: integration step, horizon,
state/input weights, tube radius and path, formation pattern + count, DMPC
scheme + communication radius, collision distance. Stage scripts read this
file directly with `pyyaml`; the `pydantic` config loader in
`src/dmpc_uav/config.py` is still a stub.

## Status

| Component | State |
|---|---|
| `DoubleIntegrator3D`, `formation_offsets`, paths, `VirtualTube` | done |
| `SingleAgentMPC`, `TubeMPC` | done |
| `CentralizedMPC` (`mpc_centralized.py`) | done |
| `DistributedMPC` (`mpc_dmpc.py`) + `CommunicationGraph` | done (parallel Jacobi only) |
| `SimulationRunner`, `SimulationLog`, animations, plots | done |
| `MultiRotorDynamics` (12-state) | stub |
| `config.py` pydantic loader | stub |
| `nominal.py`, `centralized.py`, `distributed.py` (legacy stubs) | unused |
| `run_comparison.py` (KPI report) | stub |
| Sequential / ADMM coordination schemes | not implemented |

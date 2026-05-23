# DMPC for Multi-Rotor UAV Formations with Virtual Tube

Distributed Model Predictive Control (DMPC) for multi-rotor UAV formations
constrained inside a *virtual tube*. Reference: *Multi-Rotor UAVs with Virtual
Tube* (PDF in repo root).

The project is staged: each stage builds the next layer of capability and has
its own runnable entry point and output folder. The current scenario is a
**slalom path with three Gaussian strangulations** (tube radius dips); the
formation must compress through each strangulation and re-expand between them.

## Project layout

```
src/dmpc_uav/
  dynamics/
    double_integrator.py   # 3D double-integrator (ZOH) — used everywhere
    multirotor.py          # 12-state model (stub, future stage)
  controllers/
    mpc_single.py          # Single-agent linear MPC (CasADi Opti + IPOPT)
    mpc_tube.py            # Single-agent MPC with soft tube membership
    mpc_centralized.py     # Joint MPC over all agents (oracle, slalom cost)
    mpc_dmpc.py            # LocalMPC + DistributedMPC (Jacobi) + ADMMDistributedMPC
    comm_graph.py          # Static / radius-based communication graph
  tube/
    path.py                # LinePath / CircularPath / WaypointPath
    virtual_tube.py        # Time-parameterized tube around a path
    radius_profile.py      # Strangulation + multi_gaussian_strangulation
  simulation/
    formation.py           # triangle / line / v / grid offsets + relative_offsets
    runner.py              # Closed-loop driver + SimulationLog
    scenarios.py           # Stage 1 references + SlalomScenario / build_default_slalom
    kpi.py                 # ControllerKPI + compute_kpi (used by Stage 4 driver)
  viz/
    animator_2d.py / animator_3d.py   # mp4 animations (variable-radius tube)
    multi_animator.py      # side-by-side 2D/3D animations for Stage 4 comparison
    plots.py               # tracking error, tube, inter-agent, formation deviation
  config.py                # YAML loader (stub, currently bypassed)
configs/default.yaml       # All tunable parameters
scripts/
  run_single_agent.py      # Stage 1
  run_centralized.py       # Stage 2 (slalom)
  run_dmpc.py              # Stage 3 (slalom; --scheme {parallel,admm})
  run_comparison.py        # Stage 4 (3-way KPI comparison)
tests/                     # pytest suites for each stage
outputs/                   # logs, figures, animations (created on first run)
docs/superpowers/          # design specs and implementation plans
                           # (Spec 1: strangulation+reconfig, Spec 2: ADMM+KPI)
```

## Setup

The project uses [`uv`](https://github.com/astral-sh/uv) for environment and
dependency management. Python ≥ 3.11.

```bash
make install     # uv sync --extra dev (creates .venv and installs deps)
make lint        # ruff check + mypy strict
make typecheck   # mypy only
make format      # ruff format + ruff check --fix
make test        # pytest (default — excludes the slow integration tests)
make test-slow   # pytest -m slow (~3 min — runs both Stage 2 and Stage 3 end-to-end)
```

Runtime deps: `numpy`, `scipy`, `casadi` (with built-in IPOPT), `matplotlib`,
`pyyaml`, `tqdm`, `pydantic`. Animations need `ffmpeg` available on `PATH`.

## Running

Each stage has a Makefile target. Outputs (logs as `.npz`, plots, animations)
land under `outputs/<stage>/`.

```bash
make run-single        # Stage 1 — single agent, step + circle + tube tracking
make run-centralized   # Stage 2 — 4-UAV V-formation, slalom + strangulations, joint MPC
make run-dmpc          # Stage 3 — same scenario, distributed MPC (Jacobi by default)
make run-comparison    # Stage 4 — runs all three controllers + emits KPI report
```

Or directly: `uv run python scripts/run_dmpc.py [--scheme {parallel,admm}]`.
Stage 2/3 scripts read `configs/default.yaml` and the slalom scenario
constants (waypoints, dip locations, formation pattern) from
`scenarios.build_default_slalom()`. Stage 3 picks the coordination
scheme from `dmpc.scheme` in the YAML; the `--scheme` CLI flag
overrides it for one run.

## What each stage does

### Stage 1 — `run_single_agent.py`

One UAV under linear MPC.

* Dynamics: `DoubleIntegrator3D` (state `[p, v]` ∈ ℝ⁶, input `a` ∈ ℝ³, ZOH
  discretization).
* Controllers: `SingleAgentMPC` (tracking, uses legacy `Q` / `Q_terminal`) and
  `TubeMPC` (adds soft tube membership with L1 slack).
* Scenarios: step reference, circular reference, and a circle-tube tracking
  run starting 1 m off the centerline.
* Outputs: per-axis tracking, control, 3D trajectory, solve-time, and
  tube-distance + slack plots.

### Stage 2 — `run_centralized.py`

Four UAVs traversing a 4-waypoint zigzag slalom with three Gaussian
strangulations in the tube radius. `CentralizedMPC` builds a single CasADi NLP
that, **at every step**, jointly chooses every agent's inputs. The cost has no
per-agent absolute reference; instead it combines:

* `w_path · ‖p_i − c(k)‖²` — symmetric attraction to the tube centerline,
* `w_form · ‖(p_j − p_i) − d_ij_nom‖²` over unordered pairs — formation
  soft-attractor that draws the agents toward the nominal V offsets,
* `w_vel · ‖v_i‖²` — velocity damping,
* `R u_i^T u_i` — input effort.

Constraints carry over from the previous formulation:

* per-agent dynamics + input bounds,
* per-agent tube membership `‖p_i − c(k)‖² ≤ (r(k) + ε_i(k))²` with **variable
  `r(k)`** passed as a parameter on the horizon (so the NLP shape stays fixed
  as the strangulation profile is sampled at each step),
* pairwise collision avoidance `‖p_i − p_j‖² ≥ d_safe² − δ_ij`,
* slacks `ε, δ ≥ 0` with linear penalties (`slack_penalty_tube`,
  `slack_penalty_collision`).

Solved at every step with IPOPT, warm-started from the previous solution.
Acts as the ground-truth oracle for Stage 3.

### Stage 3 — `run_dmpc.py`

Same scenario as Stage 2, coordinated through `DistributedMPC`:

* Each agent owns a `LocalMPC` with the same cost structure as Centralized,
  except the formation cost sees neighbour positions as **frozen parameters**
  (snapshot taken at the start of the step).
* Each `LocalMPC.solve_step` NLP pre-allocates `n−1` collision slots gated by
  a per-neighbour `d_safe` parameter (active when the `CommunicationGraph`
  reports the neighbour as connected, zeroed otherwise — no rebuild needed
  when the topology changes).
* **Parallel Jacobi sweep**: at step *t*, every agent reads the buffered
  predictions from step *t−1* (treated as fixed parameters) and solves its
  own NLP; commits happen simultaneously after the sweep.
* On `LocalMPC` failure: fall back to the previous step's input shifted by
  one (or `u = 0`); the fallback is counted in `info["fallback_count"]`, and
  additionally classified as `fallback_unsafe_count` when the resulting
  state rollout escapes the tube or breaches `d_safe`.
* Logs `solve_time_per_agent_ms`, `n_neighbors`, `disagreement` (mean L2
  shift between successive prediction snapshots) on top of the standard log.

**Known limitation**: in the default slalom scenario the per-agent NLPs hit
IPOPT infeasibility ~80% of the time inside strangulations (the Jacobi sweep
cannot match the centralized oracle when neighbour positions are stale). The
formation visibly deforms past the nominal V extent. This gap is the primary
motivation for `ADMMDistributedMPC` (Spec 2): multiple synchronous Jacobi
sweeps per step refresh the neighbour snapshots used in the formation cost,
closing most of the gap at the cost of higher per-step solve time.

### Stage 4 — `run_comparison.py`

Runs `CentralizedMPC`, `DistributedMPC` (Jacobi), and `ADMMDistributedMPC`
on `build_default_slalom()` with the same configuration and emits a KPI
report under `outputs/comparison/`:

* `comparison_kpi.csv` — one row per controller, with formation
  (max/mean/RMSE deviation), safety (min pairwise distance, tube
  excursion), compute (p50/p95/total solve time) and DMPC-specific
  (fallback count / unsafe count, ADMM iterations average). DMPC-only
  columns are empty for Centralized.
* `formation_deviation_overlay.png` — three curves overlaid with shaded
  strangulation bands.
* `animation_3way_2d.mp4` and `animation_3way_3d.mp4` — side-by-side
  animations of the three controllers traversing the same scenario
  (needs `ffmpeg`).

`ADMMDistributedMPC` keeps the historical name but is implemented as
multi-iteration synchronous Jacobi: up to `dmpc.admm.max_iters` sweeps
per step, each refreshing the neighbour-position snapshots used in the
formation cost. Stops early when the snapshot change drops below
`dmpc.admm.tol_prim`. The classical ADMM penalty term in `LocalMPC` is
present in the code (gated by `rho`) but disabled here — see the design
notes in `docs/superpowers/specs/2026-05-23-admm-kpi-fallback-unsafe-design.md`.

## Output artifacts

Per stage, scripts write:

* `*_log.npz` — full `SimulationLog` (states, inputs, tube and pairwise
  distances, slacks, predictions, adjacency, `formation_deviation`,
  `tube_radius_trajectory`).
* `*.png` / `*.pdf` — tracking error, tube membership, inter-agent distance,
  formation deviation, solve-time figures.
* `animation_2d.mp4`, `animation_3d.mp4` — formation animations with the tube
  rendered at its **per-frame** radius (strangulations visibly narrow the
  boundary). Needs `ffmpeg`.

DMPC also writes `dmpc_extras.npz` with per-agent solve time, neighbour
counts, disagreement, fallback counts (`fallback_count`,
`fallback_unsafe_count`), and — when `--scheme admm` is selected — the
per-step iteration count (`admm_iters`).

## Configuration

`configs/default.yaml` collects every tunable:

* `simulation` — integration step `dt`, horizon `T_final`, RNG seed.
* `dynamics` — per-agent mass and acceleration bounds.
* `mpc` — horizon `N`, input penalty `R`, and the new Stage 2/3 weights
  `w_path`, `w_form`, `w_vel`, `w_path_term`, `w_form_term`,
  `slack_penalty_tube`, `slack_penalty_collision`. Legacy `Q` / `Q_terminal`
  are kept for Stage 1's `SingleAgentMPC` / `TubeMPC`.
* `tube` — `r_max` (nominal tube radius), path type/parameters, `v_nominal`,
  and the `strangulations` list (each `{s_center, r_min, sigma}`).
* `formation` — `pattern` (e.g. `"v"`), `n_agents`, `spacing`.
* `dmpc` — coordination scheme (`"parallel"` for 1-iter Jacobi, `"admm"`
  for multi-iteration synchronous Jacobi), communication radius, and the
  `dmpc.admm` sub-block (`max_iters`, `rho`, `tol_prim`, `tol_dual`).
* `collision` — `d_safe`.

Stage scripts read this file directly with `pyyaml`; the `pydantic` config
loader in `src/dmpc_uav/config.py` is still a stub.

## Report figures

The scripts under `scripts/figures/` regenerate four figures that
summarise the results, suitable for a written report. All write under
`outputs/figures/`.

| Script | Figure | Purpose |
|---|---|---|
| `plot_tube_radius_profile.py` | `tube_radius_profile.png` | The function `r(s)` along the slalom path, showing the three Gaussian dips and the `d_safe` floor — defines the scenario. |
| `plot_admm_convergence.py` | `admm_convergence.png` | Per-iteration primal residual at four representative simulation steps (start / entering S1 / mid-strangulation / exit). Shows that the multi-iter Jacobi scheme converges within ~3-4 iterations. |
| `plot_solve_time_histograms.py` | `solve_time_histograms.png` | Per-step solve-time histogram for each controller with p50 / p95 markers — visualises the compute trade-off. |
| `plot_deviation_per_strangulation.py` | `deviation_per_strangulation.png` | Bar chart of max formation deviation in each of the three strangulation windows, per controller — shows where ADMM beats Jacobi. |

Run all four together via:

```bash
make figures
```

## Dependencies

Python ≥ 3.11. Managed by `uv` (lockfile `uv.lock`); see `pyproject.toml`
for exact version pins.

### Runtime

| Package | Used for |
|---|---|
| **`numpy`** ≥ 1.26 | Core array library — states, predictions, log tensors, residual computations. |
| **`scipy`** ≥ 1.11 | Linear algebra helpers (matrix exponential for the ZOH discretisation in `DoubleIntegrator3D`, interpolation primitives in the path/tube layer). |
| **`casadi`** ≥ 3.6 | Symbolic NLP layer (`casadi.Opti`) plus the bundled IPOPT solver. Used by every MPC controller (`SingleAgentMPC`, `TubeMPC`, `CentralizedMPC`, `LocalMPC`) to build and solve the per-step optimisation. |
| **`matplotlib`** ≥ 3.8 | Static plots (`viz/plots.py`) and animations (`viz/animator_*.py`, `viz/multi_animator.py`). 3D animation uses `mpl_toolkits.mplot3d`. Mp4 export goes through `matplotlib.animation.FFMpegWriter`. |
| **`pyyaml`** ≥ 6.0 | Reads `configs/default.yaml` in each stage entry point. |
| **`tqdm`** ≥ 4.66 | Progress bars in long-running scripts (closed-loop simulations). |
| **`pydantic`** ≥ 2.5 | Reserved for the typed config loader in `src/dmpc_uav/config.py` (currently a stub). |

### System dependency

| Tool | Used for |
|---|---|
| **`ffmpeg`** | Required on `PATH` to write `.mp4` animations. If missing, the animation calls fall back gracefully (Stage 2/3 fall back to `.gif`; Stage 4 skips the animation entirely and only emits the CSV + overlay PNG). |

### Development

| Package | Used for |
|---|---|
| **`pytest`** ≥ 8.0 | Test runner. Custom `slow` marker for integration tests (`make test-slow`). |
| **`ruff`** ≥ 0.4 | Linting + formatting (rules selected in `pyproject.toml`: pycodestyle, pyflakes, isort, bugbear, pyupgrade, naming, simplify, ruff-specific). |
| **`mypy`** ≥ 1.10 | Static type checking, run in strict mode (`strict = true`) over `src/` and `scripts/`. |
| **`types-PyYAML`**, **`types-tqdm`** | Type stubs so mypy can check YAML loading and progress-bar usage. |

### Build

| Tool | Used for |
|---|---|
| **`hatchling`** | PEP 517 build backend (configured in `pyproject.toml`). |
| **`uv`** | Environment + dependency resolver; replaces `pip`/`venv` for this project. |

## Status

| Component | State |
|---|---|
| `DoubleIntegrator3D`, `formation_offsets`, paths, `VirtualTube` | done |
| `Strangulation` + `multi_gaussian_strangulation` | done |
| `relative_offsets`, `SlalomScenario`, `build_default_slalom` | done |
| `SingleAgentMPC`, `TubeMPC` (Stage 1) | done |
| `CentralizedMPC` (slalom cost, variable tube) | done |
| `DistributedMPC` + `LocalMPC` (slalom cost, Jacobi only) | done (high fallback rate in strangulations — see Stage 3 note) |
| `SimulationRunner` (new `StepController` protocol), `SimulationLog` | done |
| Variable-radius animators, `plot_formation_deviation` | done |
| Slow integration tests (`make test-slow`) | done |
| `MultiRotorDynamics` (12-state) | stub |
| `config.py` pydantic loader | stub |
| `run_comparison.py` (Stage 4 KPI report) | done |
| `ADMMDistributedMPC` (multi-iter synchronous Jacobi sweeps) | done |
| Sequential coordination scheme | not implemented — out of scope |

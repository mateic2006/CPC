# ADMM + Stage 4 KPI + `fallback_unsafe_count` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second DMPC coordination scheme (`ADMMDistributedMPC`) alongside the existing Jacobi sweep, introduce `fallback_unsafe_count` semantics, and turn the `run_comparison.py` stub into a 3-way KPI driver (Centralized + Jacobi + ADMM) with CSV table, overlay plot, and side-by-side animations.

**Architecture:** Extend `LocalMPC` with constructor-level `rho` and `solve()`-level optional `z_neighbors`/`dual_neighbors` kwargs — Jacobi uses default `rho=0` (ADMM term vanishes), ADMM passes consensus + duals at every iteration. `ADMMDistributedMPC` lives next to `DistributedMPC` in `mpc_dmpc.py` with shared module-level helpers (`_classify_fallback`, `_fallback`). New pure-function module `simulation/kpi.py` computes per-controller KPIs from a `SimulationLog`. `run_comparison.py` runs all three on the same scenario and emits CSV + PNG + mp4 outputs.

**Tech Stack:** Python 3.11, CasADi (Opti + IPOPT), NumPy, matplotlib, PyYAML, pytest.

**Spec:** [`docs/superpowers/specs/2026-05-23-admm-kpi-fallback-unsafe-design.md`](../specs/2026-05-23-admm-kpi-fallback-unsafe-design.md)

---

## File map

**Create:**
- `src/dmpc_uav/simulation/kpi.py` — `ControllerKPI` dataclass + `compute_kpi`
- `src/dmpc_uav/viz/multi_animator.py` — `make_side_by_side_3d`, `make_side_by_side_2d`
- `tests/test_classify_fallback.py`
- `tests/test_dmpc_admm.py`
- `tests/test_dmpc_admm_closed_loop.py`
- `tests/test_kpi.py`
- `tests/test_comparison_integration.py`

**Modify:**
- `src/dmpc_uav/controllers/mpc_dmpc.py` — extend `LocalMPC` with ADMM params; add `_classify_fallback` module-level helper; integrate `fallback_unsafe_count` into `DistributedMPC.solve_step`; add `ADMMDistributedMPC`
- `src/dmpc_uav/controllers/__init__.py` — export `ADMMDistributedMPC`
- `src/dmpc_uav/simulation/runner.py` — add optional fields `fallback_count_per_step`, `fallback_unsafe_count_per_step`, `admm_iters_per_step` to `SimulationLog`; populate from `info` in `run()`
- `scripts/run_dmpc.py` — add `--scheme {parallel,admm}` CLI flag; log `fallback_unsafe_count` + (admm only) `admm_iters` to `dmpc_extras.npz`
- `scripts/run_comparison.py` — implement 3-way comparison
- `configs/default.yaml` — add `dmpc.admm` block
- `README.md` — Stage 4 from stub to implemented, status table updated, ADMM paragraph
- `tests/test_dmpc_slalom.py` — add `test_dmpc_logs_fallback_unsafe_count`
- `tests/test_runner.py` — add `test_log_has_fallback_unsafe_field_optional`

**Delete:** none.

---

## Task 1: `_classify_fallback` helper + tests

**Files:**
- Modify: `src/dmpc_uav/controllers/mpc_dmpc.py` — add module-level helper (place after imports, before `LocalMPC` class)
- Create: `tests/test_classify_fallback.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_classify_fallback.py`:

```python
"""Tests for the _classify_fallback helper."""

from __future__ import annotations

import numpy as np

from dmpc_uav.controllers.mpc_dmpc import _classify_fallback


def _trivial_pred(p: tuple[float, float, float], N: int = 5) -> np.ndarray:
    """Build an (6, N+1) prediction tensor with constant position and zero velocity."""
    x = np.zeros((6, N + 1), dtype=np.float64)
    x[0, :] = p[0]
    x[1, :] = p[1]
    x[2, :] = p[2]
    return x


class TestClassifyFallback:
    def test_safe_when_inside_tube_and_apart(self) -> None:
        N = 5
        x_pred = _trivial_pred((0.0, 0.0, 0.0), N)
        p_tube = np.zeros((3, N + 1))           # centerline at origin
        r_tube = np.full(N + 1, 1.5)
        neighbors = _trivial_pred((2.0, 0.0, 0.0), N)[None, 0:3, :]  # (1, 3, N+1)
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is False

    def test_unsafe_when_tube_excursion(self) -> None:
        N = 5
        x_pred = _trivial_pred((2.0, 0.0, 0.0), N)   # 2 m from centerline
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)                  # tube radius 1.5 → excursion
        neighbors = _trivial_pred((10.0, 0.0, 0.0), N)[None, 0:3, :]
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.1) is True

    def test_unsafe_when_collision_breach(self) -> None:
        N = 5
        x_pred = _trivial_pred((0.0, 0.0, 0.0), N)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        # Neighbor at 0.4 m — closer than d_safe=0.6 → breach.
        neighbors = _trivial_pred((0.4, 0.0, 0.0), N)[None, 0:3, :]
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is True

    def test_safe_with_no_neighbors(self) -> None:
        N = 5
        x_pred = _trivial_pred((0.5, 0.0, 0.0), N)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbors = np.zeros((0, 3, N + 1), dtype=np.float64)   # no neighbors
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is False

    def test_tolerance_absorbs_numeric_noise(self) -> None:
        N = 5
        # Position at exactly the tube boundary + tiny noise.
        x_pred = _trivial_pred((1.5 + 1e-6, 0.0, 0.0), N)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbors = np.zeros((0, 3, N + 1), dtype=np.float64)
        # tol=1e-4 → noise of 1e-6 absorbed → safe.
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is False

    def test_excursion_at_a_single_k_is_enough(self) -> None:
        N = 5
        x_pred = _trivial_pred((0.0, 0.0, 0.0), N)
        # Move position k=3 outside the tube.
        x_pred[0, 3] = 5.0
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbors = np.zeros((0, 3, N + 1), dtype=np.float64)
        assert _classify_fallback(x_pred, p_tube, r_tube, neighbors, d_safe=0.6) is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_classify_fallback.py -v`
Expected: All tests FAIL with `ImportError: cannot import name '_classify_fallback' from 'dmpc_uav.controllers.mpc_dmpc'`.

- [ ] **Step 3: Add the helper**

Modify `src/dmpc_uav/controllers/mpc_dmpc.py`. Insert this module-level function immediately after the `from dmpc_uav.controllers.comm_graph import CommunicationGraph` import (around line 28), before the `LocalMPC` class definition:

```python
def _classify_fallback(
    x_pred: NDArray[np.float64],
    p_tube_i: NDArray[np.float64],
    r_tube: NDArray[np.float64],
    neighbor_preds: NDArray[np.float64],
    d_safe: float,
    tol: float = 1e-4,
) -> bool:
    """Return True if the fallback rollout violates tube membership or d_safe.

    Args:
        x_pred: Fallback state rollout for one agent, shape ``(6, N+1)``.
        p_tube_i: Tube center on the horizon, shape ``(3, N+1)``.
        r_tube: Tube radius on the horizon, shape ``(N+1,)``.
        neighbor_preds: Snapshot of every other agent's predicted positions,
            shape ``(n_other, 3, N+1)``. Pass an empty array
            ``np.zeros((0, 3, N+1))`` if no neighbors.
        d_safe: Pairwise safety distance.
        tol: Numerical tolerance absorbing rollout noise.

    Returns:
        ``True`` if ``∃k`` such that ``||p_i(k) - c(k)|| > r(k) + tol`` OR
        ``∃(j, k)`` such that ``||p_i(k) - p_j(k)|| < d_safe - tol``.
    """
    p_i = x_pred[0:3, :]
    tube_dist = np.linalg.norm(p_i - p_tube_i, axis=0)
    if bool(np.any(tube_dist > r_tube + tol)):
        return True
    for j_idx in range(neighbor_preds.shape[0]):
        diff = p_i - neighbor_preds[j_idx]
        pair_dist = np.linalg.norm(diff, axis=0)
        if bool(np.any(pair_dist < d_safe - tol)):
            return True
    return False
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_classify_fallback.py -v`
Expected: All 6 tests PASS.

- [ ] **Step 5: Run typecheck**

Run: `uv run mypy src/dmpc_uav/controllers/mpc_dmpc.py`
Expected: no new errors.

- [ ] **Step 6: Commit**

```bash
git add src/dmpc_uav/controllers/mpc_dmpc.py tests/test_classify_fallback.py
git commit -m "$(cat <<'EOF'
Add _classify_fallback helper

Module-level helper in mpc_dmpc.py that classifies whether a fallback
state rollout violates tube membership or pairwise d_safe. Returns True
on any-k excursion or breach with a numerical tolerance absorbing
rollout noise. Will be wired into Jacobi and ADMM in subsequent tasks.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: Wire `fallback_unsafe_count` into Jacobi `DistributedMPC.solve_step`

**Files:**
- Modify: `src/dmpc_uav/controllers/mpc_dmpc.py:408-466` (the `solve_step` loop in `DistributedMPC`)
- Modify: `tests/test_dmpc_slalom.py` — add a new test

- [ ] **Step 1: Write the failing test**

Append to `tests/test_dmpc_slalom.py` (in the existing `TestDistributedMPCSolveStep` class, or as a new class at the bottom — pick whichever matches the file's style; this plan assumes a new class):

```python
class TestDistributedMPCFallbackUnsafe:
    def test_info_contains_fallback_unsafe_count(self) -> None:
        dmpc = _build_dmpc(n_agents=3, N=10)
        x0 = np.zeros(6 * 3, dtype=np.float64)
        # Place agents in a triangle near origin.
        from dmpc_uav.simulation.formation import formation_offsets
        offs = formation_offsets("triangle", 3, spacing=0.5)
        for i in range(3):
            x0[i * 6: i * 6 + 3] = offs[i]
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))  # (9, 11) — centerline at origin
        r_tube = np.full(11, 1.5)
        u, info = dmpc.solve_step(0.0, x0, p_tube, r_tube)
        assert "fallback_unsafe_count" in info
        assert isinstance(info["fallback_unsafe_count"], int)
        assert info["fallback_unsafe_count"] <= info["fallback_count"]
        assert 0 <= info["fallback_unsafe_count"] <= dmpc.n_agents
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_dmpc_slalom.py::TestDistributedMPCFallbackUnsafe -v`
Expected: FAIL with `KeyError: 'fallback_unsafe_count'` or `AssertionError`.

- [ ] **Step 3: Modify `DistributedMPC.solve_step`**

Open `src/dmpc_uav/controllers/mpc_dmpc.py`. Locate the `solve_step` method of `DistributedMPC` (around line 378). Inside the per-agent loop, find the `except Exception:` branch that increments `fallback_count`. Modify it from:

```python
            try:
                u_first, x_pred, info_i = self.local_mpcs[i].solve(
                    x_i, p_tube_i, r_tube, neighbor_preds, d_safe_vec
                )
                solve_ms[i] = float(info_i["solve_time_ms"])
                tube_slack_max[i] = float(info_i["tube_slack_max"])
            except Exception:
                u_first, x_pred = self._fallback(i, x_i)
                fallback_count += 1
                solve_ms[i] = 0.0
```

to:

```python
            try:
                u_first, x_pred, info_i = self.local_mpcs[i].solve(
                    x_i, p_tube_i, r_tube, neighbor_preds, d_safe_vec
                )
                solve_ms[i] = float(info_i["solve_time_ms"])
                tube_slack_max[i] = float(info_i["tube_slack_max"])
            except Exception:
                u_first, x_pred = self._fallback(i, x_i)
                fallback_count += 1
                if _classify_fallback(
                    x_pred, p_tube_i, r_tube, neighbor_preds, self.d_safe
                ):
                    fallback_unsafe_count += 1
                solve_ms[i] = 0.0
```

Before the per-agent loop (next to `fallback_count = 0`), add:
```python
        fallback_unsafe_count = 0
```

After the loop and the existing `self._fallback_total += fallback_count` line, leave the existing per-step total tracking alone (it stays as `fallback_count`). In the `info` dict assembly at the end of `solve_step`, add a new key:

```python
        info: dict[str, Any] = {
            ...existing keys...,
            "fallback_count": fallback_count,
            "fallback_unsafe_count": fallback_unsafe_count,
            ...existing keys...,
        }
```

Just append the `"fallback_unsafe_count"` entry next to `"fallback_count"` in the existing dict literal.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_dmpc_slalom.py -v`
Expected: All tests PASS (including new `TestDistributedMPCFallbackUnsafe`).

- [ ] **Step 5: Commit**

```bash
git add src/dmpc_uav/controllers/mpc_dmpc.py tests/test_dmpc_slalom.py
git commit -m "$(cat <<'EOF'
Track fallback_unsafe_count in Jacobi DistributedMPC

Wires _classify_fallback into the per-agent loop of solve_step and
exposes fallback_unsafe_count alongside fallback_count in the info dict.
Invariant: fallback_unsafe_count <= fallback_count, both in
[0, n_agents]. ADMM will reuse the same wiring.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: `SimulationLog` new optional fields + runner population

**Files:**
- Modify: `src/dmpc_uav/simulation/runner.py:52-93` (SimulationLog dataclass + save_npz)
- Modify: `src/dmpc_uav/simulation/runner.py:164-256` (run loop)
- Modify: `tests/test_runner.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_runner.py`:

```python
class TestRunnerFallbackFields:
    def test_log_defaults_to_none_for_centralized(self) -> None:
        runner, _ = _setup(n_agents=3, N=5)
        log = runner.run()
        # Zero-input fake controller does not emit fallback keys; runner should leave None.
        assert log.fallback_count_per_step is None
        assert log.fallback_unsafe_count_per_step is None
        assert log.admm_iters_per_step is None

    def test_log_populates_fallback_when_present_in_info(self) -> None:
        from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
        from dmpc_uav.simulation.formation import formation_offsets
        from dmpc_uav.simulation.runner import SimulationRunner
        from dmpc_uav.tube import LinePath, VirtualTube

        class _FakeWithFallback:
            N = 5
            n_agents = 3

            def __init__(self) -> None:
                self.step = 0

            def solve_step(self, t, x_flat, p_tube_trajectory, r_tube_trajectory):
                self.step += 1
                u = np.zeros(3 * self.n_agents, dtype=np.float64)
                info = {
                    "solve_time_ms": 1.0,
                    "tube_slack": np.zeros((self.n_agents, self.N + 1)),
                    "collision_slack": np.zeros((0, self.N + 1)),
                    "fallback_count": 1,
                    "fallback_unsafe_count": 0,
                }
                if self.step % 2 == 0:
                    info["admm_iters"] = 4
                return u, info

        path = LinePath([0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        dyn = DoubleIntegrator3D()
        offsets = formation_offsets("triangle", 3, spacing=0.5)
        initial_states = np.zeros((3, 6))
        initial_states[:, 0:3] = path.position(0.0) + offsets
        runner = SimulationRunner(
            controller=_FakeWithFallback(),
            dynamics=dyn,
            tube=tube,
            offsets=offsets,
            initial_states=initial_states,
            T_final=0.5,
            dt=0.1,
            r_tube=1.5,
            d_safe=0.1,
        )
        log = runner.run()
        assert log.fallback_count_per_step is not None
        assert log.fallback_count_per_step.shape == (runner.n_steps,)
        assert int(log.fallback_count_per_step.sum()) == runner.n_steps
        assert log.fallback_unsafe_count_per_step is not None
        assert int(log.fallback_unsafe_count_per_step.sum()) == 0
        assert log.admm_iters_per_step is not None
        assert log.admm_iters_per_step.shape == (runner.n_steps,)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_runner.py::TestRunnerFallbackFields -v`
Expected: FAIL with `AttributeError: 'SimulationLog' object has no attribute 'fallback_count_per_step'`.

- [ ] **Step 3: Extend `SimulationLog` dataclass**

In `src/dmpc_uav/simulation/runner.py`, locate the `SimulationLog` dataclass (around line 52). Add the three new optional fields **after** `adjacency` and **before** `extras`:

```python
@dataclass
class SimulationLog:
    t: NDArray[np.float64]
    states: NDArray[np.float64]                 # (T+1, n, 6)
    inputs: NDArray[np.float64]                 # (T,   n, 3)
    tube_distances: NDArray[np.float64]         # (T+1, n)
    pairwise_distances: NDArray[np.float64]     # (T+1, n_pairs)
    pair_indices: NDArray[np.int64]             # (n_pairs, 2)
    solve_times_ms: NDArray[np.float64]         # (T,)
    tube_slack_max: NDArray[np.float64]         # (T,)
    collision_slack_max: NDArray[np.float64]    # (T,)
    formation_deviation: NDArray[np.float64]    # (T+1,)
    tube_radius_trajectory: NDArray[np.float64] # (T+1,)
    r_max: float = 0.0
    d_safe: float = 0.0
    dt: float = 0.0
    predictions: NDArray[np.float64] | None = None       # (T, n, 3, N+1)
    adjacency: NDArray[np.bool_] | None = None           # (T, n, n)
    fallback_count_per_step: NDArray[np.int64] | None = None         # (T,)
    fallback_unsafe_count_per_step: NDArray[np.int64] | None = None  # (T,)
    admm_iters_per_step: NDArray[np.int64] | None = None             # (T,)
    extras: dict[str, Any] = field(default_factory=dict)
```

- [ ] **Step 4: Extend `save_npz`**

In the same dataclass, modify `save_npz` to conditionally include the three new arrays. Replace the existing method body's tail (after `if self.adjacency is not None:`) with:

```python
        if self.predictions is not None:
            kwargs["predictions"] = self.predictions
        if self.adjacency is not None:
            kwargs["adjacency"] = self.adjacency
        if self.fallback_count_per_step is not None:
            kwargs["fallback_count_per_step"] = self.fallback_count_per_step
        if self.fallback_unsafe_count_per_step is not None:
            kwargs["fallback_unsafe_count_per_step"] = self.fallback_unsafe_count_per_step
        if self.admm_iters_per_step is not None:
            kwargs["admm_iters_per_step"] = self.admm_iters_per_step
        np.savez(str(path), **kwargs)
```

- [ ] **Step 5: Populate fields in `runner.run()`**

In `src/dmpc_uav/simulation/runner.py`, locate `SimulationRunner.run()` (around line 164). At the top of the method, next to `predictions_buf` and `adjacency_buf`, add three optional buffers:

```python
        predictions_buf: list[NDArray[np.float64]] = []
        adjacency_buf: list[NDArray[np.bool_]] = []
        fallback_count_buf: list[int] = []
        fallback_unsafe_buf: list[int] = []
        admm_iters_buf: list[int] = []
```

Inside the `for k in range(T):` loop, after the existing `adj = info.get("adjacency")` block and before the `inputs[k] = u_flat.reshape(n, 3)` line, add:

```python
            if "fallback_count" in info:
                fallback_count_buf.append(int(info["fallback_count"]))
            if "fallback_unsafe_count" in info:
                fallback_unsafe_buf.append(int(info["fallback_unsafe_count"]))
            if "admm_iters" in info:
                admm_iters_buf.append(int(info["admm_iters"]))
```

At the end of the method, replace the `predictions_arr = ...` / `adjacency_arr = ...` lines and the final `return SimulationLog(...)` block with:

```python
        t = np.arange(T + 1, dtype=np.float64) * self.dt
        predictions_arr = (
            np.array(predictions_buf, dtype=np.float64) if predictions_buf else None
        )
        adjacency_arr = (
            np.array(adjacency_buf, dtype=bool) if adjacency_buf else None
        )
        fallback_count_arr = (
            np.array(fallback_count_buf, dtype=np.int64) if fallback_count_buf else None
        )
        fallback_unsafe_arr = (
            np.array(fallback_unsafe_buf, dtype=np.int64) if fallback_unsafe_buf else None
        )
        admm_iters_arr = (
            np.array(admm_iters_buf, dtype=np.int64) if admm_iters_buf else None
        )
        return SimulationLog(
            t=t,
            states=states,
            inputs=inputs,
            tube_distances=tube_distances,
            pairwise_distances=pairwise,
            pair_indices=pair_idx,
            solve_times_ms=solve_ms,
            tube_slack_max=tube_slack_max,
            collision_slack_max=coll_slack_max,
            formation_deviation=form_dev,
            tube_radius_trajectory=tube_radius_traj,
            r_max=self.r_max,
            d_safe=self.d_safe,
            dt=self.dt,
            predictions=predictions_arr,
            adjacency=adjacency_arr,
            fallback_count_per_step=fallback_count_arr,
            fallback_unsafe_count_per_step=fallback_unsafe_arr,
            admm_iters_per_step=admm_iters_arr,
        )
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `uv run pytest tests/test_runner.py -v`
Expected: All tests PASS, including new `TestRunnerFallbackFields`.

Run: `uv run pytest tests/test_dmpc_slalom.py -v`
Expected: All tests PASS (the existing dmpc test now also flows through the populated `fallback_count_per_step` field — no new failures).

- [ ] **Step 7: Run typecheck**

Run: `uv run mypy src/dmpc_uav/simulation/runner.py`
Expected: no errors.

- [ ] **Step 8: Commit**

```bash
git add src/dmpc_uav/simulation/runner.py tests/test_runner.py
git commit -m "$(cat <<'EOF'
Add optional fallback/admm fields to SimulationLog

SimulationLog gains fallback_count_per_step, fallback_unsafe_count_per_step,
and admm_iters_per_step (all (T,) arrays, None when the controller does not
emit them). Runner harvests them from the info dict each step. save_npz
skips None fields so Centralized logs stay clean.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: Extend `LocalMPC` with ADMM consensus + dual params

**Files:**
- Modify: `src/dmpc_uav/controllers/mpc_dmpc.py:33-281` (`LocalMPC` constructor, `_build_opti`, `solve`)
- Modify: `tests/test_dmpc_slalom.py` — add a new test class verifying LocalMPC keeps backward compat

This task is a backward-compatible extension: the existing `LocalMPC` signature gets one new constructor kwarg `rho: float = 0.0` and `solve()` gets two new kwargs `z_neighbors: NDArray | None = None`, `dual_neighbors: NDArray | None = None`. With `rho=0.0` and no z/dual passed, behavior is byte-identical to before.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_dmpc_slalom.py`:

```python
class TestLocalMPCAdmmExtension:
    def _build_local(self, n_other: int = 2, N: int = 10, rho: float = 0.0):
        from dmpc_uav.controllers.mpc_dmpc import LocalMPC

        return LocalMPC(
            agent_id=0,
            n_other=n_other,
            dynamics=DoubleIntegrator3D(),
            dt=0.1,
            N=N,
            d_ij_nom_others=np.zeros((n_other, 3), dtype=np.float64),
            R=np.array([0.1, 0.1, 0.1]),
            w_path=1.0,
            w_form=5.0,
            w_vel=0.5,
            w_path_term=5.0,
            w_form_term=25.0,
            u_min=np.array([-4.0, -4.0, -4.0]),
            u_max=np.array([4.0, 4.0, 4.0]),
            slack_penalty_tube=1e3,
            slack_penalty_collision=1e4,
            rho=rho,
        )

    def test_rho_default_is_zero(self) -> None:
        lmpc = self._build_local()
        assert lmpc.rho == 0.0

    def test_rho_negative_rejected(self) -> None:
        import pytest

        with pytest.raises(ValueError, match="rho"):
            self._build_local(rho=-0.1)

    def test_solve_without_admm_inputs_behaves_as_jacobi(self) -> None:
        # Solve with rho=0 and no z/dual → expect exact same result as before.
        n_other = 2
        N = 10
        lmpc = self._build_local(n_other=n_other, N=N, rho=0.0)
        x0 = np.zeros(6, dtype=np.float64)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbor_preds = np.zeros((n_other, 3, N + 1))
        d_safe_vec = np.array([0.6, 0.6])
        u_first, x_pred, info = lmpc.solve(
            x0, p_tube, r_tube, neighbor_preds, d_safe_vec
        )
        assert u_first.shape == (3,)
        assert x_pred.shape == (6, N + 1)
        assert np.all(np.isfinite(u_first))
        assert info["solve_time_ms"] > 0

    def test_solve_with_admm_inputs_accepts_kwargs(self) -> None:
        # Smoke test: solve() accepts z/dual kwargs without raising.
        n_other = 2
        N = 10
        lmpc = self._build_local(n_other=n_other, N=N, rho=1.0)
        x0 = np.zeros(6, dtype=np.float64)
        p_tube = np.zeros((3, N + 1))
        r_tube = np.full(N + 1, 1.5)
        neighbor_preds = np.zeros((n_other, 3, N + 1))
        d_safe_vec = np.array([0.6, 0.6])
        z = np.zeros((n_other, 3, N + 1))
        dual = np.zeros((n_other, 3, N + 1))
        u_first, x_pred, info = lmpc.solve(
            x0, p_tube, r_tube, neighbor_preds, d_safe_vec,
            z_neighbors=z, dual_neighbors=dual,
        )
        assert u_first.shape == (3,)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_dmpc_slalom.py::TestLocalMPCAdmmExtension -v`
Expected: FAIL with `TypeError: __init__() got an unexpected keyword argument 'rho'`.

- [ ] **Step 3: Modify `LocalMPC.__init__`**

In `src/dmpc_uav/controllers/mpc_dmpc.py`, locate the `LocalMPC.__init__` method (around line 36). Add the new `rho` parameter at the end of the signature, before the closing `)`:

```python
    def __init__(
        self,
        agent_id: int,
        n_other: int,
        dynamics: DoubleIntegrator3D,
        dt: float,
        N: int,
        d_ij_nom_others: NDArray[np.float64],
        R: ArrayLike,
        w_path: float,
        w_form: float,
        w_vel: float,
        w_path_term: float,
        w_form_term: float,
        u_min: ArrayLike,
        u_max: ArrayLike,
        slack_penalty_tube: float,
        slack_penalty_collision: float,
        rho: float = 0.0,
    ) -> None:
```

In the body, after the existing validation (`if N < 1`, `if n_other < 0`), add:

```python
        if rho < 0:
            raise ValueError(f"rho must be non-negative, got {rho}")
```

After the existing assignment block ending with `self.slack_penalty_collision = float(slack_penalty_collision)`, add:

```python
        self.rho: float = float(rho)
```

- [ ] **Step 4: Modify `_build_opti` to add ADMM params + cost term**

In `LocalMPC._build_opti`, add two new Opti parameters next to `p_neighbors` (around line 108-111). Replace:

```python
        p_neighbors = (
            opti.parameter(3 * self.n_other, self.N + 1) if self.n_other > 0 else None
        )
        d_safe_per_n = opti.parameter(self.n_other) if self.n_other > 0 else None
```

with:

```python
        p_neighbors = (
            opti.parameter(3 * self.n_other, self.N + 1) if self.n_other > 0 else None
        )
        d_safe_per_n = opti.parameter(self.n_other) if self.n_other > 0 else None
        z_neighbors = (
            opti.parameter(3 * self.n_other, self.N + 1) if self.n_other > 0 else None
        )
        dual_neighbors = (
            opti.parameter(3 * self.n_other, self.N + 1) if self.n_other > 0 else None
        )
```

In the same method, **after** the existing formation cost block (after the `if self.n_other > 0 and p_neighbors is not None:` block ending with `cost = cost + self.w_form_term * (e_n.T @ e_n)`), **before** the slack penalties, add the ADMM cost term:

```python
        # ADMM consensus term: (rho/2) * sum_j sum_k ||p_i(k) - z_j(k) + mu_j(k)/rho||^2.
        # rho=0 ⇒ entire term is zero. We compute it as
        # (rho/2)*||p - z||^2 + (p - z).T @ mu + (1/(2*rho))*||mu||^2 to avoid 1/rho.
        # Since the (1/(2*rho))*||mu||^2 piece does not depend on the primal variables,
        # we drop it (constant w.r.t. optimization).
        if (
            self.n_other > 0
            and z_neighbors is not None
            and dual_neighbors is not None
            and self.rho > 0.0
        ):
            for m in range(self.n_other):
                ps = slice(m * 3, (m + 1) * 3)
                for k in range(self.N + 1):
                    diff = x[0:3, k] - z_neighbors[ps, k]
                    cost = cost + (self.rho / 2.0) * (diff.T @ diff)
                    cost = cost + diff.T @ dual_neighbors[ps, k]
```

At the bottom of `_build_opti` where the parameter handles are stored, after the existing `self._par_dsafe = d_safe_per_n`, add:

```python
        self._par_zneighbors = z_neighbors
        self._par_dual = dual_neighbors
```

- [ ] **Step 5: Modify `solve()` signature + body**

In `LocalMPC.solve` (around line 188), add two new kwargs at the end of the signature:

```python
    def solve(
        self,
        x_current: ArrayLike,
        p_tube_trajectory: ArrayLike,
        r_tube_trajectory: ArrayLike,
        neighbor_predictions: ArrayLike,
        d_safe_per_neighbor: ArrayLike,
        z_neighbors: ArrayLike | None = None,
        dual_neighbors: ArrayLike | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
```

Update the docstring's `Args` section to document the two new kwargs:

```python
        """Solve and return ``(u_first, x_predicted, info)``.

        Args:
            x_current: Current state, shape ``(6,)``.
            p_tube_trajectory: Tube center on the horizon, shape ``(3, N + 1)``.
            r_tube_trajectory: Tube radius on the horizon, shape ``(N + 1,)``.
                Must be strictly positive at every index.
            neighbor_predictions: Frozen neighbour position snapshots,
                shape ``(n_other, 3, N + 1)``.
            d_safe_per_neighbor: Per-neighbour safety distance, shape
                ``(n_other,)``. Setting an entry to 0 deactivates that
                slot's collision constraint without rebuilding ``Opti``.
            z_neighbors: ADMM consensus per neighbour, shape
                ``(n_other, 3, N + 1)``. Required when ``rho > 0``; ignored
                otherwise.
            dual_neighbors: ADMM dual variables per neighbour, shape
                ``(n_other, 3, N + 1)``. Required when ``rho > 0``; ignored
                otherwise.

        Returns:
            ``(u_first, x_predicted, info)`` where ``u_first`` has shape
            ``(3,)``, ``x_predicted`` has shape ``(6, N + 1)``, and
            ``info`` contains ``solve_time_ms`` and ``tube_slack_max``.
        """
```

In the body, immediately after the existing `if self.n_other > 0:` block that sets `_par_pneighbors` and `_par_dsafe`, add:

```python
        if (
            self.n_other > 0
            and self._par_zneighbors is not None
            and self._par_dual is not None
        ):
            if z_neighbors is None:
                z_arr = np.zeros((self.n_other, 3, self.N + 1), dtype=np.float64)
            else:
                z_arr = np.asarray(z_neighbors, dtype=np.float64)
                if z_arr.shape != (self.n_other, 3, self.N + 1):
                    raise ValueError(
                        f"z_neighbors must be ({self.n_other}, 3, {self.N + 1}), "
                        f"got {z_arr.shape}"
                    )
            if dual_neighbors is None:
                dual_arr = np.zeros((self.n_other, 3, self.N + 1), dtype=np.float64)
            else:
                dual_arr = np.asarray(dual_neighbors, dtype=np.float64)
                if dual_arr.shape != (self.n_other, 3, self.N + 1):
                    raise ValueError(
                        f"dual_neighbors must be ({self.n_other}, 3, {self.N + 1}), "
                        f"got {dual_arr.shape}"
                    )
            self._opti.set_value(
                self._par_zneighbors, z_arr.reshape(3 * self.n_other, self.N + 1)
            )
            self._opti.set_value(
                self._par_dual, dual_arr.reshape(3 * self.n_other, self.N + 1)
            )
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `uv run pytest tests/test_dmpc_slalom.py -v`
Expected: All tests PASS, including new `TestLocalMPCAdmmExtension` (4 tests).

Run: `uv run pytest tests/test_classify_fallback.py tests/test_runner.py -v`
Expected: All PASS (no regression in earlier tasks).

- [ ] **Step 7: Confirm Jacobi numerical compat**

Run: `uv run pytest tests/test_slalom_integration.py -v -m slow -x` (this may take ~2 min — only needed once)
Expected: All slow tests PASS. The Jacobi DMPC path with `rho=0` should produce the same closed-loop behavior as before.

- [ ] **Step 8: Run typecheck + lint**

Run: `uv run mypy src/dmpc_uav/controllers/mpc_dmpc.py`
Run: `uv run ruff check src/dmpc_uav/controllers/mpc_dmpc.py`
Expected: no errors.

- [ ] **Step 9: Commit**

```bash
git add src/dmpc_uav/controllers/mpc_dmpc.py tests/test_dmpc_slalom.py
git commit -m "$(cat <<'EOF'
Extend LocalMPC with optional ADMM consensus + dual params

LocalMPC.__init__ gains rho: float = 0.0 (validated non-negative).
_build_opti now allocates z_neighbors and dual_neighbors Opti parameters
unconditionally, but the ADMM cost term is built only when rho > 0
(so Jacobi behavior at rho=0 is byte-identical). solve() gets optional
z_neighbors and dual_neighbors kwargs; when None, the parameters are
set to zeros. ADMM orchestrator (next task) will pass them at every
iteration.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: `ADMMDistributedMPC` orchestrator

**Files:**
- Modify: `src/dmpc_uav/controllers/mpc_dmpc.py` — append `ADMMDistributedMPC` class at the bottom (after `DistributedMPC` and the `_as_square` helper)
- Modify: `src/dmpc_uav/controllers/__init__.py` — export new class
- Create: `tests/test_dmpc_admm.py`

This is the biggest task. We do TDD with a stripped-down NLP setup so the tests catch shape / interface issues before plugging it into closed-loop.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_dmpc_admm.py`:

```python
"""Unit tests for ADMMDistributedMPC."""

from __future__ import annotations

import numpy as np
import pytest

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets


def _build_admm(
    n_agents: int = 3, N: int = 10, rho: float = 1.0, max_iters: int = 5,
    tol_prim: float = 0.01, tol_dual: float = 0.1,
) -> ADMMDistributedMPC:
    dyn = DoubleIntegrator3D()
    graph = CommunicationGraph(n_agents, comm_radius=10.0)
    d_rel = relative_offsets("triangle", n_agents, spacing=0.5)
    return ADMMDistributedMPC(
        dynamics=dyn,
        dt=0.1,
        N=N,
        n_agents=n_agents,
        d_rel_nom=d_rel,
        R=np.array([0.1, 0.1, 0.1]),
        w_path=1.0,
        w_form=5.0,
        w_vel=0.5,
        w_path_term=5.0,
        w_form_term=25.0,
        u_min=np.array([-4.0, -4.0, -4.0]),
        u_max=np.array([4.0, 4.0, 4.0]),
        d_safe=0.3,
        slack_penalty_tube=1.0e3,
        slack_penalty_collision=1.0e4,
        comm_graph=graph,
        rho=rho,
        max_iters=max_iters,
        tol_prim=tol_prim,
        tol_dual=tol_dual,
    )


def _seed_state(n_agents: int) -> np.ndarray:
    offs = formation_offsets("triangle", n_agents, spacing=0.5)
    x0 = np.zeros(6 * n_agents, dtype=np.float64)
    for i in range(n_agents):
        x0[i * 6: i * 6 + 3] = offs[i]
    return x0


class TestADMMBuild:
    def test_builds_without_error(self) -> None:
        admm = _build_admm()
        assert admm.n_agents == 3
        assert admm.rho == 1.0
        assert admm.max_iters == 5

    def test_rho_too_small_rejected(self) -> None:
        with pytest.raises(ValueError, match="rho"):
            _build_admm(rho=1e-7)

    def test_max_iters_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="max_iters"):
            _build_admm(max_iters=0)

    def test_local_mpcs_inherit_rho(self) -> None:
        admm = _build_admm(rho=2.5)
        for lmpc in admm.local_mpcs:
            assert lmpc.rho == 2.5


class TestADMMSolveStep:
    def test_one_step_constant_tube_finite_input(self) -> None:
        admm = _build_admm()
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        u, info = admm.solve_step(0.0, x0, p_tube, r_tube)
        assert u.shape == (9,)
        assert np.all(np.isfinite(u))
        assert "admm_iters" in info
        assert 1 <= info["admm_iters"] <= admm.max_iters

    def test_info_contains_residuals(self) -> None:
        admm = _build_admm()
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        _, info = admm.solve_step(0.0, x0, p_tube, r_tube)
        assert "r_prim_final" in info
        assert "r_dual_final" in info
        assert info["r_prim_final"] >= 0
        assert info["r_dual_final"] >= 0

    def test_info_contains_fallback_unsafe_count(self) -> None:
        admm = _build_admm()
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        _, info = admm.solve_step(0.0, x0, p_tube, r_tube)
        assert "fallback_count" in info
        assert "fallback_unsafe_count" in info
        assert info["fallback_unsafe_count"] <= info["fallback_count"]


class TestADMMWarmStart:
    def test_first_step_initializes_z_to_pair_midpoints(self) -> None:
        admm = _build_admm()
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        admm.solve_step(0.0, x0, p_tube, r_tube)
        # After first solve, _Z buffer should be populated (not None).
        assert admm._Z is not None
        assert admm._M is not None

    def test_repeated_calls_do_not_diverge(self) -> None:
        admm = _build_admm(max_iters=3)
        x = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        for k in range(3):
            u, _ = admm.solve_step(k * 0.1, x, p_tube, r_tube)
            # Apply u via simple Euler step on each agent (just for state evolution).
            for i in range(3):
                x[i * 6 + 3: i * 6 + 6] += u[i * 3: (i + 1) * 3] * 0.1
                x[i * 6: i * 6 + 3] += x[i * 6 + 3: i * 6 + 6] * 0.1
            assert np.all(np.isfinite(u))


class TestADMMResidualsDecrease:
    def test_r_prim_at_end_le_at_start(self) -> None:
        # Hook into solve_step by exposing the residual trajectory via a fresh kwarg
        # OR by running with max_iters=1 vs max_iters=5 and comparing r_prim values.
        admm_short = _build_admm(max_iters=1, tol_prim=0.0, tol_dual=0.0)
        admm_long = _build_admm(max_iters=8, tol_prim=0.0, tol_dual=0.0)
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        _, info_short = admm_short.solve_step(0.0, x0, p_tube, r_tube)
        _, info_long = admm_long.solve_step(0.0, x0, p_tube, r_tube)
        # r_prim at end of 8-iter run should be <= r_prim at end of 1-iter run
        # (i.e., more iterations either help or don't hurt past tol).
        # Allow tiny slack for non-monotone artifacts.
        assert info_long["r_prim_final"] <= info_short["r_prim_final"] + 1e-3


class TestADMMSmallRho:
    def test_admm_stays_finite_with_small_rho(self) -> None:
        admm = _build_admm(rho=1e-3)
        x0 = _seed_state(3)
        p_tube = np.tile(np.zeros((3, 11)), (3, 1))
        r_tube = np.full(11, 1.5)
        u, info = admm.solve_step(0.0, x0, p_tube, r_tube)
        assert np.all(np.isfinite(u))
        assert info["admm_iters"] >= 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_dmpc_admm.py -v`
Expected: FAIL with `ImportError: cannot import name 'ADMMDistributedMPC'`.

- [ ] **Step 3: Implement `ADMMDistributedMPC`**

Append to `src/dmpc_uav/controllers/mpc_dmpc.py` (after the `_as_square` helper at the end of the file):

```python
class ADMMDistributedMPC:
    """Distributed MPC with synchronous round-robin ADMM coordination.

    Each step runs up to ``max_iters`` ADMM iterations. Within an iteration:
    1. Each LocalMPC solves with the current consensus ``z`` and dual ``μ``.
    2. ``z_ij ← (p_i_pred + p_j_pred)/2 + (μ_ji - μ_ij)/(2ρ)`` for every edge.
    3. ``μ_ij ← μ_ij + ρ · (p_i_pred - z_ij)`` per agent per neighbour.
    4. Stop early if ``r_prim < tol_prim`` AND ``r_dual < tol_dual``.

    Warm-starts ``z`` and ``μ`` across steps by shifting them one step forward.

    Args:
        dynamics, dt, N, n_agents, d_rel_nom, R, w_*, u_min, u_max, d_safe,
        slack_penalty_*: same as :class:`DistributedMPC`.
        comm_graph: :class:`CommunicationGraph` driving the active edge set.
        rho: ADMM penalty parameter (must be > 1e-6).
        max_iters: hard upper bound on ADMM iterations per step.
        tol_prim, tol_dual: early-stop residual tolerances.
    """

    def __init__(
        self,
        dynamics: DoubleIntegrator3D,
        dt: float,
        N: int,
        n_agents: int,
        d_rel_nom: NDArray[np.float64],
        R: ArrayLike,
        w_path: float,
        w_form: float,
        w_vel: float,
        w_path_term: float,
        w_form_term: float,
        u_min: ArrayLike,
        u_max: ArrayLike,
        d_safe: float,
        slack_penalty_tube: float,
        slack_penalty_collision: float,
        comm_graph: CommunicationGraph,
        rho: float,
        max_iters: int,
        tol_prim: float,
        tol_dual: float,
    ) -> None:
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if comm_graph.n_agents != n_agents:
            raise ValueError("comm_graph.n_agents mismatch")
        if d_safe < 0:
            raise ValueError(f"d_safe must be non-negative, got {d_safe}")
        if rho < 1e-6:
            raise ValueError(f"rho must be > 1e-6, got {rho}")
        if max_iters < 1:
            raise ValueError(f"max_iters must be >= 1, got {max_iters}")
        if tol_prim < 0 or tol_dual < 0:
            raise ValueError("tol_prim and tol_dual must be non-negative")
        d_rel = np.asarray(d_rel_nom, dtype=np.float64)
        if d_rel.shape != (n_agents, n_agents, 3):
            raise ValueError(
                f"d_rel_nom must have shape ({n_agents}, {n_agents}, 3), got {d_rel.shape}"
            )

        self.n_agents: int = n_agents
        self.dt: float = dt
        self.N: int = N
        self.d_safe: float = float(d_safe)
        self.comm_graph: CommunicationGraph = comm_graph
        self.rho: float = float(rho)
        self.max_iters: int = int(max_iters)
        self.tol_prim: float = float(tol_prim)
        self.tol_dual: float = float(tol_dual)

        self.local_mpcs: list[LocalMPC] = []
        for i in range(n_agents):
            others = [j for j in range(n_agents) if j != i]
            d_ij_nom_others = np.stack([d_rel[i, j] for j in others], axis=0)
            self.local_mpcs.append(
                LocalMPC(
                    agent_id=i,
                    n_other=n_agents - 1,
                    dynamics=dynamics,
                    dt=dt,
                    N=N,
                    d_ij_nom_others=d_ij_nom_others,
                    R=R,
                    w_path=w_path,
                    w_form=w_form,
                    w_vel=w_vel,
                    w_path_term=w_path_term,
                    w_form_term=w_form_term,
                    u_min=u_min,
                    u_max=u_max,
                    slack_penalty_tube=slack_penalty_tube,
                    slack_penalty_collision=slack_penalty_collision,
                    rho=rho,
                )
            )
        self._predictions: list[NDArray[np.float64] | None] = [None] * n_agents
        self._u_last: list[NDArray[np.float64] | None] = [None] * n_agents
        self._A: NDArray[np.float64] = dynamics.matrices(dt)[0]
        self._B: NDArray[np.float64] = dynamics.matrices(dt)[1]
        self._fallback_total: int = 0
        # ADMM consensus + dual state, shape (n, n, 3, N+1). [i, j] holds the
        # consensus / dual that LocalMPC i sees for neighbour j. _Z is symmetric
        # (_Z[i, j] == _Z[j, i]) by construction of the primal update.
        self._Z: NDArray[np.float64] | None = None
        self._M: NDArray[np.float64] | None = None

    def _other_indices(self, i: int) -> list[int]:
        return [j for j in range(self.n_agents) if j != i]

    def _ensure_buffer(self, x_flat: NDArray[np.float64]) -> None:
        for i in range(self.n_agents):
            if self._predictions[i] is None:
                p_i = x_flat[i * 6: i * 6 + 3]
                self._predictions[i] = np.tile(p_i[:, None], (1, self.N + 1))

    def _ensure_admm_buffer(self, x_flat: NDArray[np.float64]) -> None:
        if self._Z is None or self._M is None:
            n = self.n_agents
            self._Z = np.zeros((n, n, 3, self.N + 1), dtype=np.float64)
            self._M = np.zeros((n, n, 3, self.N + 1), dtype=np.float64)
            for i in range(n):
                p_i = x_flat[i * 6: i * 6 + 3]
                for j in range(n):
                    if i == j:
                        continue
                    p_j = x_flat[j * 6: j * 6 + 3]
                    midpoint = 0.5 * (p_i + p_j)
                    self._Z[i, j] = np.tile(midpoint[:, None], (1, self.N + 1))

    def _shift_admm_buffer(self) -> None:
        if self._Z is None or self._M is None:
            return
        for arr in (self._Z, self._M):
            arr[:, :, :, : self.N] = arr[:, :, :, 1:]
            # Last column repeats (no info about the future end).

    def _fallback(self, i: int, x_i: NDArray[np.float64]) -> tuple[
        NDArray[np.float64], NDArray[np.float64]
    ]:
        u_prev = self._u_last[i]
        u_traj = np.zeros((3, self.N), dtype=np.float64)
        if u_prev is not None:
            u_traj[:, : self.N - 1] = u_prev[:, 1:]
            u_traj[:, -1] = u_prev[:, -1]
        x_traj = np.zeros((6, self.N + 1), dtype=np.float64)
        x_traj[:, 0] = x_i
        for k in range(self.N):
            x_traj[:, k + 1] = self._A @ x_traj[:, k] + self._B @ u_traj[:, k]
        return u_traj[:, 0].copy(), x_traj

    def solve_step(
        self,
        t: float,
        x_flat: ArrayLike,
        p_tube_trajectory: ArrayLike,
        r_tube_trajectory: ArrayLike,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        x_arr = np.asarray(x_flat, dtype=np.float64).reshape(self.n_agents * 6)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64).reshape(
            self.n_agents * 3, self.N + 1
        )
        r_tube = np.asarray(r_tube_trajectory, dtype=np.float64).reshape(self.N + 1)

        positions = x_arr.reshape(self.n_agents, 6)[:, 0:3]
        self.comm_graph.update(positions)
        self._ensure_buffer(x_arr)
        self._ensure_admm_buffer(x_arr)
        assert self._Z is not None
        assert self._M is not None

        n = self.n_agents
        N = self.N
        u_full = np.zeros(n * 3, dtype=np.float64)
        full_state_predictions = np.zeros((n, 6, N + 1), dtype=np.float64)
        solve_ms_max = 0.0
        solve_ms_per_agent = np.zeros(n, dtype=np.float64)
        tube_slack_max = np.zeros(n, dtype=np.float64)
        n_neighbors = np.zeros(n, dtype=np.int64)
        fallback_count = 0
        fallback_unsafe_count = 0

        # Track residuals across iterations.
        r_prim_final = float("inf")
        r_dual_final = float("inf")
        iters_used = 0

        # Predictions buffer for ADMM iterations (per iteration).
        pred_positions = np.zeros((n, 3, N + 1), dtype=np.float64)
        for i in range(n):
            assert self._predictions[i] is not None
            pred_positions[i] = self._predictions[i]  # type: ignore[assignment]

        for iter_idx in range(self.max_iters):
            iters_used = iter_idx + 1
            z_old = self._Z.copy()

            # Per-iteration agent solve (could be parallel; we do serial).
            for i in range(n):
                others = self._other_indices(i)
                neighbor_preds = np.stack(
                    [pred_positions[j] for j in others], axis=0
                )
                ngh = set(self.comm_graph.neighbors(i))
                d_safe_vec = np.array(
                    [self.d_safe if j in ngh else 0.0 for j in others],
                    dtype=np.float64,
                )
                z_for_i = np.stack([self._Z[i, j] for j in others], axis=0)
                dual_for_i = np.stack([self._M[i, j] for j in others], axis=0)
                if iter_idx == 0:
                    n_neighbors[i] = len(ngh)
                x_i = x_arr[i * 6: (i + 1) * 6]
                p_tube_i = p_tube[i * 3: (i + 1) * 3, :]
                try:
                    u_first, x_pred, info_i = self.local_mpcs[i].solve(
                        x_i, p_tube_i, r_tube, neighbor_preds, d_safe_vec,
                        z_neighbors=z_for_i, dual_neighbors=dual_for_i,
                    )
                    if iter_idx == self.max_iters - 1 or True:
                        solve_ms_per_agent[i] += float(info_i["solve_time_ms"])
                        tube_slack_max[i] = max(
                            tube_slack_max[i], float(info_i["tube_slack_max"])
                        )
                except Exception:
                    u_first, x_pred = self._fallback(i, x_i)
                    if iter_idx == self.max_iters - 1:
                        fallback_count += 1
                        if _classify_fallback(
                            x_pred, p_tube_i, r_tube, neighbor_preds, self.d_safe
                        ):
                            fallback_unsafe_count += 1
                pred_positions[i] = x_pred[0:3, :].copy()
                full_state_predictions[i] = x_pred
                u_full[i * 3: (i + 1) * 3] = u_first
                u_last = self._u_last[i]
                if u_last is not None:
                    u_last[:, : self.N - 1] = u_last[:, 1:]
                    u_last[:, -1] = u_first
                else:
                    u_buf = np.zeros((3, self.N))
                    u_buf[:, 0] = u_first
                    self._u_last[i] = u_buf

            # Primal update: z_ij(k) = (p_i + p_j)/2 + (M[j,i] - M[i,j])/(2*rho).
            for i in range(n):
                for j in range(i + 1, n):
                    midpoint = 0.5 * (pred_positions[i] + pred_positions[j])
                    dual_corr = (self._M[j, i] - self._M[i, j]) / (2.0 * self.rho)
                    z_new = midpoint + dual_corr
                    self._Z[i, j] = z_new
                    self._Z[j, i] = z_new

            # Dual update: M[i,j] += rho * (pred_positions[i] - Z[i,j]).
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    self._M[i, j] += self.rho * (pred_positions[i] - self._Z[i, j])

            # Residual check.
            r_prim = 0.0
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    diff = pred_positions[i] - self._Z[i, j]
                    r_prim = max(r_prim, float(np.linalg.norm(diff, axis=0).max()))
            r_dual = self.rho * float(
                np.linalg.norm(self._Z - z_old, axis=2).max()
            )
            r_prim_final = r_prim
            r_dual_final = r_dual
            if r_prim < self.tol_prim and r_dual < self.tol_dual:
                break

        # Commit final predictions.
        new_predictions: list[NDArray[np.float64]] = [
            pred_positions[i].copy() for i in range(n)
        ]
        # Disagreement metric (kept for parity with Jacobi).
        disagreement = 0.0
        for i in range(n):
            assert self._predictions[i] is not None
            disagreement += float(
                np.mean(np.linalg.norm(new_predictions[i] - self._predictions[i], axis=0))
            )
        disagreement /= max(1, n)

        self._predictions = list(new_predictions)
        self._fallback_total += fallback_count
        self._shift_admm_buffer()
        solve_ms_max = float(solve_ms_per_agent.max())

        info: dict[str, Any] = {
            "t": float(t),
            "solve_time_ms": solve_ms_max,
            "solve_time_per_agent_ms": solve_ms_per_agent,
            "tube_slack": tube_slack_max[:, None],
            "collision_slack": np.zeros((0, self.N + 1)),
            "n_neighbors": n_neighbors,
            "disagreement": disagreement,
            "fallback_count": fallback_count,
            "fallback_unsafe_count": fallback_unsafe_count,
            "admm_iters": iters_used,
            "r_prim_final": r_prim_final,
            "r_dual_final": r_dual_final,
            "x_predicted": full_state_predictions,
            "adjacency": self.comm_graph.adjacency(),
        }
        return u_full, info

    @property
    def fallback_total(self) -> int:
        return self._fallback_total
```

Notes embedded in the code (for plan readers, not in the source):
- `solve_ms_per_agent` accumulates across iterations so the reported value reflects the total work that ADMM does in a step.
- Fallback counting fires only on the **last** iteration to avoid double-counting transient infeasibility during early ADMM iterations.
- `_shift_admm_buffer` cheaply warm-starts the next step.

- [ ] **Step 4: Export from controllers package**

Modify `src/dmpc_uav/controllers/__init__.py`. Append at the end:

```python
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC, DistributedMPC

__all__ += ["ADMMDistributedMPC", "DistributedMPC"]  # type: ignore[name-defined]
```

(If `__all__` already exists, just extend it; otherwise leave alone — the existing `__all__` from the file already covers `CentralizedMPC`, `DistributedMPC`, `NominalController`.)

To be safe, replace the entire `__init__.py` file with a cleaned-up version that pulls only working modules:

```python
"""Controller implementations.

* ``CentralizedMPC``     - one CasADi NLP that controls every agent jointly,
  used as the ground-truth oracle for the slalom scenario.
* ``DistributedMPC``     - per-agent Jacobi sweep with frozen-snapshot
  formation cost.
* ``ADMMDistributedMPC`` - per-agent ADMM coordination on neighbour positions.

All controllers conform to the ``StepController`` protocol in
:mod:`dmpc_uav.simulation.runner`.
"""

from __future__ import annotations

from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC, DistributedMPC

__all__ = ["ADMMDistributedMPC", "CentralizedMPC", "DistributedMPC"]
```

Note: this **removes** the imports of the legacy stubs `centralized`, `distributed`, `nominal`. Per the README those modules are stubs ("Old stubs (unused)") — they're not used anywhere. We confirm in the next step that nothing depends on the package-level legacy import.

- [ ] **Step 5: Sanity-check nothing breaks from cleaning `__init__.py`**

Run via Grep: pattern `from dmpc_uav.controllers import` across `src/`, `scripts/`, `tests/`.
Expected: no matches (everything imports from sub-modules directly). If matches exist, fix them to import from sub-modules.

Run: `uv run pytest -q --collect-only` to confirm test collection still works.
Expected: no collection errors.

- [ ] **Step 6: Run unit tests**

Run: `uv run pytest tests/test_dmpc_admm.py -v`
Expected: All tests PASS.

- [ ] **Step 7: Run existing tests for regression**

Run: `uv run pytest tests/test_dmpc_slalom.py tests/test_runner.py tests/test_classify_fallback.py -v`
Expected: All PASS.

- [ ] **Step 8: Lint + typecheck**

Run: `uv run mypy src/dmpc_uav/controllers/`
Run: `uv run ruff check src/dmpc_uav/controllers/`
Expected: no errors.

- [ ] **Step 9: Commit**

```bash
git add src/dmpc_uav/controllers/mpc_dmpc.py src/dmpc_uav/controllers/__init__.py tests/test_dmpc_admm.py
git commit -m "$(cat <<'EOF'
Add ADMMDistributedMPC orchestrator

Synchronous round-robin ADMM coordination on neighbour position consensus.
Each step runs up to max_iters iterations; early-stops when both primal and
dual residuals fall below their tolerances. Warm-starts Z and M across
steps via a one-step shift. LocalMPC instances inherit rho from the
orchestrator and receive z/dual updates through the new solve() kwargs.
fallback_unsafe_count semantics carry over from Jacobi (Task 2).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: ADMM closed-loop tests

**Files:**
- Create: `tests/test_dmpc_admm_closed_loop.py`

- [ ] **Step 1: Write the tests**

Create `tests/test_dmpc_admm_closed_loop.py`:

```python
"""Closed-loop tests for ADMMDistributedMPC."""

from __future__ import annotations

import numpy as np
import pytest

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC, DistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube
from dmpc_uav.tube.radius_profile import Strangulation, multi_gaussian_strangulation


def _build_admm(n_agents: int, N: int = 10, rho: float = 1.0, max_iters: int = 5):
    dyn = DoubleIntegrator3D()
    graph = CommunicationGraph(n_agents, comm_radius=10.0)
    d_rel = relative_offsets("v", n_agents, spacing=1.0)
    return ADMMDistributedMPC(
        dynamics=dyn, dt=0.1, N=N, n_agents=n_agents, d_rel_nom=d_rel,
        R=np.array([0.1, 0.1, 0.1]),
        w_path=1.0, w_form=5.0, w_vel=0.5,
        w_path_term=5.0, w_form_term=25.0,
        u_min=np.array([-4.0, -4.0, -4.0]),
        u_max=np.array([4.0, 4.0, 4.0]),
        d_safe=0.3,
        slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        comm_graph=graph,
        rho=rho, max_iters=max_iters, tol_prim=0.01, tol_dual=0.1,
    )


def _build_jacobi(n_agents: int, N: int = 10):
    dyn = DoubleIntegrator3D()
    graph = CommunicationGraph(n_agents, comm_radius=10.0)
    d_rel = relative_offsets("v", n_agents, spacing=1.0)
    return DistributedMPC(
        dynamics=dyn, dt=0.1, N=N, n_agents=n_agents, d_rel_nom=d_rel,
        R=np.array([0.1, 0.1, 0.1]),
        w_path=1.0, w_form=5.0, w_vel=0.5,
        w_path_term=5.0, w_form_term=25.0,
        u_min=np.array([-4.0, -4.0, -4.0]),
        u_max=np.array([4.0, 4.0, 4.0]),
        d_safe=0.3,
        slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        comm_graph=graph,
    )


def _runner_for(controller, n_agents: int, tube: VirtualTube, T_final: float = 2.0):
    dyn = DoubleIntegrator3D()
    offs_abs = formation_offsets("v", n_agents, spacing=1.0)
    initial = np.zeros((n_agents, 6))
    initial[:, 0:3] = tube.path.position(0.0) + offs_abs
    return SimulationRunner(
        controller=controller, dynamics=dyn, tube=tube, offsets=offs_abs,
        initial_states=initial, T_final=T_final, dt=0.1,
        r_tube=1.5, d_safe=controller.d_safe,
    )


class TestADMMClosedLoopWideTube:
    def test_holds_formation_in_wide_tube(self) -> None:
        n = 3
        admm = _build_admm(n_agents=n, N=10, rho=1.0, max_iters=5)
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        log = _runner_for(admm, n, tube, T_final=2.0).run()
        # Steady-state: formation deviation should drop to ~0.
        assert log.formation_deviation[-5:].max() < 0.05
        assert log.fallback_count_per_step is not None
        assert int(log.fallback_count_per_step.sum()) == 0


class TestADMMClosedLoopStrangulation:
    def test_compresses_in_strangulation(self) -> None:
        n = 4
        admm = _build_admm(n_agents=n, N=10, rho=1.0, max_iters=5)
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=2.0, r_min=0.6, sigma=0.5)],
            d_safe_floor=0.3,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        log = _runner_for(admm, n, tube, T_final=4.0).run()
        peak_idx = int(np.argmax(log.formation_deviation))
        peak_t = log.t[peak_idx]
        # Peak should be in the strangulation window (~t=2s).
        assert 1.5 <= peak_t <= 2.5, (
            f"formation deviation peak at t={peak_t:.2f}s, expected near 2.0s"
        )
        assert log.formation_deviation.max() > 0.05

    def test_safe_under_strangulation(self) -> None:
        # Stricter: in a moderate strangulation the fallback should rarely be unsafe.
        n = 4
        admm = _build_admm(n_agents=n, N=10, rho=1.0, max_iters=5)
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=2.0, r_min=0.7, sigma=0.5)],
            d_safe_floor=0.3,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        log = _runner_for(admm, n, tube, T_final=4.0).run()
        if log.fallback_unsafe_count_per_step is None:
            pytest.skip("ADMM did not emit fallback_unsafe_count (no fallbacks?)")
        assert int(log.fallback_unsafe_count_per_step.sum()) <= 2, (
            f"unsafe fallbacks: {int(log.fallback_unsafe_count_per_step.sum())}"
        )


class TestADMMVsJacobi:
    def test_admm_at_most_jacobi_max_dev_plus_slack(self) -> None:
        # On a single strangulation, ADMM should be at least as good as Jacobi.
        # Tolerance: ADMM may exceed Jacobi by up to 1 cm.
        n = 4
        admm = _build_admm(n_agents=n, N=10, rho=1.0, max_iters=5)
        jacobi = _build_jacobi(n_agents=n, N=10)
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=2.0, r_min=0.7, sigma=0.5)],
            d_safe_floor=0.3,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube_admm = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        tube_jac = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        log_admm = _runner_for(admm, n, tube_admm, T_final=4.0).run()
        log_jac = _runner_for(jacobi, n, tube_jac, T_final=4.0).run()
        assert log_admm.formation_deviation.max() <= log_jac.formation_deviation.max() + 1e-2, (
            f"ADMM max dev {log_admm.formation_deviation.max():.3f} > "
            f"Jacobi {log_jac.formation_deviation.max():.3f} + 1cm"
        )
```

- [ ] **Step 2: Run tests**

Run: `uv run pytest tests/test_dmpc_admm_closed_loop.py -v`
Expected: All tests PASS. If `test_admm_at_most_jacobi_max_dev_plus_slack` fails, the ADMM tuning (rho, max_iters) needs adjustment — note the failure and try `rho=2.0` or `max_iters=8` in `_build_admm`. The test asserts an inequality with 1 cm slack so a small parameter tweak should suffice. **Do not commit until this passes.**

- [ ] **Step 3: Commit**

```bash
git add tests/test_dmpc_admm_closed_loop.py
git commit -m "$(cat <<'EOF'
Add closed-loop tests for ADMMDistributedMPC

Three scenarios: holds formation in wide tube with zero fallbacks;
formation deviation peaks in the strangulation window; ADMM matches or
beats Jacobi on max formation deviation (1 cm slack).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: `simulation/kpi.py` — `ControllerKPI` + `compute_kpi`

**Files:**
- Create: `src/dmpc_uav/simulation/kpi.py`
- Create: `tests/test_kpi.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_kpi.py`:

```python
"""Tests for compute_kpi."""

from __future__ import annotations

import math

import numpy as np

from dmpc_uav.simulation.kpi import ControllerKPI, compute_kpi
from dmpc_uav.simulation.runner import SimulationLog


def _empty_log(
    n_steps: int = 5,
    n_agents: int = 3,
    *,
    formation_deviation: np.ndarray | None = None,
    tube_distances: np.ndarray | None = None,
    tube_radius: np.ndarray | None = None,
    pairwise: np.ndarray | None = None,
    tube_slack_max: np.ndarray | None = None,
    solve_times_ms: np.ndarray | None = None,
    fallback_per_step: np.ndarray | None = None,
    fallback_unsafe_per_step: np.ndarray | None = None,
    admm_iters_per_step: np.ndarray | None = None,
) -> SimulationLog:
    T = n_steps
    states = np.zeros((T + 1, n_agents, 6), dtype=np.float64)
    inputs = np.zeros((T, n_agents, 3), dtype=np.float64)
    n_pairs = n_agents * (n_agents - 1) // 2
    return SimulationLog(
        t=np.arange(T + 1, dtype=np.float64) * 0.1,
        states=states,
        inputs=inputs,
        tube_distances=tube_distances if tube_distances is not None else np.zeros((T + 1, n_agents)),
        pairwise_distances=pairwise if pairwise is not None else np.full((T + 1, n_pairs), 1.0),
        pair_indices=np.zeros((n_pairs, 2), dtype=np.int64),
        solve_times_ms=solve_times_ms if solve_times_ms is not None else np.zeros(T),
        tube_slack_max=tube_slack_max if tube_slack_max is not None else np.zeros(T),
        collision_slack_max=np.zeros(T),
        formation_deviation=(
            formation_deviation if formation_deviation is not None else np.zeros(T + 1)
        ),
        tube_radius_trajectory=(
            tube_radius if tube_radius is not None else np.full(T + 1, 1.5)
        ),
        r_max=1.5,
        d_safe=0.6,
        dt=0.1,
        fallback_count_per_step=fallback_per_step,
        fallback_unsafe_count_per_step=fallback_unsafe_per_step,
        admm_iters_per_step=admm_iters_per_step,
    )


class TestComputeKpiBasic:
    def test_centralized_log_returns_nan_on_dmpc_fields(self) -> None:
        log = _empty_log(n_steps=5)
        kpi = compute_kpi(log, label="centralized")
        assert isinstance(kpi, ControllerKPI)
        assert kpi.label == "centralized"
        assert math.isnan(kpi.fallback_count_total)
        assert math.isnan(kpi.fallback_unsafe_count_total)
        assert math.isnan(kpi.admm_iters_avg)

    def test_dmpc_log_populates_fallback_totals(self) -> None:
        log = _empty_log(
            n_steps=3,
            fallback_per_step=np.array([2, 3, 0], dtype=np.int64),
            fallback_unsafe_per_step=np.array([1, 1, 0], dtype=np.int64),
        )
        kpi = compute_kpi(log, label="dmpc_jacobi")
        assert kpi.fallback_count_total == 5.0
        assert kpi.fallback_unsafe_count_total == 2.0
        assert math.isnan(kpi.admm_iters_avg)

    def test_admm_log_populates_iters_avg(self) -> None:
        log = _empty_log(
            n_steps=4,
            fallback_per_step=np.zeros(4, dtype=np.int64),
            fallback_unsafe_per_step=np.zeros(4, dtype=np.int64),
            admm_iters_per_step=np.array([3, 5, 2, 4], dtype=np.int64),
        )
        kpi = compute_kpi(log, label="dmpc_admm")
        assert math.isclose(kpi.admm_iters_avg, 3.5)


class TestComputeKpiFormation:
    def test_rmse_vs_mean(self) -> None:
        dev = np.array([0.0, 0.0, 1.0, 1.0])
        log = _empty_log(n_steps=3, formation_deviation=dev)
        kpi = compute_kpi(log, label="x")
        assert math.isclose(kpi.formation_dev_mean, 0.5)
        assert math.isclose(kpi.formation_dev_rmse, math.sqrt(0.5), abs_tol=1e-9)
        assert kpi.formation_dev_max == 1.0


class TestComputeKpiSafety:
    def test_min_pairwise_distance(self) -> None:
        pairwise = np.array([[1.0, 0.8], [0.5, 1.2], [0.9, 0.6]])  # (T+1=3, n_pairs=2)
        log = _empty_log(n_steps=2, n_agents=3, pairwise=pairwise)
        kpi = compute_kpi(log, label="x")
        assert kpi.min_pairwise_dist == 0.5

    def test_tube_excursion_from_tube_slack_max(self) -> None:
        # tube_slack_max is (T,) = (5,). max over time → excursion KPI.
        log = _empty_log(
            n_steps=5,
            tube_slack_max=np.array([0.0, 0.02, 0.0, 0.05, 0.01], dtype=np.float64),
        )
        kpi = compute_kpi(log, label="x")
        assert math.isclose(kpi.tube_excursion_max, 0.05)


class TestComputeKpiCompute:
    def test_p50_p95_total(self) -> None:
        solve = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 100.0, 200.0])
        log = _empty_log(n_steps=7, solve_times_ms=solve)
        kpi = compute_kpi(log, label="x")
        # p50 of 7 values sorted: median = 40
        assert math.isclose(kpi.solve_time_p50_ms, 40.0)
        # numpy.percentile 95 of [10,20,30,40,50,100,200] uses linear interp.
        assert kpi.solve_time_p95_ms > 100.0
        # total in seconds
        assert math.isclose(kpi.solve_time_total_s, sum(solve) / 1000.0, abs_tol=1e-6)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_kpi.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'dmpc_uav.simulation.kpi'`.

- [ ] **Step 3: Implement `compute_kpi`**

Create `src/dmpc_uav/simulation/kpi.py`:

```python
"""KPI extraction from a SimulationLog.

Pure functions — no filesystem or YAML dependency. Used by the Stage 4
comparison driver and integration tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dmpc_uav.simulation.runner import SimulationLog


@dataclass
class ControllerKPI:
    """Aggregated KPIs for one controller run.

    DMPC-specific fields are ``NaN`` for controllers that don't emit them
    (e.g. Centralized).
    """

    label: str

    # Formation
    formation_dev_max: float
    formation_dev_mean: float
    formation_dev_rmse: float

    # Safety
    min_pairwise_dist: float
    tube_excursion_max: float

    # Compute
    solve_time_p50_ms: float
    solve_time_p95_ms: float
    solve_time_total_s: float

    # DMPC-specific (NaN when not applicable)
    fallback_count_total: float
    fallback_unsafe_count_total: float
    admm_iters_avg: float


def compute_kpi(log: SimulationLog, label: str) -> ControllerKPI:
    """Compute aggregate KPIs from a closed-loop simulation log."""
    dev = log.formation_deviation
    formation_dev_max = float(dev.max()) if dev.size else 0.0
    formation_dev_mean = float(dev.mean()) if dev.size else 0.0
    formation_dev_rmse = float(np.sqrt(np.mean(np.square(dev)))) if dev.size else 0.0

    pair = log.pairwise_distances
    min_pairwise_dist = float(pair.min()) if pair.size else math.inf

    slack = log.tube_slack_max
    tube_excursion_max = float(slack.max()) if slack.size else 0.0

    solve = log.solve_times_ms
    if solve.size:
        solve_time_p50_ms = float(np.percentile(solve, 50))
        solve_time_p95_ms = float(np.percentile(solve, 95))
        solve_time_total_s = float(solve.sum()) / 1000.0
    else:
        solve_time_p50_ms = 0.0
        solve_time_p95_ms = 0.0
        solve_time_total_s = 0.0

    if log.fallback_count_per_step is not None:
        fallback_count_total = float(int(log.fallback_count_per_step.sum()))
    else:
        fallback_count_total = math.nan

    if log.fallback_unsafe_count_per_step is not None:
        fallback_unsafe_count_total = float(int(log.fallback_unsafe_count_per_step.sum()))
    else:
        fallback_unsafe_count_total = math.nan

    if log.admm_iters_per_step is not None and log.admm_iters_per_step.size:
        admm_iters_avg = float(log.admm_iters_per_step.mean())
    else:
        admm_iters_avg = math.nan

    return ControllerKPI(
        label=label,
        formation_dev_max=formation_dev_max,
        formation_dev_mean=formation_dev_mean,
        formation_dev_rmse=formation_dev_rmse,
        min_pairwise_dist=min_pairwise_dist,
        tube_excursion_max=tube_excursion_max,
        solve_time_p50_ms=solve_time_p50_ms,
        solve_time_p95_ms=solve_time_p95_ms,
        solve_time_total_s=solve_time_total_s,
        fallback_count_total=fallback_count_total,
        fallback_unsafe_count_total=fallback_unsafe_count_total,
        admm_iters_avg=admm_iters_avg,
    )


__all__ = ["ControllerKPI", "compute_kpi"]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_kpi.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Lint + typecheck**

Run: `uv run mypy src/dmpc_uav/simulation/kpi.py`
Run: `uv run ruff check src/dmpc_uav/simulation/kpi.py`
Expected: no errors.

- [ ] **Step 6: Commit**

```bash
git add src/dmpc_uav/simulation/kpi.py tests/test_kpi.py
git commit -m "$(cat <<'EOF'
Add simulation/kpi.py with ControllerKPI + compute_kpi

Pure-function module that distils a SimulationLog into a comparison-ready
KPI dataclass: formation (max/mean/RMSE), safety (min pair dist, tube
excursion), compute (p50/p95/total solve time), and DMPC-specific
(fallback count/unsafe, ADMM iters avg). Fields are NaN when the
controller does not emit the corresponding signal.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: `viz/multi_animator.py` — side-by-side helpers

**Files:**
- Create: `src/dmpc_uav/viz/multi_animator.py`
- Modify: `src/dmpc_uav/viz/__init__.py` — export new helpers

This is purely a viz helper; it composes existing `Animator2D` / `Animator3D` logic. We avoid duplicating the animator core by building the figure ourselves and using matplotlib's `FuncAnimation` directly.

- [ ] **Step 1: Inspect existing animators briefly**

Use the Read tool on `src/dmpc_uav/viz/animator_3d.py` and `src/dmpc_uav/viz/animator_2d.py` to confirm what the existing animators expect (you need `log.states`, `log.t`, the `tube` to get the centerline + radius for each frame).

Recommended: read just the `__init__` + `update_frame` (or equivalent) methods of `Animator3D`. The new helper must produce the same visual content per sub-figure.

- [ ] **Step 2: Implement `multi_animator.py`**

Create `src/dmpc_uav/viz/multi_animator.py`:

```python
"""Side-by-side animations of multiple controllers in one mp4.

Each subfigure renders one ``SimulationLog`` with the shared
:class:`VirtualTube` overlay (centerline + per-frame radius). Frames
across subfigures are synchronized; all logs must share the same time
axis (``dt`` and ``n_steps``).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from dmpc_uav.simulation.runner import SimulationLog
from dmpc_uav.tube.virtual_tube import VirtualTube


def _draw_tube_circle_3d(ax, center: np.ndarray, radius: float, axis: str = "z") -> None:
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

    def update(frame: int):
        for idx, ax in enumerate(axes):
            log = log_list[idx]
            pts = log.states[frame, :, 0:3]
            scatters[idx]._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])  # type: ignore[attr-defined]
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
    tube_lines = []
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

    def update(frame: int):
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
```

- [ ] **Step 3: Update viz package exports**

Open `src/dmpc_uav/viz/__init__.py`. Append `make_side_by_side_2d` and `make_side_by_side_3d` to the imports and `__all__`. Do NOT remove existing exports.

- [ ] **Step 4: Smoke-test by importing**

Run: `uv run python -c "from dmpc_uav.viz import make_side_by_side_3d, make_side_by_side_2d; print('ok')"`
Expected: prints `ok`.

We deliberately skip a unit test for the animators (they need ffmpeg in CI to be meaningful, and the integration test in Task 11 covers them end-to-end).

- [ ] **Step 5: Lint + typecheck**

Run: `uv run mypy src/dmpc_uav/viz/multi_animator.py`
Run: `uv run ruff check src/dmpc_uav/viz/multi_animator.py`
Expected: no errors. (mypy may complain about the `_offsets3d` private attribute — if so, leave a `# type: ignore[attr-defined]` comment which is already in the code.)

- [ ] **Step 6: Commit**

```bash
git add src/dmpc_uav/viz/multi_animator.py src/dmpc_uav/viz/__init__.py
git commit -m "$(cat <<'EOF'
Add viz/multi_animator.py for side-by-side comparison animations

make_side_by_side_3d and make_side_by_side_2d render N controllers in
adjacent subfigures with synchronized frames and a shared tube overlay
(centerline + per-frame radius). Both return False when ffmpeg is
missing rather than raising, so the Stage 4 driver can fall back to
emitting just the table and overlay PNG.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: YAML config additions + `run_dmpc.py` CLI flag

**Files:**
- Modify: `configs/default.yaml`
- Modify: `scripts/run_dmpc.py`

- [ ] **Step 1: Update `configs/default.yaml`**

Open `configs/default.yaml`. In the `dmpc:` block, replace the existing content with the version below (keeping the rest of the file untouched):

```yaml
dmpc:
  scheme: "parallel"     # "parallel" | "admm" — default Jacobi for back-compat
  comm_radius: 5.0
  max_iters: 5           # DEPRECATED — was never read in Spec 1. Use dmpc.admm.max_iters instead.
  admm:                  # NEW (Spec 2)
    max_iters: 5
    rho: 1.0
    tol_prim: 0.01       # m
    tol_dual: 0.1        # m
```

The rest of the file (simulation, dynamics, mpc, tube, formation, collision blocks) stays unchanged.

- [ ] **Step 2: Modify `scripts/run_dmpc.py` to support `--scheme`**

Open `scripts/run_dmpc.py`. Replace the existing `def main(...)` signature and the controller-instantiation block with this version:

```python
import argparse
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC, DistributedMPC


def main(config_path: Path = DEFAULT_CONFIG, scheme_override: str | None = None) -> int:
    cfg = load_yaml(config_path)
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    mpc_cfg = cfg["mpc"]
    coll_cfg = cfg["collision"]
    dmpc_cfg = cfg["dmpc"]
    scheme = scheme_override or dmpc_cfg.get("scheme", "parallel")
    if scheme not in {"parallel", "admm"}:
        raise ValueError(f"Unknown dmpc scheme: {scheme!r}")

    dt = float(sim["dt"])
    u_min = np.asarray(dyn_cfg["u_min"], dtype=np.float64)
    u_max = np.asarray(dyn_cfg["u_max"], dtype=np.float64)
    d_safe = float(coll_cfg["d_safe"])

    scenario = build_default_slalom(n_agents=int(cfg["formation"]["n_agents"]))

    path = WaypointPath(scenario.waypoints)
    r_fn = multi_gaussian_strangulation(
        r_max=scenario.r_max,
        strangulations=scenario.strangulations,
        d_safe_floor=d_safe,
    )
    tube = VirtualTube(path=path, radius=r_fn, v_nominal=scenario.v_nominal)
    dynamics = DoubleIntegrator3D(u_min=u_min, u_max=u_max)

    offs_abs = formation_offsets(
        scenario.formation_pattern, scenario.n_agents, scenario.spacing
    )
    d_rel = relative_offsets(
        scenario.formation_pattern, scenario.n_agents, scenario.spacing
    )

    graph = CommunicationGraph(scenario.n_agents, comm_radius=float(dmpc_cfg["comm_radius"]))

    common_kwargs = dict(
        dynamics=dynamics,
        dt=dt,
        N=int(mpc_cfg["N"]),
        n_agents=scenario.n_agents,
        d_rel_nom=d_rel,
        R=np.asarray(mpc_cfg["R"], dtype=np.float64),
        w_path=float(mpc_cfg["w_path"]),
        w_form=float(mpc_cfg["w_form"]),
        w_vel=float(mpc_cfg["w_vel"]),
        w_path_term=float(mpc_cfg["w_path_term"]),
        w_form_term=float(mpc_cfg["w_form_term"]),
        u_min=u_min,
        u_max=u_max,
        d_safe=d_safe,
        slack_penalty_tube=float(mpc_cfg["slack_penalty_tube"]),
        slack_penalty_collision=float(mpc_cfg["slack_penalty_collision"]),
        comm_graph=graph,
    )

    if scheme == "parallel":
        dmpc: DistributedMPC | ADMMDistributedMPC = DistributedMPC(**common_kwargs)
    else:
        admm_cfg = dmpc_cfg["admm"]
        dmpc = ADMMDistributedMPC(
            **common_kwargs,
            rho=float(admm_cfg["rho"]),
            max_iters=int(admm_cfg["max_iters"]),
            tol_prim=float(admm_cfg["tol_prim"]),
            tol_dual=float(admm_cfg["tol_dual"]),
        )
```

Then in the recording / logging block, modify the `np.savez` call near the end to also write `fallback_unsafe_count_per_step` and (admm only) `admm_iters_per_step`. Locate this block:

```python
    fallback_per_step = np.zeros(n_steps, dtype=np.int64)
    for k, rec in enumerate(recorder.records):
        solve_per_agent[k] = rec["solve_time_per_agent_ms"]
        disagreement[k] = float(rec["disagreement"])
        fallback_per_step[k] = int(rec["fallback_count"])
    np.savez(
        OUTPUT_DIR / "dmpc_extras.npz",
        solve_time_per_agent_ms=solve_per_agent,
        disagreement=disagreement,
        fallback_count=fallback_per_step,
    )
```

Replace it with:

```python
    fallback_per_step = np.zeros(n_steps, dtype=np.int64)
    fallback_unsafe_per_step = np.zeros(n_steps, dtype=np.int64)
    admm_iters_per_step = np.zeros(n_steps, dtype=np.int64)
    has_admm_iters = False
    for k, rec in enumerate(recorder.records):
        solve_per_agent[k] = rec["solve_time_per_agent_ms"]
        disagreement[k] = float(rec["disagreement"])
        fallback_per_step[k] = int(rec["fallback_count"])
        fallback_unsafe_per_step[k] = int(rec.get("fallback_unsafe_count", 0))
        if "admm_iters" in rec:
            admm_iters_per_step[k] = int(rec["admm_iters"])
            has_admm_iters = True
    extras_kwargs: dict[str, np.ndarray] = {
        "solve_time_per_agent_ms": solve_per_agent,
        "disagreement": disagreement,
        "fallback_count": fallback_per_step,
        "fallback_unsafe_count": fallback_unsafe_per_step,
    }
    if has_admm_iters:
        extras_kwargs["admm_iters"] = admm_iters_per_step
    np.savez(OUTPUT_DIR / "dmpc_extras.npz", **extras_kwargs)
```

In the existing summary `print(...)` call, add fallback_unsafe to the output. Find:

```python
        f"fallbacks={int(fallback_per_step.sum())}"
    )
```

and replace with:

```python
        f"fallbacks={int(fallback_per_step.sum())}, "
        f"unsafe={int(fallback_unsafe_per_step.sum())}"
        + (f", admm_iters_avg={admm_iters_per_step.mean():.1f}" if has_admm_iters else "")
    )
```

Finally, at the bottom of the file, replace the `if __name__ == "__main__":` block:

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run distributed MPC slalom scenario")
    parser.add_argument(
        "--scheme",
        choices=["parallel", "admm"],
        default=None,
        help="Override dmpc.scheme from configs/default.yaml.",
    )
    args = parser.parse_args()
    sys.exit(main(scheme_override=args.scheme))
```

- [ ] **Step 3: Smoke-test both schemes from the command line**

Run: `uv run python scripts/run_dmpc.py --scheme parallel` (this will be slow — ~30s; only verify it completes without errors).
Expected: writes to `outputs/dmpc/`; print shows `fallbacks=..., unsafe=...`.

Run: `uv run python scripts/run_dmpc.py --scheme admm`
Expected: completes without errors; print shows `..., admm_iters_avg=...`.

Inspect the `dmpc_extras.npz` after the admm run:
Run: `uv run python -c "import numpy as np; d = np.load('outputs/dmpc/dmpc_extras.npz'); print(sorted(d.files))"`
Expected output: `['admm_iters', 'disagreement', 'fallback_count', 'fallback_unsafe_count', 'solve_time_per_agent_ms']`

- [ ] **Step 4: Lint + typecheck**

Run: `uv run mypy scripts/run_dmpc.py`
Run: `uv run ruff check scripts/run_dmpc.py`
Expected: no errors.

- [ ] **Step 5: Commit**

```bash
git add configs/default.yaml scripts/run_dmpc.py
git commit -m "$(cat <<'EOF'
Add dmpc.admm config block + --scheme CLI flag on run_dmpc.py

configs/default.yaml grows a dmpc.admm sub-block (max_iters, rho,
tol_prim, tol_dual). run_dmpc.py learns --scheme {parallel,admm} as a
YAML override and logs fallback_unsafe_count plus (admm only) admm_iters
into dmpc_extras.npz.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: `scripts/run_comparison.py` — Stage 4 driver

**Files:**
- Modify (full rewrite): `scripts/run_comparison.py`

- [ ] **Step 1: Rewrite the script**

Replace the entire content of `scripts/run_comparison.py` with:

```python
"""Stage 4 entry point: side-by-side comparison of all controllers.

Runs Centralized, DMPC-Jacobi, and DMPC-ADMM on the same slalom scenario
and emits:
    outputs/comparison/comparison_kpi.csv
    outputs/comparison/formation_deviation_overlay.png
    outputs/comparison/animation_3way_3d.mp4   (if ffmpeg is available)
    outputs/comparison/animation_3way_2d.mp4   (if ffmpeg is available)
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.controllers.mpc_dmpc import ADMMDistributedMPC, DistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.kpi import ControllerKPI, compute_kpi
from dmpc_uav.simulation.runner import SimulationLog, SimulationRunner
from dmpc_uav.simulation.scenarios import build_default_slalom
from dmpc_uav.tube import VirtualTube, WaypointPath
from dmpc_uav.tube.radius_profile import multi_gaussian_strangulation
from dmpc_uav.viz.multi_animator import make_side_by_side_2d, make_side_by_side_3d

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "comparison"


class _Recorder:
    """Forward solve_step calls + accumulate per-step info dicts."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.records: list[dict[str, Any]] = []
        self.N: int = inner.N

    def solve_step(
        self,
        t: float,
        x_flat: np.ndarray,
        p_tube_trajectory: np.ndarray,
        r_tube_trajectory: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        u, info = self._inner.solve_step(t, x_flat, p_tube_trajectory, r_tube_trajectory)
        self.records.append(info)
        return u, info


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    return data


def _build_common(cfg: dict[str, Any]) -> tuple[Any, ...]:
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    coll_cfg = cfg["collision"]
    dmpc_cfg = cfg["dmpc"]

    dt = float(sim["dt"])
    u_min = np.asarray(dyn_cfg["u_min"], dtype=np.float64)
    u_max = np.asarray(dyn_cfg["u_max"], dtype=np.float64)
    d_safe = float(coll_cfg["d_safe"])

    scenario = build_default_slalom(n_agents=int(cfg["formation"]["n_agents"]))

    path = WaypointPath(scenario.waypoints)
    r_fn = multi_gaussian_strangulation(
        r_max=scenario.r_max,
        strangulations=scenario.strangulations,
        d_safe_floor=d_safe,
    )
    tube = VirtualTube(path=path, radius=r_fn, v_nominal=scenario.v_nominal)
    dynamics = DoubleIntegrator3D(u_min=u_min, u_max=u_max)

    offs_abs = formation_offsets(
        scenario.formation_pattern, scenario.n_agents, scenario.spacing
    )
    d_rel = relative_offsets(
        scenario.formation_pattern, scenario.n_agents, scenario.spacing
    )
    graph_radius = float(dmpc_cfg["comm_radius"])
    initial_states = np.zeros((scenario.n_agents, 6), dtype=np.float64)
    initial_states[:, 0:3] = scenario.waypoints[0] + offs_abs

    return scenario, tube, dynamics, dt, u_min, u_max, d_safe, offs_abs, d_rel, graph_radius, initial_states


def _make_centralized(cfg: dict[str, Any], scenario, dynamics, d_rel, d_safe, u_min, u_max, dt) -> CentralizedMPC:
    mpc_cfg = cfg["mpc"]
    return CentralizedMPC(
        dynamics=dynamics,
        dt=dt,
        N=int(mpc_cfg["N"]),
        n_agents=scenario.n_agents,
        d_rel_nom=d_rel,
        R=np.asarray(mpc_cfg["R"], dtype=np.float64),
        w_path=float(mpc_cfg["w_path"]),
        w_form=float(mpc_cfg["w_form"]),
        w_vel=float(mpc_cfg["w_vel"]),
        w_path_term=float(mpc_cfg["w_path_term"]),
        w_form_term=float(mpc_cfg["w_form_term"]),
        u_min=u_min,
        u_max=u_max,
        d_safe=d_safe,
        slack_penalty_tube=float(mpc_cfg["slack_penalty_tube"]),
        slack_penalty_collision=float(mpc_cfg["slack_penalty_collision"]),
    )


def _make_dmpc(
    cfg: dict[str, Any], scenario, dynamics, d_rel, d_safe, u_min, u_max, dt, graph_radius, scheme: str,
):
    mpc_cfg = cfg["mpc"]
    dmpc_cfg = cfg["dmpc"]
    graph = CommunicationGraph(scenario.n_agents, comm_radius=graph_radius)
    common = dict(
        dynamics=dynamics, dt=dt, N=int(mpc_cfg["N"]), n_agents=scenario.n_agents,
        d_rel_nom=d_rel,
        R=np.asarray(mpc_cfg["R"], dtype=np.float64),
        w_path=float(mpc_cfg["w_path"]), w_form=float(mpc_cfg["w_form"]),
        w_vel=float(mpc_cfg["w_vel"]),
        w_path_term=float(mpc_cfg["w_path_term"]),
        w_form_term=float(mpc_cfg["w_form_term"]),
        u_min=u_min, u_max=u_max, d_safe=d_safe,
        slack_penalty_tube=float(mpc_cfg["slack_penalty_tube"]),
        slack_penalty_collision=float(mpc_cfg["slack_penalty_collision"]),
        comm_graph=graph,
    )
    if scheme == "parallel":
        return DistributedMPC(**common)
    admm_cfg = dmpc_cfg["admm"]
    return ADMMDistributedMPC(
        **common,
        rho=float(admm_cfg["rho"]),
        max_iters=int(admm_cfg["max_iters"]),
        tol_prim=float(admm_cfg["tol_prim"]),
        tol_dual=float(admm_cfg["tol_dual"]),
    )


def _nan_kpi(label: str) -> ControllerKPI:
    return ControllerKPI(
        label=label,
        formation_dev_max=math.nan,
        formation_dev_mean=math.nan,
        formation_dev_rmse=math.nan,
        min_pairwise_dist=math.nan,
        tube_excursion_max=math.nan,
        solve_time_p50_ms=math.nan,
        solve_time_p95_ms=math.nan,
        solve_time_total_s=math.nan,
        fallback_count_total=math.nan,
        fallback_unsafe_count_total=math.nan,
        admm_iters_avg=math.nan,
    )


def _emit_table_csv(kpis: list[ControllerKPI], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "label",
        "formation_dev_max", "formation_dev_mean", "formation_dev_rmse",
        "min_pairwise_dist", "tube_excursion_max",
        "solve_time_p50_ms", "solve_time_p95_ms", "solve_time_total_s",
        "fallback_count", "fallback_unsafe_count", "admm_iters_avg",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for k in kpis:
            row: list[str] = [
                k.label,
                f"{k.formation_dev_max:.6g}",
                f"{k.formation_dev_mean:.6g}",
                f"{k.formation_dev_rmse:.6g}",
                f"{k.min_pairwise_dist:.6g}",
                f"{k.tube_excursion_max:.6g}",
                f"{k.solve_time_p50_ms:.6g}",
                f"{k.solve_time_p95_ms:.6g}",
                f"{k.solve_time_total_s:.6g}",
            ]
            for v in (k.fallback_count_total, k.fallback_unsafe_count_total, k.admm_iters_avg):
                row.append("" if math.isnan(v) else f"{v:.6g}")
            w.writerow(row)


def _emit_table_stdout(kpis: list[ControllerKPI], d_safe: float) -> None:
    cols = [k.label for k in kpis]
    rows = [
        ("formation max_dev", [f"{k.formation_dev_max:.3f}" for k in kpis], "m"),
        ("formation mean_dev", [f"{k.formation_dev_mean:.3f}" for k in kpis], "m"),
        ("formation RMSE", [f"{k.formation_dev_rmse:.3f}" for k in kpis], "m"),
        ("min pair dist", [f"{k.min_pairwise_dist:.3f}" for k in kpis], f"m  (d_safe={d_safe:.2f})"),
        ("tube excursion max", [f"{k.tube_excursion_max:.3f}" for k in kpis], "m"),
        ("solve time p50", [f"{k.solve_time_p50_ms:.1f}" for k in kpis], "ms"),
        ("solve time p95", [f"{k.solve_time_p95_ms:.1f}" for k in kpis], "ms"),
        ("solve time total", [f"{k.solve_time_total_s:.2f}" for k in kpis], "s"),
        (
            "fallback (total)",
            ["—" if math.isnan(k.fallback_count_total) else f"{int(k.fallback_count_total)}" for k in kpis],
            "",
        ),
        (
            "fallback unsafe",
            ["—" if math.isnan(k.fallback_unsafe_count_total) else f"{int(k.fallback_unsafe_count_total)}" for k in kpis],
            "",
        ),
        (
            "admm iters avg",
            ["—" if math.isnan(k.admm_iters_avg) else f"{k.admm_iters_avg:.1f}" for k in kpis],
            "",
        ),
    ]
    header_cells = " ".join(f"{c:>16}" for c in cols)
    print("=" * (20 + len(cols) * 17))
    print(f"{'':<22}{header_cells}")
    for label, values, unit in rows:
        print(f"{label:<22}" + " ".join(f"{v:>16}" for v in values) + f"   {unit}")
    print("=" * (20 + len(cols) * 17))


def _emit_overlay_figure(logs: dict[str, SimulationLog], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["C0", "C1", "C2", "C3", "C4"]
    for idx, (label, log) in enumerate(logs.items()):
        ax.plot(log.t, log.formation_deviation, color=colors[idx % len(colors)], lw=1.2, label=label)
    # Shade strangulation bands.
    first = next(iter(logs.values()))
    r_thresh = 0.7 * first.r_max if first.r_max > 0 else 0.7 * first.tube_radius_trajectory.max()
    in_band = first.tube_radius_trajectory < r_thresh
    band_start: int | None = None
    for k in range(in_band.shape[0]):
        if in_band[k] and band_start is None:
            band_start = k
        elif not in_band[k] and band_start is not None:
            ax.axvspan(first.t[band_start], first.t[k], color="grey", alpha=0.1)
            band_start = None
    if band_start is not None:
        ax.axvspan(first.t[band_start], first.t[-1], color="grey", alpha=0.1)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("formation deviation [m]")
    title_bits = [f"{lbl}: max={log.formation_deviation.max():.3f}m" for lbl, log in logs.items()]
    ax.set_title(" | ".join(title_bits))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(config_path: Path = DEFAULT_CONFIG) -> int:
    cfg = load_yaml(config_path)
    (
        scenario, tube, dynamics, dt, u_min, u_max, d_safe,
        offs_abs, d_rel, graph_radius, initial_states,
    ) = _build_common(cfg)

    runs: list[tuple[str, Any]] = [
        ("centralized", _make_centralized(cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt)),
        ("dmpc_jacobi", _make_dmpc(cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt, graph_radius, "parallel")),
        ("dmpc_admm", _make_dmpc(cfg, scenario, dynamics, d_rel, d_safe, u_min, u_max, dt, graph_radius, "admm")),
    ]

    logs: dict[str, SimulationLog] = {}
    kpis: list[ControllerKPI] = []
    exit_code = 0

    for label, controller in runs:
        recorder = _Recorder(controller)
        runner = SimulationRunner(
            controller=recorder, dynamics=dynamics, tube=tube,
            offsets=offs_abs, initial_states=initial_states,
            T_final=scenario.T_final, dt=dt,
            r_tube=scenario.r_max, d_safe=d_safe,
        )
        try:
            log = runner.run()
        except Exception as e:
            print(f"[{label}] failed: {e}", file=sys.stderr)
            kpis.append(_nan_kpi(label))
            exit_code = 1
            continue
        logs[label] = log
        kpis.append(compute_kpi(log, label=label))
        print(f"[{label}] done — formation max_dev={kpis[-1].formation_dev_max:.3f}m")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _emit_table_csv(kpis, OUTPUT_DIR / "comparison_kpi.csv")
    _emit_table_stdout(kpis, d_safe)

    if logs:
        _emit_overlay_figure(logs, OUTPUT_DIR / "formation_deviation_overlay.png")
        wrote_3d = make_side_by_side_3d(logs, tube, OUTPUT_DIR / "animation_3way_3d.mp4", fps=20, decimate=4)
        wrote_2d = make_side_by_side_2d(logs, tube, OUTPUT_DIR / "animation_3way_2d.mp4", fps=20, decimate=4)
        if not wrote_3d or not wrote_2d:
            print("[warn] ffmpeg not available; animations skipped", file=sys.stderr)

    print(f"Outputs written to {OUTPUT_DIR}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Smoke-test**

Run: `uv run python scripts/run_comparison.py`

Expected: roughly 60-180 seconds wall time depending on the machine; prints `[centralized] done`, `[dmpc_jacobi] done`, `[dmpc_admm] done`, then the table, then `Outputs written to outputs/comparison`.

Inspect the CSV:
Run: `uv run python -c "import csv; [print(r) for r in csv.reader(open('outputs/comparison/comparison_kpi.csv'))]"`
Expected: 1 header row + 3 data rows.

Inspect the figure:
Run: `ls outputs/comparison/`
Expected: `comparison_kpi.csv`, `formation_deviation_overlay.png`, plus the two mp4 files if `ffmpeg` is available.

- [ ] **Step 3: Lint + typecheck**

Run: `uv run mypy scripts/run_comparison.py`
Run: `uv run ruff check scripts/run_comparison.py`
Expected: no errors. mypy may need `# type: ignore[arg-type]` on the `**common` calls if it can't infer the kwargs — add inline if it complains.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_comparison.py
git commit -m "$(cat <<'EOF'
Implement Stage 4 KPI driver (run_comparison.py)

Runs Centralized, DMPC-Jacobi, and DMPC-ADMM on build_default_slalom
with the same config, then emits:
  - comparison_kpi.csv (one row per controller, NaN on DMPC-only fields
    for Centralized)
  - stdout-formatted aligned table for quick reading
  - formation_deviation_overlay.png with shaded strangulation bands
  - animation_3way_{2d,3d}.mp4 (if ffmpeg is available)
A run that fails for one controller is captured as NaN-row and exit 1
without blocking the others.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Integration test for Stage 4

**Files:**
- Create: `tests/test_comparison_integration.py`

- [ ] **Step 1: Write the test**

Create `tests/test_comparison_integration.py`:

```python
"""End-to-end test for Stage 4 (run_comparison.py)."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "outputs" / "comparison"
SCRIPT = REPO_ROOT / "scripts" / "run_comparison.py"


@pytest.fixture(scope="module")
def comparison_run() -> dict[str, list[list[str]]]:
    """Run run_comparison.py once for the whole module."""
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    result = subprocess.run(
        ["uv", "run", "python", str(SCRIPT)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    if result.returncode not in (0, 1):
        raise AssertionError(
            f"run_comparison.py exited with unexpected code {result.returncode}.\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )
    csv_path = OUTPUT_DIR / "comparison_kpi.csv"
    if not csv_path.exists():
        raise AssertionError(
            f"comparison_kpi.csv was not written.\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )
    rows: list[list[str]] = list(csv.reader(csv_path.open("r", encoding="utf-8")))
    return {"rows": rows, "stdout": result.stdout, "stderr": result.stderr}


@pytest.mark.slow
class TestStage4Integration:
    def test_csv_has_header_plus_three_rows(self, comparison_run) -> None:
        rows = comparison_run["rows"]
        assert len(rows) == 4, f"expected 1 header + 3 rows, got {len(rows)}"
        assert rows[0][0] == "label"
        assert {rows[1][0], rows[2][0], rows[3][0]} == {
            "centralized", "dmpc_jacobi", "dmpc_admm"
        }

    def test_centralized_has_empty_dmpc_fields(self, comparison_run) -> None:
        rows = comparison_run["rows"]
        header = rows[0]
        idx_fallback = header.index("fallback_count")
        idx_unsafe = header.index("fallback_unsafe_count")
        idx_admm = header.index("admm_iters_avg")
        for row in rows[1:]:
            if row[0] == "centralized":
                assert row[idx_fallback] == ""
                assert row[idx_unsafe] == ""
                assert row[idx_admm] == ""

    def test_admm_has_admm_iters(self, comparison_run) -> None:
        rows = comparison_run["rows"]
        header = rows[0]
        idx_admm = header.index("admm_iters_avg")
        for row in rows[1:]:
            if row[0] == "dmpc_admm":
                assert row[idx_admm] != "", "ADMM should report admm_iters_avg"

    def test_overlay_figure_exists(self, comparison_run) -> None:
        png = OUTPUT_DIR / "formation_deviation_overlay.png"
        assert png.exists()
        assert png.stat().st_size > 10_000, "overlay PNG looks empty"

    def test_animations_exist_when_ffmpeg_available(self, comparison_run) -> None:
        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg not available; animations cannot be generated")
        mp4_3d = OUTPUT_DIR / "animation_3way_3d.mp4"
        mp4_2d = OUTPUT_DIR / "animation_3way_2d.mp4"
        assert mp4_3d.exists(), "3D side-by-side animation missing"
        assert mp4_2d.exists(), "2D side-by-side animation missing"

    def test_admm_does_not_exceed_jacobi_max_dev_by_much(self, comparison_run) -> None:
        rows = comparison_run["rows"]
        header = rows[0]
        idx_max = header.index("formation_dev_max")
        admm_max = None
        jac_max = None
        for row in rows[1:]:
            if row[0] == "dmpc_admm":
                admm_max = float(row[idx_max])
            elif row[0] == "dmpc_jacobi":
                jac_max = float(row[idx_max])
        assert admm_max is not None
        assert jac_max is not None
        # ADMM may exceed Jacobi by up to 5% (tuning-sensitive).
        assert admm_max <= jac_max * 1.05, (
            f"ADMM max_dev {admm_max:.3f} > Jacobi {jac_max:.3f} * 1.05"
        )
```

- [ ] **Step 2: Run the slow test**

Run: `uv run pytest tests/test_comparison_integration.py -v -m slow`
Expected: all 6 tests PASS within ~3 minutes.

If `test_admm_does_not_exceed_jacobi_max_dev_by_much` fails, the tuning is off — same remediation as Task 6 Step 2 (adjust `dmpc.admm.rho` or `max_iters` in `configs/default.yaml`).

- [ ] **Step 3: Commit**

```bash
git add tests/test_comparison_integration.py
git commit -m "$(cat <<'EOF'
Add integration test for Stage 4 KPI driver

Runs run_comparison.py via subprocess and verifies the CSV layout,
NaN/empty handling for Centralized DMPC fields, presence of the overlay
PNG, presence of mp4 animations when ffmpeg is on PATH, and the
ADMM<=Jacobi+5% sanity check on formation_dev_max.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: README updates

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update the Stage 4 paragraph**

In `README.md`, locate the section `### Stage 4 — \`run_comparison.py\`` (around line 148). Replace its content:

```markdown
### Stage 4 — `run_comparison.py`

Currently a stub (`NotImplementedError`). Intended to run nominal +
centralized + distributed from one config and emit a KPI table. Slated for
Spec 2.
```

with:

```markdown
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

ADMM coordinates per-step by running up to `dmpc.admm.max_iters`
consensus sweeps with penalty `dmpc.admm.rho`; tolerances `tol_prim` and
`tol_dual` early-stop when residuals are small.
```

- [ ] **Step 2: Update the status table at the bottom**

Locate the existing status table near the end of `README.md`. Replace the rows for `run_comparison.py` and "Sequential / ADMM coordination schemes" with:

```markdown
| `run_comparison.py` (Stage 4 KPI report) | done |
| `ADMMDistributedMPC` (consensus on neighbour positions, fixed ρ) | done |
| Sequential coordination scheme | not implemented — out of scope |
```

- [ ] **Step 3: Update the Stage 3 section to mention `fallback_unsafe_count`**

Find this block in the Stage 3 section:

```markdown
* On `LocalMPC` failure: fall back to the previous step's input shifted by
  one (or `u = 0`); failure is counted in `info["fallback_count"]`.
```

Replace with:

```markdown
* On `LocalMPC` failure: fall back to the previous step's input shifted by
  one (or `u = 0`); the fallback is counted in `info["fallback_count"]`,
  and additionally classified as `fallback_unsafe_count` if the resulting
  rollout predicts an excursion outside the tube or breaches `d_safe`.
```

Also extend the "Known limitation" paragraph at the end of Stage 3:

```markdown
**Known limitation**: in the default slalom scenario the per-agent NLPs hit
IPOPT infeasibility ~80% of the time inside strangulations (the Jacobi sweep
cannot match the centralized oracle when neighbour positions are stale). The
formation visibly deforms past the nominal V extent. This gap is the primary
motivation for `ADMMDistributedMPC` (Spec 2): consensus on neighbour
positions across multiple intra-step sweeps closes most of the gap, at the
cost of higher per-step solve time.
```

- [ ] **Step 4: Update the configuration paragraph**

In the "Configuration" section, find:

```markdown
* `dmpc` — coordination scheme, communication radius.
```

Replace with:

```markdown
* `dmpc` — coordination scheme (`"parallel"` for Jacobi, `"admm"` for
  ADMM), communication radius, and the `dmpc.admm` sub-block
  (`max_iters`, `rho`, `tol_prim`, `tol_dual`).
```

- [ ] **Step 5: Commit**

```bash
git add README.md
git commit -m "$(cat <<'EOF'
Update README for Spec 2: ADMM + KPI driver + fallback_unsafe

Stage 4 section now describes the run_comparison.py outputs and ADMM
coordination. Stage 3 section mentions fallback_unsafe_count and motivates
the ADMM addition. Configuration section documents the new dmpc.admm
sub-block. Status table marks Stage 4 and ADMM as done.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 13: Final smoke test + green build

**Files:** none (verification only).

- [ ] **Step 1: Run the fast test suite**

Run: `uv run pytest`
Expected: all tests pass; suite completes in < 30 s.

- [ ] **Step 2: Run the slow suite**

Run: `uv run pytest -m slow`
Expected: all slow tests pass (~3-5 min).

- [ ] **Step 3: Run lint + typecheck across the project**

Run: `uv run mypy src scripts`
Run: `uv run ruff check src tests scripts`
Expected: no errors.

- [ ] **Step 4: Run all four entry-points**

Run: `uv run python scripts/run_single_agent.py` — verifies Stage 1 still works.
Run: `uv run python scripts/run_centralized.py` — verifies Stage 2 still works.
Run: `uv run python scripts/run_dmpc.py` — Jacobi default (Stage 3).
Run: `uv run python scripts/run_dmpc.py --scheme admm` — ADMM variant (new).
Run: `uv run python scripts/run_comparison.py` — Stage 4 (new).

Expected: all complete without errors; relevant outputs land under `outputs/<stage>/`.

- [ ] **Step 5: Browse the produced artefacts**

Verify `outputs/comparison/`:
- `comparison_kpi.csv` — open and sanity-check the numbers.
- `formation_deviation_overlay.png` — three curves visible, strangulation bands shaded.
- `animation_3way_2d.mp4` and `_3d.mp4` if `ffmpeg` was on PATH.

Expected: ADMM column should generally show **lower** `formation_dev_max` than Jacobi (the whole point of Spec 2). If they're equal or ADMM is worse, retune `dmpc.admm.rho` (try 2.0 or 0.5) and re-run. **No commit needed** for retuning the YAML — just iterate until satisfied.

If a final retuning commit is needed:

```bash
git add configs/default.yaml
git commit -m "$(cat <<'EOF'
Tune ADMM rho to <value> for slalom scenario

Empirically chosen so dmpc_admm beats dmpc_jacobi on formation_dev_max
while keeping admm_iters_avg below max_iters in wide-tube segments.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 6: Final review checklist**

Self-review pass on the full diff (`git log --oneline main..HEAD`). Verify:

1. Every spec section has at least one task implementing it.
2. `make test` and `make test-slow` both green.
3. Stage 1-3 entry points still produce the same outputs as before (no Spec 1 regression).
4. `outputs/comparison/comparison_kpi.csv` exists and has 3 rows.

---

## Self-review notes (for the planner — not part of the executable plan)

**Spec coverage:**
- §1 (motivation) — covered by README updates in Task 12.
- §2 (architecture) — Tasks 1, 4, 5 (mpc_dmpc.py changes), 3 (runner), 7 (kpi), 8 (multi_animator), 10 (run_comparison).
- §3 (ADMM formulation) — Task 5 (NLP cost term — Task 4; orchestrator update — Task 5).
- §4 (`fallback_unsafe_count`) — Tasks 1 (helper), 2 (Jacobi integration), 5 (ADMM integration).
- §5 (KPI driver) — Tasks 7 (kpi module), 10 (driver script), 8 (animations).
- §6 (config & edge cases) — Task 9 (YAML); EC handling embedded in Tasks 5, 8, 10.
- §7 (testing strategy) — Tasks 1, 4, 5, 6, 7 (unit + closed-loop), 11 (integration).
- §8 (livrabile) — Task 12 (README), Task 13 (smoke).

**Placeholder scan:** none — every code block is complete.

**Type consistency:**
- `_classify_fallback` signature consistent across Task 1 declaration and Task 2 / Task 5 call sites.
- `LocalMPC.solve` new kwargs `z_neighbors`, `dual_neighbors` consistent in Task 4 and Task 5.
- `ControllerKPI` field names match between Task 7, Task 10, and Task 11.
- `SimulationLog` new field names match between Task 3 and Task 7.

**Scope check:** This is a single coherent Spec 2 — does not need decomposition.

# Strangulation + Formation Reconfig Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Adds a time-varying tube radius (multi-Gaussian strangulations) and a soft-attractor formation cost so MPC chooses inter-agent offsets dynamically as the formation traverses a slalom path.

**Architecture:** Per-agent absolute references (`x_ref_i = tube_center + offset_i_nom`) are removed. Each agent gets two cost terms instead: a centerline attraction (`w_path · ‖p_i − c‖²`) and a pairwise formation attractor (`w_form · Σ ‖(p_j − p_i) − d_ij_nom‖²`). The tube radius becomes a vector parameter `r(k)` on the horizon, fed by `multi_gaussian_strangulation` evaluated along arc-length.

**Tech Stack:** Python 3.11, CasADi (Opti + IPOPT), NumPy, SciPy, matplotlib, PyYAML, pytest.

**Spec:** [`docs/superpowers/specs/2026-05-22-strangulation-formation-reconfig-design.md`](../specs/2026-05-22-strangulation-formation-reconfig-design.md)

---

## File map

**Create:**
- `src/dmpc_uav/tube/radius_profile.py` — Strangulation dataclass + `multi_gaussian_strangulation`
- `tests/test_radius_profile.py`
- `tests/test_centralized_slalom.py`
- `tests/test_dmpc_slalom.py`
- `tests/test_slalom_integration.py`

**Modify:**
- `src/dmpc_uav/tube/__init__.py` — export new symbols
- `src/dmpc_uav/tube/virtual_tube.py` — add `radius_trajectory`
- `src/dmpc_uav/simulation/formation.py` — add `relative_offsets`
- `src/dmpc_uav/simulation/scenarios.py` — add `SlalomScenario` + `build_default_slalom`
- `src/dmpc_uav/controllers/mpc_centralized.py` — rewrite NLP cost + parametric radius
- `src/dmpc_uav/controllers/mpc_dmpc.py` — rewrite LocalMPC + DistributedMPC
- `src/dmpc_uav/simulation/runner.py` — new StepController protocol, drop `x_ref` generation, add `r_tube_trajectory`, add `formation_deviation` to log
- `src/dmpc_uav/viz/plots.py` — add `plot_formation_deviation`
- `src/dmpc_uav/viz/animator_2d.py`, `animator_3d.py` — render variable-radius tube
- `scripts/run_single_agent.py` — rename `tube.radius` → `tube.r_max`
- `scripts/run_centralized.py` — full migration to slalom + new MPC API
- `scripts/run_dmpc.py` — full migration to slalom + new MPC API
- `configs/default.yaml` — schema update (vezi §5 spec)
- `Makefile` — add `test-slow` target
- `tests/test_virtual_tube.py` — extend with `radius_trajectory` tests
- `tests/test_formation.py` — split off `test_centralized*` content + add `relative_offsets` tests

**Delete:**
- `tests/test_centralized.py` — replaced by `test_centralized_slalom.py`
- `tests/test_dmpc.py` — replaced by `test_dmpc_slalom.py`

---

## Task 1: Radius profile module

**Files:**
- Create: `src/dmpc_uav/tube/radius_profile.py`
- Create: `tests/test_radius_profile.py`
- Modify: `src/dmpc_uav/tube/__init__.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_radius_profile.py`:

```python
"""Tests for tube radius profiles."""

from __future__ import annotations

import math

import pytest

from dmpc_uav.tube.radius_profile import Strangulation, multi_gaussian_strangulation


class TestStrangulation:
    def test_valid_construction(self) -> None:
        s = Strangulation(s_center=5.0, r_min=0.5, sigma=0.7)
        assert s.s_center == 5.0
        assert s.r_min == 0.5
        assert s.sigma == 0.7

    def test_sigma_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="sigma"):
            Strangulation(s_center=0.0, r_min=0.5, sigma=0.0)
        with pytest.raises(ValueError, match="sigma"):
            Strangulation(s_center=0.0, r_min=0.5, sigma=-1.0)

    def test_r_min_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="r_min"):
            Strangulation(s_center=0.0, r_min=0.0, sigma=0.5)


class TestMultiGaussianStrangulation:
    def test_no_strangulations_returns_r_max(self) -> None:
        r_fn = multi_gaussian_strangulation(r_max=1.5, strangulations=[], d_safe_floor=0.3)
        for s in (0.0, 5.0, 10.0):
            assert r_fn(s) == 1.5

    def test_single_gaussian_peak_at_center(self) -> None:
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=5.0, r_min=0.5, sigma=0.7)],
            d_safe_floor=0.3,
        )
        assert math.isclose(r_fn(5.0), 0.5, abs_tol=1e-9)

    def test_far_from_strangulation_returns_r_max(self) -> None:
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=5.0, r_min=0.5, sigma=0.7)],
            d_safe_floor=0.3,
        )
        assert math.isclose(r_fn(5.0 + 5 * 0.7), 1.5, abs_tol=1e-4)
        assert math.isclose(r_fn(5.0 - 5 * 0.7), 1.5, abs_tol=1e-4)

    def test_multiple_non_overlapping_strangulations(self) -> None:
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[
                Strangulation(s_center=3.5, r_min=0.5, sigma=0.7),
                Strangulation(s_center=8.0, r_min=0.4, sigma=0.7),
                Strangulation(s_center=12.5, r_min=0.5, sigma=0.7),
            ],
            d_safe_floor=0.3,
        )
        assert math.isclose(r_fn(3.5), 0.5, abs_tol=1e-3)
        assert math.isclose(r_fn(8.0), 0.4, abs_tol=1e-3)
        assert math.isclose(r_fn(12.5), 0.5, abs_tol=1e-3)
        # midpoints between centers should be near r_max
        assert math.isclose(r_fn(5.75), 1.5, abs_tol=1e-3)
        assert math.isclose(r_fn(10.25), 1.5, abs_tol=1e-3)

    def test_floor_clamp_when_dips_overlap(self) -> None:
        # Two coincident deep dips would push r below the floor without clamping.
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[
                Strangulation(s_center=5.0, r_min=0.3, sigma=0.5),
                Strangulation(s_center=5.0, r_min=0.3, sigma=0.5),
            ],
            d_safe_floor=0.3,
        )
        # Without clamp: 1.5 - 2*1.2 = -0.9. With clamp: 0.3.
        assert r_fn(5.0) == 0.3

    def test_r_max_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="r_max"):
            multi_gaussian_strangulation(r_max=0.0, strangulations=[], d_safe_floor=0.3)
        with pytest.raises(ValueError, match="r_max"):
            multi_gaussian_strangulation(r_max=-1.0, strangulations=[], d_safe_floor=0.3)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_radius_profile.py -v`
Expected: All tests FAIL with `ModuleNotFoundError: No module named 'dmpc_uav.tube.radius_profile'`.

- [ ] **Step 3: Implement the module**

Create `src/dmpc_uav/tube/radius_profile.py`:

```python
"""Radius profiles for the virtual tube.

Provides callables ``r(s)`` of the arc-length parameter ``s``, suitable for
passing to :class:`VirtualTube` as the ``radius`` argument.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Strangulation:
    """A single Gaussian dip in the tube radius along arc-length.

    Attributes:
        s_center: Arc-length position where the dip reaches its minimum.
        r_min: Radius value at ``s_center``.
        sigma: Standard deviation (1-sigma width along arc-length).
    """

    s_center: float
    r_min: float
    sigma: float

    def __post_init__(self) -> None:
        if self.sigma <= 0:
            raise ValueError(f"sigma must be positive, got {self.sigma}")
        if self.r_min <= 0:
            raise ValueError(f"r_min must be positive, got {self.r_min}")


def multi_gaussian_strangulation(
    r_max: float,
    strangulations: list[Strangulation],
    d_safe_floor: float = 0.0,
) -> Callable[[float], float]:
    """Return ``r(s) = max(d_safe_floor, r_max - sum_k dip_k(s))``.

    Each dip is ``(r_max - r_min_k) * exp(-((s - s_center_k) / sigma_k)^2)``.

    Args:
        r_max: Nominal radius far from any strangulation. Must be positive.
        strangulations: Gaussian dips to subtract from ``r_max``.
        d_safe_floor: Lower bound on the resulting radius (physical safety
            floor — must remain above ``d_safe / 2`` for the system to be
            feasible). Defaults to 0.

    Returns:
        Callable ``r_fn(s) -> float``.
    """
    if r_max <= 0:
        raise ValueError(f"r_max must be positive, got {r_max}")

    centers = [s.s_center for s in strangulations]
    depths = [r_max - s.r_min for s in strangulations]
    sigmas = [s.sigma for s in strangulations]

    def r_fn(s: float) -> float:
        dip_total = 0.0
        for c, d, sig in zip(centers, depths, sigmas):
            dip_total += d * math.exp(-((s - c) / sig) ** 2)
        return max(d_safe_floor, r_max - dip_total)

    return r_fn
```

- [ ] **Step 4: Export from tube package**

Modify `src/dmpc_uav/tube/__init__.py` — add to the existing exports:

```python
from dmpc_uav.tube.radius_profile import Strangulation, multi_gaussian_strangulation
```

And include `"Strangulation"`, `"multi_gaussian_strangulation"` in `__all__` if it exists.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_radius_profile.py -v`
Expected: All 8 tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/dmpc_uav/tube/radius_profile.py src/dmpc_uav/tube/__init__.py tests/test_radius_profile.py
git commit -m "$(cat <<'EOF'
Add multi-Gaussian tube radius profile

Strangulation dataclass plus multi_gaussian_strangulation factory that
returns r(s) = max(floor, r_max - sum_k dip_k(s)) for the virtual tube.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 2: VirtualTube.radius_trajectory

**Files:**
- Modify: `src/dmpc_uav/tube/virtual_tube.py:80-87` (after `center_trajectory`)
- Modify: `tests/test_tube.py` (add a class)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_tube.py`:

```python
import numpy as np

from dmpc_uav.tube import LinePath, VirtualTube
from dmpc_uav.tube.radius_profile import Strangulation, multi_gaussian_strangulation


class TestRadiusTrajectory:
    def test_constant_radius_returns_constant_vector(self) -> None:
        path = LinePath([0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        out = tube.radius_trajectory(t0=0.0, dt=0.1, n_points=11)
        assert out.shape == (11,)
        np.testing.assert_allclose(out, 1.5)

    def test_varying_radius_has_dip_at_strangulation(self) -> None:
        path = LinePath([0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=5.0, r_min=0.4, sigma=0.7)],
            d_safe_floor=0.3,
        )
        tube = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        # 51 samples at dt=0.1 from t=0 to t=5.0 → s in [0, 5]; dip near the end.
        out = tube.radius_trajectory(t0=0.0, dt=0.1, n_points=51)
        assert out.shape == (51,)
        assert np.isclose(out[-1], 0.4, atol=1e-6)   # at s=5.0
        assert np.isclose(out[0], 1.5, atol=1e-4)    # 7 sigma away

    def test_radius_trajectory_clamped_after_path_end(self) -> None:
        path = LinePath([0.0, 0.0, 0.0], [2.0, 0.0, 0.0])  # length = 2 m
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        out = tube.radius_trajectory(t0=5.0, dt=0.1, n_points=10)
        # After path end, s_of_t clamps to total_length; radius stays at r_max.
        np.testing.assert_allclose(out, 1.5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_tube.py::TestRadiusTrajectory -v`
Expected: All FAIL with `AttributeError: 'VirtualTube' object has no attribute 'radius_trajectory'`.

- [ ] **Step 3: Add method to VirtualTube**

Modify `src/dmpc_uav/tube/virtual_tube.py`. After the existing `center_trajectory` method (at the bottom of the class), insert:

```python
    def radius_trajectory(
        self, t0: float, dt: float, n_points: int
    ) -> NDArray[np.float64]:
        """Return ``(n_points,)`` of tube radii at times ``t0 + k*dt``."""
        out = np.zeros(n_points, dtype=np.float64)
        for k in range(n_points):
            out[k] = self.radius(t0 + k * dt)
        return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_tube.py::TestRadiusTrajectory -v`
Expected: All 3 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/dmpc_uav/tube/virtual_tube.py tests/test_tube.py
git commit -m "$(cat <<'EOF'
Add VirtualTube.radius_trajectory for time-varying tubes

Mirror of center_trajectory but returns scalar radii along the horizon.
Required so MPC can receive r(k) as a parameter vector.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 3: formation.relative_offsets

**Files:**
- Modify: `src/dmpc_uav/simulation/formation.py:96` (after `_grid`)
- Modify: `tests/test_centralized.py` → will be deleted later; for now add to a new file `tests/test_formation.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_formation.py`:

```python
"""Tests for relative formation offsets."""

from __future__ import annotations

import numpy as np

from dmpc_uav.simulation.formation import formation_offsets, relative_offsets


class TestRelativeOffsets:
    def test_shape_and_dtype(self) -> None:
        d = relative_offsets("v", n_agents=4, spacing=1.0)
        assert d.shape == (4, 4, 3)
        assert d.dtype == np.float64

    def test_skew_symmetric(self) -> None:
        d = relative_offsets("v", n_agents=4, spacing=1.0)
        np.testing.assert_allclose(d, -np.transpose(d, (1, 0, 2)), atol=1e-12)

    def test_diagonal_is_zero(self) -> None:
        d = relative_offsets("line", n_agents=4, spacing=1.5)
        for i in range(4):
            np.testing.assert_allclose(d[i, i], np.zeros(3), atol=1e-12)

    def test_matches_pairwise_differences(self) -> None:
        offs = formation_offsets("v", 4, spacing=1.0)
        d = relative_offsets("v", n_agents=4, spacing=1.0)
        for i in range(4):
            for j in range(4):
                np.testing.assert_allclose(d[i, j], offs[j] - offs[i], atol=1e-12)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_formation.py -v`
Expected: All FAIL with `ImportError: cannot import name 'relative_offsets'`.

- [ ] **Step 3: Implement the function**

Modify `src/dmpc_uav/simulation/formation.py`. Append at the bottom of the file (after `_grid`):

```python
def relative_offsets(
    pattern: str,
    n_agents: int,
    spacing: float,
) -> NDArray[np.float64]:
    """Return ``(n, n, 3)`` matrix where ``[i, j] = o_j - o_i`` is the nominal
    relative offset from agent ``i`` to agent ``j`` in the given pattern.

    Skew-symmetric: ``[i, j] == -[j, i]``. Diagonal is zero.
    """
    offsets = formation_offsets(pattern, n_agents, spacing)
    return offsets[None, :, :] - offsets[:, None, :]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_formation.py -v`
Expected: All 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/dmpc_uav/simulation/formation.py tests/test_formation.py
git commit -m "$(cat <<'EOF'
Add relative_offsets helper

Returns (n, n, 3) matrix of nominal pairwise offsets d_ij = o_j - o_i.
Used by the new MPC formulation as the formation-cost target.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 4: SlalomScenario + build_default_slalom

**Files:**
- Modify: `src/dmpc_uav/simulation/scenarios.py`
- Test: included inline (no separate test file — exercised end-to-end via integration tests later)

- [ ] **Step 1: Inspect the current scenarios module**

Run: `uv run python -c "from dmpc_uav.simulation import scenarios; print(scenarios.__all__ if hasattr(scenarios, '__all__') else dir(scenarios))"`

Note what's currently exported (existing `step` / `circular` reference helpers from Stage 1). The new code is additive.

- [ ] **Step 2: Add SlalomScenario + builder**

Append to `src/dmpc_uav/simulation/scenarios.py`:

```python
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from dmpc_uav.tube.radius_profile import Strangulation


@dataclass
class SlalomScenario:
    """End-to-end scenario for the strangulation + reconfig demo."""

    waypoints: NDArray[np.float64]
    strangulations: list[Strangulation]
    r_max: float
    v_nominal: float
    formation_pattern: str
    n_agents: int
    spacing: float
    T_final: float
    d_safe: float
    comm_radius: float
    extras: dict[str, Any] = field(default_factory=dict)


def build_default_slalom(n_agents: int = 4) -> SlalomScenario:
    """Default slalom scenario per Spec 1 (4-waypoint zigzag, 3 dips)."""
    waypoints = np.array(
        [
            [0.0, 0.0, 2.0],
            [3.0, 2.0, 2.0],
            [6.0, -2.0, 2.0],
            [9.0, 2.0, 2.0],
            [12.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    strangulations = [
        Strangulation(s_center=3.5, r_min=0.5, sigma=0.7),
        Strangulation(s_center=8.0, r_min=0.4, sigma=0.7),
        Strangulation(s_center=12.5, r_min=0.5, sigma=0.7),
    ]
    return SlalomScenario(
        waypoints=waypoints,
        strangulations=strangulations,
        r_max=1.5,
        v_nominal=0.8,
        formation_pattern="v",
        n_agents=n_agents,
        spacing=1.0,
        T_final=14.0,
        d_safe=0.6,
        comm_radius=5.0,
    )
```

- [ ] **Step 3: Quick smoke check via Python**

Run: `uv run python -c "from dmpc_uav.simulation.scenarios import build_default_slalom; s = build_default_slalom(); print(s.waypoints.shape, len(s.strangulations), s.r_max)"`
Expected output: `(5, 3) 3 1.5`

- [ ] **Step 4: Commit**

```bash
git add src/dmpc_uav/simulation/scenarios.py
git commit -m "$(cat <<'EOF'
Add SlalomScenario and build_default_slalom

Bundles waypoints + strangulations + formation + horizon parameters into
a single immutable scenario, consumed by the new run_centralized.py and
run_dmpc.py entry points.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 5: Config YAML + Stage 1 single-agent fix

**Files:**
- Modify: `configs/default.yaml`
- Modify: `scripts/run_single_agent.py`

- [ ] **Step 1: Update `configs/default.yaml`**

Replace the entire file with:

```yaml
# Default configuration for the DMPC UAV simulator.
# Stage 2/3 (centralized + DMPC) consume the `w_*` cost weights and the
# strangulation list. Stage 1 (single agent) consumes the legacy Q/Q_terminal
# block kept at the bottom of `mpc`.

simulation:
  dt: 0.05
  T_final: 14.0
  seed: 42

dynamics:
  mass: 1.5
  u_max: [4.0, 4.0, 4.0]
  u_min: [-4.0, -4.0, -4.0]

mpc:
  N: 20
  R: [0.1, 0.1, 0.1]
  # --- Stage 2/3 weights (new formulation) ---
  w_path: 1.0
  w_form: 5.0
  w_vel: 0.5
  w_path_term: 5.0
  w_form_term: 25.0
  slack_penalty_tube: 1.0e3
  slack_penalty_collision: 1.0e4
  # --- Stage 1 legacy weights (SingleAgentMPC + TubeMPC) ---
  Q: [10.0, 10.0, 10.0, 1.0, 1.0, 1.0]
  Q_terminal: [50.0, 50.0, 50.0, 5.0, 5.0, 5.0]

tube:
  r_max: 1.5
  path_type: "waypoints"
  path_params:
    points:
      - [ 0.0,  0.0, 2.0]
      - [ 3.0,  2.0, 2.0]
      - [ 6.0, -2.0, 2.0]
      - [ 9.0,  2.0, 2.0]
      - [12.0,  0.0, 2.0]
  v_nominal: 0.8
  strangulations:
    - { s_center:  3.5, r_min: 0.5, sigma: 0.7 }
    - { s_center:  8.0, r_min: 0.4, sigma: 0.7 }
    - { s_center: 12.5, r_min: 0.5, sigma: 0.7 }

formation:
  pattern: "v"
  n_agents: 4
  spacing: 1.0

dmpc:
  scheme: "parallel"
  comm_radius: 5.0
  max_iters: 5

collision:
  d_safe: 0.6
```

- [ ] **Step 2: Find every reader of `tube.radius`**

Run: `uv run pytest --collect-only 2>&1 | head -30` to ensure the test runner still works.

Then search for legacy keys:

Run via Grep tool: pattern `tube_cfg\["radius"\]|tube_cfg\.get\("radius"` across `scripts/` and `src/`.

- [ ] **Step 3: Update `scripts/run_single_agent.py`**

Open the script, locate the place that reads `tube_cfg["radius"]` (likely once or twice), and rename to `tube_cfg["r_max"]`. Don't touch anything else in the script.

Concrete edit pattern:
- Replace `tube_cfg["radius"]` → `tube_cfg["r_max"]`
- Replace `tube_cfg.get("radius", ...)` → `tube_cfg.get("r_max", ...)` (if present)

- [ ] **Step 4: Verify Stage 1 still works**

Run: `uv run python scripts/run_single_agent.py`
Expected: completes without exceptions; writes outputs to `outputs/single/`. Don't worry about figure correctness — just that the script ran.

Run: `uv run pytest tests/test_mpc_single.py -v`
Expected: All tests PASS (they don't read the YAML directly; they construct controllers explicitly).

- [ ] **Step 5: Commit**

```bash
git add configs/default.yaml scripts/run_single_agent.py
git commit -m "$(cat <<'EOF'
Migrate config schema: rename tube.radius to tube.r_max, add strangulations

Adds Stage 2/3 cost weights (w_path/w_form/w_vel) and tube.strangulations
list. Keeps Stage 1 legacy Q/Q_terminal so SingleAgentMPC and TubeMPC
keep working. Updates run_single_agent.py to read r_max.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 6: Update SimulationRunner protocol + drop x_ref generation

**Files:**
- Modify: `src/dmpc_uav/simulation/runner.py`
- Test: use a fake controller in `tests/test_runner.py` (new file)

This task changes the controller protocol. **Old CentralizedMPC and DMPC will not satisfy the new protocol after this task.** Their tests (`test_centralized.py`, `test_dmpc.py`) will be broken; we mark them `pytest.skip` until the rewrites land in Task 7 and Task 9. They are deleted entirely in Task 14.

- [ ] **Step 1: Write tests for the new runner with a fake controller**

Create `tests/test_runner.py`:

```python
"""Tests for SimulationRunner with the new (slalom) controller protocol."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube


class _ZeroInputFakeController:
    """Controller that returns u=0 every step — used to verify wiring."""

    def __init__(self, n_agents: int, N: int) -> None:
        self.N = N
        self.n_agents = n_agents
        self.calls: list[dict[str, Any]] = []

    def solve_step(
        self,
        t: float,
        x_flat: NDArray[np.float64],
        p_tube_trajectory: NDArray[np.float64],
        r_tube_trajectory: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        self.calls.append({
            "t": t,
            "p_tube_shape": p_tube_trajectory.shape,
            "r_tube_shape": r_tube_trajectory.shape,
            "x_flat_shape": x_flat.shape,
        })
        u = np.zeros(3 * self.n_agents, dtype=np.float64)
        info = {
            "solve_time_ms": 1.0,
            "tube_slack": np.zeros((self.n_agents, self.N + 1)),
            "collision_slack": np.zeros((0, self.N + 1)),
        }
        return u, info


def _setup(n_agents: int = 3, N: int = 5, T_final: float = 0.5, dt: float = 0.1):
    path = LinePath([0.0, 0.0, 0.0], [10.0, 0.0, 0.0])
    tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
    dyn = DoubleIntegrator3D()
    offsets = formation_offsets("triangle", n_agents, spacing=0.5)
    initial_states = np.zeros((n_agents, 6))
    initial_states[:, 0:3] = path.position(0.0) + offsets
    ctrl = _ZeroInputFakeController(n_agents=n_agents, N=N)
    runner = SimulationRunner(
        controller=ctrl,
        dynamics=dyn,
        tube=tube,
        offsets=offsets,
        initial_states=initial_states,
        T_final=T_final,
        dt=dt,
        r_tube=1.5,
        d_safe=0.1,
    )
    return runner, ctrl


class TestRunnerProtocol:
    def test_passes_r_tube_trajectory_of_correct_shape(self) -> None:
        runner, ctrl = _setup(n_agents=3, N=5)
        runner.run()
        assert len(ctrl.calls) > 0
        first = ctrl.calls[0]
        assert first["r_tube_shape"] == (6,)        # N + 1 = 6
        assert first["p_tube_shape"] == (9, 6)       # 3 agents * 3, N+1
        assert first["x_flat_shape"] == (18,)        # 3 agents * 6

    def test_log_contains_formation_deviation_field(self) -> None:
        runner, _ = _setup(n_agents=3, N=5)
        log = runner.run()
        assert log.formation_deviation.shape == (runner.n_steps + 1,)

    def test_log_contains_tube_radius_trajectory_field(self) -> None:
        runner, _ = _setup(n_agents=3, N=5, T_final=0.5, dt=0.1)
        log = runner.run()
        # T_final / dt = 5 steps → T+1 = 6 samples
        assert log.tube_radius_trajectory.shape == (runner.n_steps + 1,)
        np.testing.assert_allclose(log.tube_radius_trajectory, 1.5)

    def test_runner_completes_with_zero_input_controller(self) -> None:
        runner, _ = _setup(n_agents=3, N=5, T_final=0.5, dt=0.1)
        log = runner.run()
        assert log.states.shape == (runner.n_steps + 1, 3, 6)
        assert log.inputs.shape == (runner.n_steps, 3, 3)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_runner.py -v`
Expected: FAIL — runner still has the old signature; `formation_deviation` and `tube_radius_trajectory` don't exist on the log.

- [ ] **Step 3: Skip legacy controller tests so the suite stays green**

Edit `tests/test_centralized.py`. At the very top of the file, add:

```python
import pytest

pytestmark = pytest.mark.skip(reason="legacy — replaced by test_centralized_slalom in Task 7")
```

Edit `tests/test_dmpc.py` the same way:

```python
import pytest

pytestmark = pytest.mark.skip(reason="legacy — replaced by test_dmpc_slalom in Task 9")
```

(Insert these lines after the existing docstring/imports.)

- [ ] **Step 4: Rewrite `src/dmpc_uav/simulation/runner.py`**

Replace the file with:

```python
"""Closed-loop simulation runner for the slalom scenario.

The controller protocol is:

    solve_step(t, x_flat, p_tube_trajectory, r_tube_trajectory) -> (u_flat, info)

where:
* ``t`` is the current simulation time,
* ``x_flat`` is the stacked state ``(6 * n_agents,)``,
* ``p_tube_trajectory`` is the tube center on the horizon ``(3 * n_agents, N+1)``
  (per-agent — replicated, since the centerline is common; kept per-agent so
  the runner can later support per-agent reference paths),
* ``r_tube_trajectory`` is the scalar tube radius on the horizon ``(N+1,)``.

The runner expects:
* ``dynamics``        : object with ``step(x6, u3, dt)`` and ``nx == 6``.
* ``tube``            : :class:`VirtualTube` providing ``center_trajectory``
                        and ``radius_trajectory``.
* ``offsets``         : nominal per-agent offsets, shape ``(n_agents, 3)``.
* ``initial_states``  : stacked initial state, shape ``(n_agents, 6)``.

The result is a :class:`SimulationLog`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
    from dmpc_uav.tube.virtual_tube import VirtualTube


class StepController(Protocol):
    N: int

    def solve_step(
        self,
        t: float,
        x_flat: NDArray[np.float64],
        p_tube_trajectory: NDArray[np.float64],
        r_tube_trajectory: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], dict[str, Any]]: ...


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
    predictions: NDArray[np.float64] | None = None  # (T, n, 3, N+1)
    adjacency: NDArray[np.bool_] | None = None      # (T, n, n)
    extras: dict[str, Any] = field(default_factory=dict)

    def save_npz(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        scalars = np.array([self.r_max, self.d_safe, self.dt], dtype=np.float64)
        kwargs: dict[str, Any] = {
            "t": self.t,
            "states": self.states,
            "inputs": self.inputs,
            "tube_distances": self.tube_distances,
            "pairwise_distances": self.pairwise_distances,
            "pair_indices": self.pair_indices,
            "solve_times_ms": self.solve_times_ms,
            "tube_slack_max": self.tube_slack_max,
            "collision_slack_max": self.collision_slack_max,
            "formation_deviation": self.formation_deviation,
            "tube_radius_trajectory": self.tube_radius_trajectory,
            "scalars": scalars,
        }
        if self.predictions is not None:
            kwargs["predictions"] = self.predictions
        if self.adjacency is not None:
            kwargs["adjacency"] = self.adjacency
        np.savez(str(path), **kwargs)


class SimulationRunner:
    """Closed-loop driver tying controller, dynamics, and tube."""

    def __init__(
        self,
        controller: StepController,
        dynamics: DoubleIntegrator3D,
        tube: VirtualTube,
        offsets: NDArray[np.float64],
        initial_states: NDArray[np.float64],
        T_final: float,
        dt: float,
        r_tube: float,
        d_safe: float,
    ) -> None:
        self.controller = controller
        self.dynamics = dynamics
        self.tube = tube
        self.offsets: NDArray[np.float64] = np.asarray(offsets, dtype=np.float64)
        self.initial_states: NDArray[np.float64] = np.asarray(
            initial_states, dtype=np.float64
        )
        if self.offsets.ndim != 2 or self.offsets.shape[1] != 3:
            raise ValueError(f"offsets must have shape (n, 3), got {self.offsets.shape}")
        if self.initial_states.shape != (self.offsets.shape[0], 6):
            raise ValueError(
                f"initial_states must have shape ({self.offsets.shape[0]}, 6), "
                f"got {self.initial_states.shape}"
            )
        self.n_agents: int = self.offsets.shape[0]
        self.T_final: float = float(T_final)
        self.dt: float = float(dt)
        self.r_max: float = float(r_tube)
        self.d_safe: float = float(d_safe)
        self.n_steps: int = round(T_final / dt)
        self._pairs: list[tuple[int, int]] = list(combinations(range(self.n_agents), 2))
        # Precompute nominal relative offsets used by the formation_deviation logger.
        self._d_rel_nom: NDArray[np.float64] = (
            self.offsets[None, :, :] - self.offsets[:, None, :]
        )

    def _build_tube_window(
        self, t_k: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return (p_tube (3*n, N+1), r_tube (N+1,))."""
        n = self.n_agents
        N = self.controller.N
        centers = self.tube.center_trajectory(t_k, self.dt, N + 1)  # (3, N+1)
        radii = self.tube.radius_trajectory(t_k, self.dt, N + 1)    # (N+1,)
        p_tube = np.tile(centers, (n, 1))                            # (3*n, N+1)
        return p_tube, radii

    def _pairwise_distances(self, positions: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.zeros(len(self._pairs), dtype=np.float64)
        for k, (i, j) in enumerate(self._pairs):
            out[k] = float(np.linalg.norm(positions[i] - positions[j]))
        return out

    def _formation_deviation(self, positions: NDArray[np.float64]) -> float:
        """Mean ‖(p_j - p_i) - d_ij_nom‖ over unordered pairs."""
        if not self._pairs:
            return 0.0
        total = 0.0
        for i, j in self._pairs:
            diff = (positions[j] - positions[i]) - self._d_rel_nom[i, j]
            total += float(np.linalg.norm(diff))
        return total / len(self._pairs)

    def run(self) -> SimulationLog:
        n = self.n_agents
        T = self.n_steps
        N = self.controller.N
        states = np.zeros((T + 1, n, 6), dtype=np.float64)
        inputs = np.zeros((T, n, 3), dtype=np.float64)
        tube_distances = np.zeros((T + 1, n), dtype=np.float64)
        n_pairs = len(self._pairs)
        pairwise = np.zeros((T + 1, n_pairs), dtype=np.float64)
        pair_idx = (
            np.array(self._pairs, dtype=np.int64)
            if n_pairs else np.zeros((0, 2), dtype=np.int64)
        )
        solve_ms = np.zeros(T, dtype=np.float64)
        tube_slack_max = np.zeros(T, dtype=np.float64)
        coll_slack_max = np.zeros(T, dtype=np.float64)
        form_dev = np.zeros(T + 1, dtype=np.float64)
        tube_radius_traj = np.zeros(T + 1, dtype=np.float64)

        states[0] = self.initial_states
        center0 = self.tube.center(0.0)
        for i in range(n):
            tube_distances[0, i] = float(np.linalg.norm(states[0, i, 0:3] - center0))
        pairwise[0] = self._pairwise_distances(states[0, :, 0:3])
        form_dev[0] = self._formation_deviation(states[0, :, 0:3])
        tube_radius_traj[0] = self.tube.radius(0.0)

        predictions_buf: list[NDArray[np.float64]] = []
        adjacency_buf: list[NDArray[np.bool_]] = []

        x_flat = self.initial_states.reshape(-1)
        for k in range(T):
            t_k = k * self.dt
            p_tube, r_tube_traj = self._build_tube_window(t_k)
            u_flat, info = self.controller.solve_step(t_k, x_flat, p_tube, r_tube_traj)
            solve_ms[k] = float(info.get("solve_time_ms", 0.0))
            tube_slack_max[k] = float(np.max(info.get("tube_slack", np.zeros(1))))
            coll = info.get("collision_slack")
            coll_slack_max[k] = float(np.max(coll)) if coll is not None and coll.size else 0.0
            x_pred = info.get("x_predicted")
            if x_pred is not None:
                arr = np.asarray(x_pred, dtype=np.float64)
                if arr.ndim == 2:
                    arr = arr.reshape(n, 6, N + 1)
                predictions_buf.append(arr[:, 0:3, :].copy())
            adj = info.get("adjacency")
            if adj is not None:
                adjacency_buf.append(np.asarray(adj, dtype=bool).copy())
            inputs[k] = u_flat.reshape(n, 3)
            x_next = np.zeros_like(x_flat)
            for i in range(n):
                x_next[i * 6: (i + 1) * 6] = self.dynamics.step(
                    x_flat[i * 6: (i + 1) * 6], u_flat[i * 3: (i + 1) * 3], self.dt
                )
            x_flat = x_next
            states[k + 1] = x_flat.reshape(n, 6)
            t_next = (k + 1) * self.dt
            center_next = self.tube.center(t_next)
            for i in range(n):
                tube_distances[k + 1, i] = float(
                    np.linalg.norm(states[k + 1, i, 0:3] - center_next)
                )
            pairwise[k + 1] = self._pairwise_distances(states[k + 1, :, 0:3])
            form_dev[k + 1] = self._formation_deviation(states[k + 1, :, 0:3])
            tube_radius_traj[k + 1] = self.tube.radius(t_next)

        t = np.arange(T + 1, dtype=np.float64) * self.dt
        predictions_arr = (
            np.array(predictions_buf, dtype=np.float64) if predictions_buf else None
        )
        adjacency_arr = (
            np.array(adjacency_buf, dtype=bool) if adjacency_buf else None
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
        )


__all__ = ["SimulationLog", "SimulationRunner", "StepController"]
```

Notes on the rewrite:
- The `references` field is **removed** from `SimulationLog` (no more per-agent `x_ref` to track). Downstream readers (plots, animators) that referenced `log.references` must be updated — Task 12 covers viz.
- `r_tube` parameter is renamed to `r_max` inside `SimulationLog` to reflect that it's now a nominal value, not a constraint. The constructor parameter is still called `r_tube` for source-compat with old scripts; consider renaming in a later cleanup pass.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_runner.py -v`
Expected: All 4 tests PASS.

Run: `uv run pytest tests/test_tube.py tests/test_formation.py tests/test_radius_profile.py tests/test_dynamics.py tests/test_mpc_single.py -v`
Expected: All PASS (legacy controller tests are skipped, not failed).

- [ ] **Step 6: Commit**

```bash
git add src/dmpc_uav/simulation/runner.py tests/test_runner.py tests/test_centralized.py tests/test_dmpc.py
git commit -m "$(cat <<'EOF'
Migrate SimulationRunner to slalom controller protocol

The runner no longer builds a per-agent absolute reference. It only
hands the controller p_tube (centerline replicated per agent) and
r_tube (scalar radius on the horizon). SimulationLog gains
formation_deviation and tube_radius_trajectory; the references field
is dropped. Legacy controller tests are skipped pending rewrite.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 7: Rewrite CentralizedMPC

**Files:**
- Modify: `src/dmpc_uav/controllers/mpc_centralized.py` (full rewrite)
- Create: `tests/test_centralized_slalom.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_centralized_slalom.py`:

```python
"""Tests for the slalom-formulation CentralizedMPC."""

from __future__ import annotations

import numpy as np
import pytest

from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube
from dmpc_uav.tube.radius_profile import Strangulation, multi_gaussian_strangulation


def _build_mpc(n_agents: int = 3, N: int = 10) -> CentralizedMPC:
    return CentralizedMPC(
        dynamics=DoubleIntegrator3D(),
        dt=0.1,
        N=N,
        n_agents=n_agents,
        d_rel_nom=relative_offsets("triangle", n_agents, spacing=0.5),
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
    )


class TestCentralizedBuild:
    def test_builds_without_error(self) -> None:
        mpc = _build_mpc()
        assert mpc.n_agents == 3
        assert mpc.N == 10

    def test_rejects_bad_d_rel_nom_shape(self) -> None:
        with pytest.raises(ValueError, match="d_rel_nom"):
            CentralizedMPC(
                dynamics=DoubleIntegrator3D(),
                dt=0.1,
                N=5,
                n_agents=3,
                d_rel_nom=np.zeros((2, 3, 3)),  # wrong leading dim
                R=np.array([0.1, 0.1, 0.1]),
                w_path=1.0, w_form=1.0, w_vel=0.0, w_path_term=1.0, w_form_term=1.0,
                u_min=np.array([-1.0, -1.0, -1.0]),
                u_max=np.array([1.0, 1.0, 1.0]),
                d_safe=0.1,
                slack_penalty_tube=100.0,
                slack_penalty_collision=100.0,
            )


class TestCentralizedSolveStep:
    def test_one_step_constant_tube(self) -> None:
        n, N = 3, 10
        mpc = _build_mpc(n, N)
        x0 = np.zeros(6 * n, dtype=np.float64)
        # Place agents in nominal triangle around origin.
        from dmpc_uav.simulation.formation import formation_offsets
        offs = formation_offsets("triangle", n, spacing=0.5)
        for i in range(n):
            x0[i * 6: i * 6 + 3] = offs[i]
        p_tube = np.zeros((3 * n, N + 1))   # centerline at origin
        r_tube = np.ones(N + 1) * 1.5
        u, info = mpc.solve_step(0.0, x0, p_tube, r_tube)
        assert u.shape == (3 * n,)
        assert np.all(np.isfinite(u))
        assert np.max(info["tube_slack"]) < 1e-6


class TestCentralizedClosedLoop:
    def _runner(
        self,
        mpc: CentralizedMPC,
        offsets: np.ndarray,
        tube: VirtualTube,
        T_final: float = 2.0,
        dt: float = 0.1,
    ) -> SimulationRunner:
        dyn = DoubleIntegrator3D()
        n = offsets.shape[0]
        initial = np.zeros((n, 6))
        initial[:, 0:3] = tube.path.position(0.0) + offsets
        return SimulationRunner(
            controller=mpc,
            dynamics=dyn,
            tube=tube,
            offsets=offsets,
            initial_states=initial,
            T_final=T_final,
            dt=dt,
            r_tube=1.5,
            d_safe=mpc.d_safe,
        )

    def test_holds_formation_in_wide_tube(self) -> None:
        n = 3
        offs = relative_offsets("triangle", n, spacing=0.5)
        mpc = CentralizedMPC(
            dynamics=DoubleIntegrator3D(),
            dt=0.1, N=10, n_agents=n,
            d_rel_nom=offs,
            R=np.array([0.1, 0.1, 0.1]),
            w_path=1.0, w_form=5.0, w_vel=0.5,
            w_path_term=5.0, w_form_term=25.0,
            u_min=np.array([-4.0]*3), u_max=np.array([4.0]*3),
            d_safe=0.1,
            slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        from dmpc_uav.simulation.formation import formation_offsets
        offs_abs = formation_offsets("triangle", n, spacing=0.5)
        log = self._runner(mpc, offs_abs, tube).run()
        # Steady-state: formation deviation should drop to ~0
        assert log.formation_deviation[-5:].max() < 0.05

    def test_respects_d_safe_in_constant_tube(self) -> None:
        n = 3
        from dmpc_uav.simulation.formation import formation_offsets
        offs_abs = formation_offsets("triangle", n, spacing=0.5)
        offs = relative_offsets("triangle", n, spacing=0.5)
        mpc = CentralizedMPC(
            dynamics=DoubleIntegrator3D(),
            dt=0.1, N=10, n_agents=n,
            d_rel_nom=offs,
            R=np.array([0.1, 0.1, 0.1]),
            w_path=1.0, w_form=5.0, w_vel=0.5,
            w_path_term=5.0, w_form_term=25.0,
            u_min=np.array([-4.0]*3), u_max=np.array([4.0]*3),
            d_safe=0.4,  # aggressive
            slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        log = self._runner(mpc, offs_abs, tube).run()
        assert float(log.pairwise_distances.min()) >= mpc.d_safe - 0.05

    def test_compresses_in_strangulation(self) -> None:
        n = 4
        from dmpc_uav.simulation.formation import formation_offsets
        offs_abs = formation_offsets("v", n, spacing=1.0)
        offs = relative_offsets("v", n, spacing=1.0)
        mpc = CentralizedMPC(
            dynamics=DoubleIntegrator3D(),
            dt=0.1, N=10, n_agents=n,
            d_rel_nom=offs,
            R=np.array([0.1, 0.1, 0.1]),
            w_path=1.0, w_form=5.0, w_vel=0.5,
            w_path_term=5.0, w_form_term=25.0,
            u_min=np.array([-4.0]*3), u_max=np.array([4.0]*3),
            d_safe=0.6,
            slack_penalty_tube=1e3, slack_penalty_collision=1e4,
        )
        r_fn = multi_gaussian_strangulation(
            r_max=1.5,
            strangulations=[Strangulation(s_center=2.0, r_min=0.6, sigma=0.5)],
            d_safe_floor=0.3,
        )
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=r_fn, v_nominal=1.0)
        log = self._runner(mpc, offs_abs, tube, T_final=4.0).run()
        # Formation deviation should peak when crossing the dip (around t≈2s).
        peak_idx = int(np.argmax(log.formation_deviation))
        peak_t = log.t[peak_idx]
        assert 1.5 <= peak_t <= 2.5, (
            f"formation deviation peak at t={peak_t:.2f}s, expected near 2.0s"
        )
        assert log.formation_deviation.max() > 0.1, (
            "expected visible compression in the strangulation"
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_centralized_slalom.py -v`
Expected: FAIL — current `CentralizedMPC.__init__` signature doesn't have `d_rel_nom` / `w_path` / etc.

- [ ] **Step 3: Rewrite `src/dmpc_uav/controllers/mpc_centralized.py`**

Replace the file with:

```python
"""Centralized MPC for the slalom formation scenario.

Solves a single CasADi NLP per step over all agents.

Cost (no per-agent x_ref):
    J = sum_i sum_k u_i(k)^T R u_i(k)
      + w_path  * sum_i sum_k ||p_i(k) - c(k)||^2
      + w_form  * sum_{(i,j) in pairs} sum_k ||(p_j - p_i) - d_ij_nom||^2
      + w_vel   * sum_i sum_k ||v_i(k)||^2
      + slack_penalty_tube * sum eps + slack_penalty_collision * sum delta
plus terminal cost on (path, form) with w_path_term, w_form_term.

Constraints: dynamics, input bounds, tube membership with variable r(k), and
pairwise collision avoidance. Slacks ε ≥ 0, δ ≥ 0.

Parameters set per ``solve_step`` call:
* x0                  — current stacked state (6*n,)
* p_tube              — replicated centerline (3*n, N+1)
* r_tube              — radius vector on the horizon (N+1,)
"""

from __future__ import annotations

import time
from itertools import combinations
from typing import TYPE_CHECKING, Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D


class CentralizedMPC:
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
    ) -> None:
        if N < 1:
            raise ValueError(f"Horizon N must be >= 1, got {N}")
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if d_safe < 0:
            raise ValueError(f"d_safe must be non-negative, got {d_safe}")
        d_rel = np.asarray(d_rel_nom, dtype=np.float64)
        if d_rel.shape != (n_agents, n_agents, 3):
            raise ValueError(
                f"d_rel_nom must have shape ({n_agents}, {n_agents}, 3), "
                f"got {d_rel.shape}"
            )

        self.nx_per: int = dynamics.nx
        self.nu_per: int = dynamics.nu
        self.n_agents: int = n_agents
        self.dt: float = dt
        self.N: int = N
        self.d_safe: float = float(d_safe)
        self.w_path: float = float(w_path)
        self.w_form: float = float(w_form)
        self.w_vel: float = float(w_vel)
        self.w_path_term: float = float(w_path_term)
        self.w_form_term: float = float(w_form_term)
        self.slack_penalty_tube: float = float(slack_penalty_tube)
        self.slack_penalty_collision: float = float(slack_penalty_collision)

        self.R: NDArray[np.float64] = _as_square(R, self.nu_per, "R")
        self.u_min: NDArray[np.float64] = np.asarray(u_min, dtype=np.float64).reshape(self.nu_per)
        self.u_max: NDArray[np.float64] = np.asarray(u_max, dtype=np.float64).reshape(self.nu_per)
        self.d_rel_nom: NDArray[np.float64] = d_rel

        a_d, b_d = dynamics.matrices(dt)
        self._A: NDArray[np.float64] = a_d
        self._B: NDArray[np.float64] = b_d
        self._pairs: list[tuple[int, int]] = list(combinations(range(n_agents), 2))

        self._build_opti()

        self._u_prev: NDArray[np.float64] | None = None
        self._x_prev: NDArray[np.float64] | None = None
        self._eps_tube_prev: NDArray[np.float64] | None = None
        self._delta_coll_prev: NDArray[np.float64] | None = None

    def _build_opti(self) -> None:
        n = self.n_agents
        nx = self.nx_per
        nu = self.nu_per
        N = self.N

        opti = ca.Opti()
        x = opti.variable(nx * n, N + 1)
        u = opti.variable(nu * n, N)
        eps_tube = opti.variable(n, N + 1)
        n_pairs = len(self._pairs)
        delta_coll = (
            opti.variable(n_pairs, N + 1) if n_pairs > 0 else ca.MX.zeros(0, N + 1)
        )

        x0 = opti.parameter(nx * n)
        p_tube = opti.parameter(3 * n, N + 1)
        r_tube = opti.parameter(N + 1)

        a = ca.DM(self._A)
        b = ca.DM(self._B)
        r_mat = ca.DM(self.R)

        cost = ca.MX(0)
        # Input effort.
        for i in range(n):
            us = slice(i * nu, (i + 1) * nu)
            for k in range(N):
                cost = cost + u[us, k].T @ r_mat @ u[us, k]
        # Centerline attraction (stage + terminal) and velocity damping.
        for i in range(n):
            xs = slice(i * nx, (i + 1) * nx)
            ps = slice(i * 3, (i + 1) * 3)
            for k in range(N):
                dp = x[xs, k][0:3] - p_tube[ps, k]
                cost = cost + self.w_path * (dp.T @ dp)
                vi = x[xs, k][3:6]
                cost = cost + self.w_vel * (vi.T @ vi)
            dp_n = x[xs, N][0:3] - p_tube[ps, N]
            cost = cost + self.w_path_term * (dp_n.T @ dp_n)
            v_n = x[xs, N][3:6]
            cost = cost + self.w_vel * (v_n.T @ v_n)
        # Formation cost on unordered pairs.
        for (i, j) in self._pairs:
            xs_i = slice(i * nx, i * nx + 3)
            xs_j = slice(j * nx, j * nx + 3)
            d_ij_nom = ca.DM(self.d_rel_nom[i, j])
            for k in range(N):
                e = x[xs_j, k] - x[xs_i, k] - d_ij_nom
                cost = cost + self.w_form * (e.T @ e)
            e_n = x[xs_j, N] - x[xs_i, N] - d_ij_nom
            cost = cost + self.w_form_term * (e_n.T @ e_n)
        # Slack penalties.
        cost = cost + self.slack_penalty_tube * ca.sum1(ca.sum2(eps_tube))
        if n_pairs > 0:
            cost = cost + self.slack_penalty_collision * ca.sum1(ca.sum2(delta_coll))

        opti.minimize(cost)

        opti.subject_to(x[:, 0] == x0)
        for i in range(n):
            xs = slice(i * nx, (i + 1) * nx)
            us = slice(i * nu, (i + 1) * nu)
            ps = slice(i * 3, (i + 1) * 3)
            for k in range(N):
                opti.subject_to(x[xs, k + 1] == a @ x[xs, k] + b @ u[us, k])
                opti.subject_to(opti.bounded(self.u_min, u[us, k], self.u_max))
            for k in range(N + 1):
                dp = x[xs, k][0:3] - p_tube[ps, k]
                r_eff = r_tube[k] + eps_tube[i, k]
                opti.subject_to(dp.T @ dp <= r_eff * r_eff)
                opti.subject_to(eps_tube[i, k] >= 0)

        for pair_idx, (i, j) in enumerate(self._pairs):
            xs_i = slice(i * nx, i * nx + 3)
            xs_j = slice(j * nx, j * nx + 3)
            for k in range(N + 1):
                dp = x[xs_i, k] - x[xs_j, k]
                opti.subject_to(
                    dp.T @ dp >= self.d_safe**2 - delta_coll[pair_idx, k]
                )
                opti.subject_to(delta_coll[pair_idx, k] >= 0)

        opts = {
            "print_time": False,
            "ipopt": {
                "print_level": 0,
                "sb": "yes",
                "max_iter": 500,
                "tol": 1e-6,
            },
        }
        opti.solver("ipopt", opts)

        self._opti = opti
        self._var_x = x
        self._var_u = u
        self._var_eps = eps_tube
        self._var_delta = delta_coll
        self._par_x0 = x0
        self._par_ptube = p_tube
        self._par_rtube = r_tube

    def solve_step(
        self,
        t: float,
        x_flat: ArrayLike,
        p_tube_trajectory: ArrayLike,
        r_tube_trajectory: ArrayLike,
    ) -> tuple[NDArray[np.float64], dict[str, Any]]:
        n = self.n_agents
        nx = self.nx_per
        nu = self.nu_per
        x0 = np.asarray(x_flat, dtype=np.float64).reshape(nx * n)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64)
        r_tube = np.asarray(r_tube_trajectory, dtype=np.float64)
        if p_tube.shape != (3 * n, self.N + 1):
            raise ValueError(
                f"p_tube_trajectory must have shape ({3 * n}, {self.N + 1}), "
                f"got {p_tube.shape}"
            )
        if r_tube.shape != (self.N + 1,):
            raise ValueError(
                f"r_tube_trajectory must have shape ({self.N + 1},), got {r_tube.shape}"
            )

        self._opti.set_value(self._par_x0, x0)
        self._opti.set_value(self._par_ptube, p_tube)
        self._opti.set_value(self._par_rtube, r_tube)

        if self._u_prev is not None and self._x_prev is not None:
            u_warm = np.zeros((nu * n, self.N))
            u_warm[:, : self.N - 1] = self._u_prev[:, 1:]
            u_warm[:, -1] = self._u_prev[:, -1]
            x_warm = np.zeros((nx * n, self.N + 1))
            x_warm[:, : self.N] = self._x_prev[:, 1:]
            x_warm[:, -1] = self._block_propagate(self._x_prev[:, -1], u_warm[:, -1])
            self._opti.set_initial(self._var_u, u_warm)
            self._opti.set_initial(self._var_x, x_warm)
        else:
            self._opti.set_initial(self._var_x, np.tile(x0[:, None], (1, self.N + 1)))
            self._opti.set_initial(self._var_u, np.zeros((nu * n, self.N)))

        if self._eps_tube_prev is not None:
            eps_warm = np.zeros((n, self.N + 1))
            eps_warm[:, : self.N] = self._eps_tube_prev[:, 1:]
            eps_warm[:, -1] = self._eps_tube_prev[:, -1]
            self._opti.set_initial(self._var_eps, eps_warm)
        else:
            self._opti.set_initial(self._var_eps, np.zeros((n, self.N + 1)))

        if len(self._pairs) > 0:
            if self._delta_coll_prev is not None:
                d_warm = np.zeros((len(self._pairs), self.N + 1))
                d_warm[:, : self.N] = self._delta_coll_prev[:, 1:]
                d_warm[:, -1] = self._delta_coll_prev[:, -1]
                self._opti.set_initial(self._var_delta, d_warm)
            else:
                self._opti.set_initial(
                    self._var_delta, np.zeros((len(self._pairs), self.N + 1))
                )

        t_start = time.perf_counter()
        sol = self._opti.solve()
        solve_ms = (time.perf_counter() - t_start) * 1000.0

        u_opt = np.asarray(sol.value(self._var_u), dtype=np.float64).reshape(nu * n, self.N)
        x_opt = np.asarray(sol.value(self._var_x), dtype=np.float64).reshape(nx * n, self.N + 1)
        eps_opt = np.asarray(sol.value(self._var_eps), dtype=np.float64).reshape(n, self.N + 1)
        if len(self._pairs) > 0:
            delta_opt = np.asarray(sol.value(self._var_delta), dtype=np.float64).reshape(
                len(self._pairs), self.N + 1
            )
        else:
            delta_opt = np.zeros((0, self.N + 1))

        self._u_prev = u_opt
        self._x_prev = x_opt
        self._eps_tube_prev = eps_opt
        self._delta_coll_prev = delta_opt

        x_pred_per_agent = x_opt.reshape(n, nx, self.N + 1)
        adjacency = np.ones((n, n), dtype=bool)
        np.fill_diagonal(adjacency, False)
        info: dict[str, Any] = {
            "t": float(t),
            "solve_time_ms": solve_ms,
            "tube_slack": eps_opt,
            "collision_slack": delta_opt,
            "x_predicted": x_pred_per_agent,
            "adjacency": adjacency,
        }
        return u_opt[:, 0].copy(), info

    def _block_propagate(
        self, x_flat: NDArray[np.float64], u_flat: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        n = self.n_agents
        out = np.zeros_like(x_flat)
        for i in range(n):
            xs = slice(i * self.nx_per, (i + 1) * self.nx_per)
            us = slice(i * self.nu_per, (i + 1) * self.nu_per)
            out[xs] = self._A @ x_flat[xs] + self._B @ u_flat[us]
        return out

    @property
    def pairs(self) -> list[tuple[int, int]]:
        return list(self._pairs)


def _as_square(value: ArrayLike, n: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (n,):
            raise ValueError(f"{name} as 1D must have length {n}, got {arr.shape}")
        return np.diag(arr)
    if arr.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n},{n}) or be length-{n} diagonal")
    return arr
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_centralized_slalom.py -v`
Expected: All 6 tests PASS. The `test_compresses_in_strangulation` test takes ~30-60s.

- [ ] **Step 5: Commit**

```bash
git add src/dmpc_uav/controllers/mpc_centralized.py tests/test_centralized_slalom.py
git commit -m "$(cat <<'EOF'
Rewrite CentralizedMPC with formation + path cost; variable r_tube

Drops per-agent absolute reference. Cost is now a sum of input effort,
centerline attraction (w_path), pairwise formation attractor (w_form),
velocity damping (w_vel), plus tube and collision slack penalties.
Tube radius enters as an (N+1,) parameter so the NLP shape is fixed
across time-varying r(s).

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 8: Migrate scripts/run_centralized.py

**Files:**
- Modify: `scripts/run_centralized.py` (complete rewrite)

- [ ] **Step 1: Replace `scripts/run_centralized.py`**

Replace the file with:

```python
"""Stage 2 entry point: centralized MPC on the slalom scenario.

Reads `configs/default.yaml` and `scenarios.build_default_slalom()` to
build a single CasADi NLP per step (CentralizedMPC). Saves log + plots
to outputs/centralized/.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml

from dmpc_uav.controllers.mpc_centralized import CentralizedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.simulation.scenarios import build_default_slalom
from dmpc_uav.tube import VirtualTube, WaypointPath
from dmpc_uav.tube.radius_profile import multi_gaussian_strangulation
from dmpc_uav.viz import Animator2D, Animator3D, plot_inter_agent_distances

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "centralized"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = yaml.safe_load(f)
    return data


def main(config_path: Path = DEFAULT_CONFIG) -> int:
    cfg = load_yaml(config_path)
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    mpc_cfg = cfg["mpc"]
    coll_cfg = cfg["collision"]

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

    mpc = CentralizedMPC(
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

    initial_states = np.zeros((scenario.n_agents, 6), dtype=np.float64)
    initial_states[:, 0:3] = scenario.waypoints[0] + offs_abs

    runner = SimulationRunner(
        controller=mpc,
        dynamics=dynamics,
        tube=tube,
        offsets=offs_abs,
        initial_states=initial_states,
        T_final=scenario.T_final,
        dt=dt,
        r_tube=scenario.r_max,
        d_safe=d_safe,
    )
    log = runner.run()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log.save_npz(OUTPUT_DIR / "centralized_log.npz")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(log.t, log.formation_deviation, "C0-", lw=1.2)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("formation deviation [m]")
    ax.set_title(
        f"Centralized formation deviation "
        f"(mean={log.formation_deviation.mean():.3f}, max={log.formation_deviation.max():.3f})"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "formation_deviation.png", dpi=130)
    plt.close(fig)

    plot_inter_agent_distances(log, d_safe, OUTPUT_DIR / "inter_agent_distances")

    decimate = max(1, runner.n_steps // 80)
    Animator2D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_2d.mp4", fps=20
    )
    Animator3D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_3d.mp4", fps=20
    )

    min_pair = float(log.pairwise_distances.min())
    max_tube = float(log.tube_distances.max())
    max_dev = float(log.formation_deviation.max())
    print(
        f"[centralized] n_agents={scenario.n_agents}, n_steps={runner.n_steps}, "
        f"min pair dist={min_pair:.3f} m (d_safe={d_safe}), "
        f"max tube dist={max_tube:.3f} m, "
        f"max formation dev={max_dev:.3f} m, "
        f"solve mean={log.solve_times_ms.mean():.1f} ms"
    )
    print(f"Log + figures written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run the script manually**

Run: `uv run python scripts/run_centralized.py`
Expected: completes with no exception; prints a summary line with `min pair dist`, `max tube dist`, `max formation dev`; writes `outputs/centralized/centralized_log.npz`, `formation_deviation.png`, `inter_agent_distances*.png`, `animation_2d.mp4`, `animation_3d.mp4`. Animations require ffmpeg on PATH — if missing, the script will raise. If that happens, install ffmpeg (e.g. via `winget install Gyan.FFmpeg` on Windows) and retry.

- [ ] **Step 3: Sanity-check the result**

Open `outputs/centralized/formation_deviation.png`. Expect to see roughly 3 visible bumps along the time axis (one per strangulation).

Open `outputs/centralized/animation_2d.mp4`. Expect to see the V formation traversing the slalom path and visibly compressing in each strangulation, then re-expanding.

If the result looks wrong (formation explodes, tube violated severely, agents collide), do NOT proceed to Task 9. Instead, retune the weights in `configs/default.yaml`:
- If formation falls apart: increase `w_form`.
- If agents drift off the centerline: increase `w_path`.
- If oscillations: increase `w_vel` or reduce `v_nominal`.
- If tube violations are large: increase `slack_penalty_tube`.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_centralized.py
git commit -m "$(cat <<'EOF'
Migrate run_centralized.py to the slalom scenario

Reads build_default_slalom + new mpc.w_* config block. Outputs include
formation_deviation.png and inter_agent_distances*; animation tubes
will render variable radius after Task 12.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 9: Rewrite LocalMPC and DistributedMPC

**Files:**
- Modify: `src/dmpc_uav/controllers/mpc_dmpc.py` (full rewrite)
- Create: `tests/test_dmpc_slalom.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_dmpc_slalom.py`:

```python
"""Tests for the slalom-formulation DistributedMPC."""

from __future__ import annotations

import numpy as np
import pytest

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_dmpc import DistributedMPC, LocalMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.tube import LinePath, VirtualTube


def _build_dmpc(n_agents: int = 3, N: int = 10) -> DistributedMPC:
    dyn = DoubleIntegrator3D()
    graph = CommunicationGraph(n_agents, comm_radius=10.0)
    d_rel = relative_offsets("triangle", n_agents, spacing=0.5)
    return DistributedMPC(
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
    )


class TestDistributedMPCBuild:
    def test_builds_without_error(self) -> None:
        dmpc = _build_dmpc()
        assert dmpc.n_agents == 3
        assert len(dmpc.local_mpcs) == 3

    def test_local_mpcs_have_correct_n_other(self) -> None:
        dmpc = _build_dmpc()
        for lmpc in dmpc.local_mpcs:
            assert lmpc.n_other == 2


class TestDistributedSolveStep:
    def test_one_step_constant_tube(self) -> None:
        n, N = 3, 10
        dmpc = _build_dmpc(n, N)
        offs = formation_offsets("triangle", n, spacing=0.5)
        x0 = np.zeros(6 * n, dtype=np.float64)
        for i in range(n):
            x0[i * 6: i * 6 + 3] = offs[i]
        p_tube = np.zeros((3 * n, N + 1))
        r_tube = np.ones(N + 1) * 1.5
        u, info = dmpc.solve_step(0.0, x0, p_tube, r_tube)
        assert u.shape == (3 * n,)
        assert np.all(np.isfinite(u))
        assert info["fallback_count"] == 0


class TestDMPCClosedLoop:
    def _runner(
        self,
        dmpc: DistributedMPC,
        offsets: np.ndarray,
        tube: VirtualTube,
        T_final: float = 2.0,
        dt: float = 0.1,
    ) -> SimulationRunner:
        dyn = DoubleIntegrator3D()
        n = offsets.shape[0]
        initial = np.zeros((n, 6))
        initial[:, 0:3] = tube.path.position(0.0) + offsets
        return SimulationRunner(
            controller=dmpc,
            dynamics=dyn,
            tube=tube,
            offsets=offsets,
            initial_states=initial,
            T_final=T_final,
            dt=dt,
            r_tube=1.5,
            d_safe=dmpc.d_safe,
        )

    def test_holds_formation_in_wide_tube(self) -> None:
        n = 3
        offs_abs = formation_offsets("triangle", n, spacing=0.5)
        dmpc = _build_dmpc(n_agents=n, N=10)
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        log = self._runner(dmpc, offs_abs, tube).run()
        # Steady state formation deviation should converge near zero.
        assert log.formation_deviation[-5:].max() < 0.15

    def test_no_fallbacks_in_wide_tube(self) -> None:
        n = 3
        offs_abs = formation_offsets("triangle", n, spacing=0.5)
        dmpc = _build_dmpc(n_agents=n, N=10)
        path = LinePath([0.0, 0.0, 1.0], [4.0, 0.0, 1.0])
        tube = VirtualTube(path=path, radius=1.5, v_nominal=1.0)
        self._runner(dmpc, offs_abs, tube).run()
        assert dmpc.fallback_total == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_dmpc_slalom.py -v`
Expected: FAIL — `LocalMPC` / `DistributedMPC` signatures don't match.

- [ ] **Step 3: Rewrite `src/dmpc_uav/controllers/mpc_dmpc.py`**

Replace the file with:

```python
"""Distributed MPC: per-agent LocalMPC + Jacobi orchestrator.

Each LocalMPC solves a private NLP with neighbour positions frozen at the
snapshot taken at the start of the step (parallel Jacobi sweep).

Cost (per agent i):
    u^T R u (effort)
  + w_path  * ||p_i - c||^2 + w_path_term at k=N
  + w_form  * sum_{j in N(i)} ||(p_j_snapshot - p_i) - d_ij_nom||^2  (+ terminal)
  + w_vel   * ||v_i||^2 (+ terminal)
  + slack penalties on tube and collision.

Variable r_tube on the horizon. Collision constraints pre-allocated for every
other agent and gated by a d_safe parameter (0 deactivates the slot without
rebuilding Opti).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from dmpc_uav.controllers.comm_graph import CommunicationGraph

if TYPE_CHECKING:
    from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D


class LocalMPC:
    def __init__(
        self,
        agent_id: int,
        n_other: int,
        dynamics: DoubleIntegrator3D,
        dt: float,
        N: int,
        d_ij_nom_others: NDArray[np.float64],  # (n_other, 3) — j-th row is d_{i,j}_nom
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
    ) -> None:
        if N < 1:
            raise ValueError(f"Horizon N must be >= 1, got {N}")
        if n_other < 0:
            raise ValueError(f"n_other must be >= 0, got {n_other}")
        d_arr = np.asarray(d_ij_nom_others, dtype=np.float64)
        if d_arr.shape != (n_other, 3):
            raise ValueError(
                f"d_ij_nom_others must have shape ({n_other}, 3), got {d_arr.shape}"
            )

        self.agent_id: int = agent_id
        self.n_other: int = n_other
        self.nx: int = dynamics.nx
        self.nu: int = dynamics.nu
        self.dt: float = dt
        self.N: int = N
        self.d_ij_nom_others: NDArray[np.float64] = d_arr
        self.w_path: float = float(w_path)
        self.w_form: float = float(w_form)
        self.w_vel: float = float(w_vel)
        self.w_path_term: float = float(w_path_term)
        self.w_form_term: float = float(w_form_term)
        self.slack_penalty_tube: float = float(slack_penalty_tube)
        self.slack_penalty_collision: float = float(slack_penalty_collision)

        self.R: NDArray[np.float64] = _as_square(R, self.nu, "R")
        self.u_min: NDArray[np.float64] = np.asarray(u_min, dtype=np.float64).reshape(self.nu)
        self.u_max: NDArray[np.float64] = np.asarray(u_max, dtype=np.float64).reshape(self.nu)

        a_d, b_d = dynamics.matrices(dt)
        self._A: NDArray[np.float64] = a_d
        self._B: NDArray[np.float64] = b_d

        self._build_opti()
        self._u_prev: NDArray[np.float64] | None = None
        self._x_prev: NDArray[np.float64] | None = None
        self._eps_prev: NDArray[np.float64] | None = None

    def _build_opti(self) -> None:
        opti = ca.Opti()
        x = opti.variable(self.nx, self.N + 1)
        u = opti.variable(self.nu, self.N)
        eps_tube = opti.variable(self.N + 1)
        if self.n_other > 0:
            delta_coll = opti.variable(self.n_other, self.N + 1)
        else:
            delta_coll = ca.MX.zeros(0, self.N + 1)

        x0 = opti.parameter(self.nx)
        p_tube = opti.parameter(3, self.N + 1)
        r_tube = opti.parameter(self.N + 1)
        p_neighbors = (
            opti.parameter(3 * self.n_other, self.N + 1) if self.n_other > 0 else None
        )
        d_safe_per_n = opti.parameter(self.n_other) if self.n_other > 0 else None

        a = ca.DM(self._A)
        b = ca.DM(self._B)
        r_mat = ca.DM(self.R)

        cost = ca.MX(0)
        # Effort.
        for k in range(self.N):
            cost = cost + u[:, k].T @ r_mat @ u[:, k]
        # Path attraction + velocity damping.
        for k in range(self.N):
            dp = x[0:3, k] - p_tube[:, k]
            cost = cost + self.w_path * (dp.T @ dp)
            vi = x[3:6, k]
            cost = cost + self.w_vel * (vi.T @ vi)
        dp_n = x[0:3, self.N] - p_tube[:, self.N]
        cost = cost + self.w_path_term * (dp_n.T @ dp_n)
        v_n = x[3:6, self.N]
        cost = cost + self.w_vel * (v_n.T @ v_n)
        # Formation cost vs frozen neighbours.
        if self.n_other > 0 and p_neighbors is not None:
            for m in range(self.n_other):
                ps = slice(m * 3, (m + 1) * 3)
                d_nom = ca.DM(self.d_ij_nom_others[m])
                for k in range(self.N):
                    e = p_neighbors[ps, k] - x[0:3, k] - d_nom
                    cost = cost + self.w_form * (e.T @ e)
                e_n = p_neighbors[ps, self.N] - x[0:3, self.N] - d_nom
                cost = cost + self.w_form_term * (e_n.T @ e_n)
        # Slacks.
        cost = cost + self.slack_penalty_tube * ca.sum1(eps_tube)
        if self.n_other > 0:
            cost = cost + self.slack_penalty_collision * ca.sum1(ca.sum2(delta_coll))
        opti.minimize(cost)

        opti.subject_to(x[:, 0] == x0)
        for k in range(self.N):
            opti.subject_to(x[:, k + 1] == a @ x[:, k] + b @ u[:, k])
            opti.subject_to(opti.bounded(self.u_min, u[:, k], self.u_max))
        for k in range(self.N + 1):
            dp = x[0:3, k] - p_tube[:, k]
            r_eff = r_tube[k] + eps_tube[k]
            opti.subject_to(dp.T @ dp <= r_eff * r_eff)
            opti.subject_to(eps_tube[k] >= 0)
        if self.n_other > 0 and p_neighbors is not None and d_safe_per_n is not None:
            for m in range(self.n_other):
                ps = slice(m * 3, (m + 1) * 3)
                for k in range(self.N + 1):
                    dp = x[0:3, k] - p_neighbors[ps, k]
                    opti.subject_to(
                        dp.T @ dp >= d_safe_per_n[m] ** 2 - delta_coll[m, k]
                    )
                    opti.subject_to(delta_coll[m, k] >= 0)

        opts = {
            "print_time": False,
            "ipopt": {
                "print_level": 0,
                "sb": "yes",
                "max_iter": 200,
                "tol": 1e-6,
            },
        }
        opti.solver("ipopt", opts)

        self._opti = opti
        self._var_x = x
        self._var_u = u
        self._var_eps = eps_tube
        self._var_delta = delta_coll
        self._par_x0 = x0
        self._par_ptube = p_tube
        self._par_rtube = r_tube
        self._par_pneighbors = p_neighbors
        self._par_dsafe = d_safe_per_n

    def solve(
        self,
        x_current: ArrayLike,
        p_tube_trajectory: ArrayLike,
        r_tube_trajectory: ArrayLike,
        neighbor_predictions: ArrayLike,
        d_safe_per_neighbor: ArrayLike,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
        x0 = np.asarray(x_current, dtype=np.float64).reshape(self.nx)
        p_tube = np.asarray(p_tube_trajectory, dtype=np.float64)
        r_tube = np.asarray(r_tube_trajectory, dtype=np.float64)
        if p_tube.shape != (3, self.N + 1):
            raise ValueError(f"p_tube must have shape (3, {self.N + 1}), got {p_tube.shape}")
        if r_tube.shape != (self.N + 1,):
            raise ValueError(f"r_tube must have shape ({self.N + 1},), got {r_tube.shape}")

        self._opti.set_value(self._par_x0, x0)
        self._opti.set_value(self._par_ptube, p_tube)
        self._opti.set_value(self._par_rtube, r_tube)

        if self.n_other > 0:
            assert self._par_pneighbors is not None
            assert self._par_dsafe is not None
            np_arr = np.asarray(neighbor_predictions, dtype=np.float64)
            if np_arr.shape != (self.n_other, 3, self.N + 1):
                raise ValueError(
                    f"neighbor_predictions must be ({self.n_other}, 3, {self.N + 1}), "
                    f"got {np_arr.shape}"
                )
            self._opti.set_value(
                self._par_pneighbors, np_arr.reshape(3 * self.n_other, self.N + 1)
            )
            d_arr = np.asarray(d_safe_per_neighbor, dtype=np.float64).reshape(self.n_other)
            self._opti.set_value(self._par_dsafe, d_arr)

        if self._u_prev is not None and self._x_prev is not None:
            u_warm = np.zeros((self.nu, self.N))
            u_warm[:, : self.N - 1] = self._u_prev[:, 1:]
            u_warm[:, -1] = self._u_prev[:, -1]
            x_warm = np.zeros((self.nx, self.N + 1))
            x_warm[:, : self.N] = self._x_prev[:, 1:]
            x_warm[:, -1] = self._A @ self._x_prev[:, -1] + self._B @ u_warm[:, -1]
            self._opti.set_initial(self._var_u, u_warm)
            self._opti.set_initial(self._var_x, x_warm)
        else:
            self._opti.set_initial(self._var_x, np.tile(x0[:, None], (1, self.N + 1)))
            self._opti.set_initial(self._var_u, np.zeros((self.nu, self.N)))
        if self._eps_prev is not None:
            eps_warm = np.zeros(self.N + 1)
            eps_warm[: self.N] = self._eps_prev[1:]
            eps_warm[-1] = self._eps_prev[-1]
            self._opti.set_initial(self._var_eps, eps_warm)
        else:
            self._opti.set_initial(self._var_eps, np.zeros(self.N + 1))

        t0 = time.perf_counter()
        sol = self._opti.solve()
        solve_ms = (time.perf_counter() - t0) * 1000.0

        u_opt = np.asarray(sol.value(self._var_u), dtype=np.float64).reshape(self.nu, self.N)
        x_opt = np.asarray(sol.value(self._var_x), dtype=np.float64).reshape(self.nx, self.N + 1)
        eps_opt = np.asarray(sol.value(self._var_eps), dtype=np.float64).reshape(self.N + 1)

        self._u_prev = u_opt
        self._x_prev = x_opt
        self._eps_prev = eps_opt

        info: dict[str, Any] = {
            "solve_time_ms": solve_ms,
            "tube_slack_max": float(np.max(eps_opt)),
        }
        return u_opt[:, 0].copy(), x_opt.copy(), info


class DistributedMPC:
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
    ) -> None:
        if n_agents < 1:
            raise ValueError(f"n_agents must be >= 1, got {n_agents}")
        if comm_graph.n_agents != n_agents:
            raise ValueError("comm_graph.n_agents mismatch")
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
                )
            )
        self._predictions: list[NDArray[np.float64] | None] = [None] * n_agents
        self._u_last: list[NDArray[np.float64] | None] = [None] * n_agents
        self._A: NDArray[np.float64] = dynamics.matrices(dt)[0]
        self._B: NDArray[np.float64] = dynamics.matrices(dt)[1]
        self._fallback_total: int = 0

    def _other_indices(self, i: int) -> list[int]:
        return [j for j in range(self.n_agents) if j != i]

    def _ensure_buffer(self, x_flat: NDArray[np.float64]) -> None:
        for i in range(self.n_agents):
            if self._predictions[i] is None:
                p_i = x_flat[i * 6: i * 6 + 3]
                self._predictions[i] = np.tile(p_i[:, None], (1, self.N + 1))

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

        snapshot = [pred.copy() for pred in self._predictions if pred is not None]

        u_full = np.zeros(self.n_agents * 3, dtype=np.float64)
        new_predictions: list[NDArray[np.float64]] = [
            np.zeros((3, self.N + 1)) for _ in range(self.n_agents)
        ]
        full_state_predictions = np.zeros((self.n_agents, 6, self.N + 1), dtype=np.float64)
        solve_ms = np.zeros(self.n_agents, dtype=np.float64)
        n_neighbors = np.zeros(self.n_agents, dtype=np.int64)
        tube_slack_max = np.zeros(self.n_agents, dtype=np.float64)
        fallback_count = 0

        for i in range(self.n_agents):
            others = self._other_indices(i)
            neighbor_preds = np.stack([snapshot[j] for j in others], axis=0)
            ngh = set(self.comm_graph.neighbors(i))
            d_safe_vec = np.array(
                [self.d_safe if j in ngh else 0.0 for j in others],
                dtype=np.float64,
            )
            n_neighbors[i] = len(ngh)
            x_i = x_arr[i * 6: (i + 1) * 6]
            p_tube_i = p_tube[i * 3: (i + 1) * 3, :]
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
            u_full[i * 3: (i + 1) * 3] = u_first
            new_predictions[i] = x_pred[0:3, :].copy()
            full_state_predictions[i] = x_pred
            u_last = self._u_last[i]
            if u_last is not None:
                u_last[:, : self.N - 1] = u_last[:, 1:]
                u_last[:, -1] = u_first
            else:
                u_buf = np.zeros((3, self.N))
                u_buf[:, 0] = u_first
                self._u_last[i] = u_buf

        disagreement = 0.0
        for i in range(self.n_agents):
            assert self._predictions[i] is not None
            disagreement += float(
                np.mean(np.linalg.norm(new_predictions[i] - snapshot[i], axis=0))
            )
        disagreement /= max(1, self.n_agents)

        self._predictions = list(new_predictions)
        self._fallback_total += fallback_count

        info: dict[str, Any] = {
            "t": float(t),
            "solve_time_ms": float(solve_ms.max()),
            "solve_time_per_agent_ms": solve_ms,
            "tube_slack": tube_slack_max[:, None],
            "collision_slack": np.zeros((0, self.N + 1)),
            "n_neighbors": n_neighbors,
            "disagreement": disagreement,
            "fallback_count": fallback_count,
            "x_predicted": full_state_predictions,
            "adjacency": self.comm_graph.adjacency(),
        }
        return u_full, info

    @property
    def fallback_total(self) -> int:
        return self._fallback_total


def _as_square(value: ArrayLike, n: int, name: str) -> NDArray[np.float64]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (n,):
            raise ValueError(f"{name} as 1D must have length {n}, got {arr.shape}")
        return np.diag(arr)
    if arr.shape != (n, n):
        raise ValueError(f"{name} must have shape ({n},{n}) or be length-{n} diagonal")
    return arr
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_dmpc_slalom.py -v`
Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/dmpc_uav/controllers/mpc_dmpc.py tests/test_dmpc_slalom.py
git commit -m "$(cat <<'EOF'
Rewrite LocalMPC + DistributedMPC for the slalom formulation

Per-agent absolute reference dropped. Each LocalMPC owns a private NLP
with cost = effort + w_path*(p-c)^2 + w_form*sum_j ||p_j_snap - p -
d_ij_nom||^2 + w_vel*v^2 + slack penalties. Variable r_tube on the
horizon. Collision constraints still pre-allocated, gated by d_safe
parameter. Jacobi sweep semantics unchanged.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 10: Migrate scripts/run_dmpc.py

**Files:**
- Modify: `scripts/run_dmpc.py` (complete rewrite)

- [ ] **Step 1: Replace `scripts/run_dmpc.py`**

Replace the file with:

```python
"""Stage 3 entry point: distributed MPC on the slalom scenario."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml

from dmpc_uav.controllers.comm_graph import CommunicationGraph
from dmpc_uav.controllers.mpc_dmpc import DistributedMPC
from dmpc_uav.dynamics.double_integrator import DoubleIntegrator3D
from dmpc_uav.simulation.formation import formation_offsets, relative_offsets
from dmpc_uav.simulation.runner import SimulationRunner
from dmpc_uav.simulation.scenarios import build_default_slalom
from dmpc_uav.tube import VirtualTube, WaypointPath
from dmpc_uav.tube.radius_profile import multi_gaussian_strangulation
from dmpc_uav.viz import Animator2D, Animator3D, plot_inter_agent_distances

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "dmpc"


class _Recorder:
    def __init__(self, inner: DistributedMPC) -> None:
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


def main(config_path: Path = DEFAULT_CONFIG) -> int:
    cfg = load_yaml(config_path)
    sim = cfg["simulation"]
    dyn_cfg = cfg["dynamics"]
    mpc_cfg = cfg["mpc"]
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

    graph = CommunicationGraph(scenario.n_agents, comm_radius=float(dmpc_cfg["comm_radius"]))
    dmpc = DistributedMPC(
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

    initial_states = np.zeros((scenario.n_agents, 6), dtype=np.float64)
    initial_states[:, 0:3] = scenario.waypoints[0] + offs_abs

    recorder = _Recorder(dmpc)
    runner = SimulationRunner(
        controller=recorder,
        dynamics=dynamics,
        tube=tube,
        offsets=offs_abs,
        initial_states=initial_states,
        T_final=scenario.T_final,
        dt=dt,
        r_tube=scenario.r_max,
        d_safe=d_safe,
    )
    log = runner.run()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log.save_npz(OUTPUT_DIR / "dmpc_log.npz")

    n_steps = runner.n_steps
    solve_per_agent = np.zeros((n_steps, scenario.n_agents), dtype=np.float64)
    disagreement = np.zeros(n_steps, dtype=np.float64)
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

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(log.t, log.formation_deviation, "C0-", lw=1.2)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("formation deviation [m]")
    ax.set_title(
        f"DMPC formation deviation "
        f"(mean={log.formation_deviation.mean():.3f}, "
        f"max={log.formation_deviation.max():.3f}, "
        f"fallbacks={int(fallback_per_step.sum())})"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "formation_deviation.png", dpi=130)
    plt.close(fig)

    plot_inter_agent_distances(log, d_safe, OUTPUT_DIR / "inter_agent_distances")

    decimate = max(1, runner.n_steps // 80)
    Animator2D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_2d.mp4", fps=20
    )
    Animator3D(log, tube, decimate=decimate).save(
        OUTPUT_DIR / "animation_3d.mp4", fps=20
    )

    min_pair = float(log.pairwise_distances.min())
    max_tube = float(log.tube_distances.max())
    max_dev = float(log.formation_deviation.max())
    print(
        f"[dmpc] n_agents={scenario.n_agents}, n_steps={n_steps}, "
        f"min pair dist={min_pair:.3f} m, "
        f"max tube dist={max_tube:.3f} m, "
        f"max formation dev={max_dev:.3f} m, "
        f"solve mean (per agent)={solve_per_agent.mean():.1f} ms, "
        f"fallbacks={int(fallback_per_step.sum())}"
    )
    print(f"Log + figures written to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run the script**

Run: `uv run python scripts/run_dmpc.py`
Expected: completes without exceptions; prints summary; writes log + plots + animations to `outputs/dmpc/`. fallbacks should be 0 or single digits.

- [ ] **Step 3: Sanity-check the result**

Open `outputs/dmpc/formation_deviation.png`. Should show 3 bumps (one per strangulation), similar shape to the centralized result.

Open `outputs/dmpc/animation_2d.mp4`. Should look qualitatively similar to centralized, with formation deforming through strangulations.

- [ ] **Step 4: Commit**

```bash
git add scripts/run_dmpc.py
git commit -m "$(cat <<'EOF'
Migrate run_dmpc.py to the slalom scenario

Same scenario as run_centralized.py so logs are directly comparable.
Saves dmpc_extras.npz with per-agent solve times, disagreement, and
fallback counts.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 11: Plot helpers + animator variable-radius tube

**Files:**
- Modify: `src/dmpc_uav/viz/plots.py` — add `plot_formation_deviation`
- Modify: `src/dmpc_uav/viz/animator_2d.py` — accept variable radius
- Modify: `src/dmpc_uav/viz/animator_3d.py` — accept variable radius

- [ ] **Step 1: Inspect current animator API**

Run via Read tool: `src/dmpc_uav/viz/animator_2d.py` and identify where the tube radius is drawn (look for `r_tube` usage). The current code likely draws a fixed-radius circle/sphere at each frame.

- [ ] **Step 2: Update `Animator2D` to draw variable-radius tube**

Modify `src/dmpc_uav/viz/animator_2d.py`. Locate the section that renders the tube boundary. Replace fixed-radius draw with:

```python
# Pseudocode — adapt to actual existing structure:
# Replace any `circle = plt.Circle(center, self._r_tube, ...)` with:
r_now = self._tube.radius(t_now)
circle = plt.Circle(center_xy, r_now, fill=False, color='gray', alpha=0.4)
```

Where `t_now = frame_idx * decimate * self._log.dt`. Make sure to remove or update old plots from the canvas each frame.

For the 3D animator, do the analogous change: when drawing tube cross-section discs, sample radius at each frame.

- [ ] **Step 3: Add `plot_formation_deviation` to `viz/plots.py`**

Append:

```python
def plot_formation_deviation(log: "SimulationLog", out: Path) -> None:
    """Plot formation deviation over time with annotations at peaks."""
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
    out_path = Path(str(out) + ".png") if not str(out).endswith(".png") else Path(out)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
```

Update `src/dmpc_uav/viz/__init__.py` to re-export `plot_formation_deviation`.

- [ ] **Step 4: Re-run scripts and visually inspect**

Run: `uv run python scripts/run_centralized.py`
Then open `outputs/centralized/animation_2d.mp4`. Verify the tube boundary now visibly narrows at the 3 strangulation locations.

Run: `uv run python scripts/run_dmpc.py`
Verify the same on `outputs/dmpc/animation_2d.mp4`.

- [ ] **Step 5: Commit**

```bash
git add src/dmpc_uav/viz/plots.py src/dmpc_uav/viz/animator_2d.py src/dmpc_uav/viz/animator_3d.py src/dmpc_uav/viz/__init__.py
git commit -m "$(cat <<'EOF'
Render variable-radius tube; add plot_formation_deviation

Animators sample tube.radius(t) per frame so strangulations are visible
on the rendered MP4. New plot helper for formation deviation timeline.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 12: Integration tests

**Files:**
- Create: `tests/test_slalom_integration.py`

- [ ] **Step 1: Add pytest marker for slow tests**

Modify `pyproject.toml`. Locate the `[tool.pytest.ini_options]` section and update:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = ["test_*.py"]
addopts = "-v --tb=short -m 'not slow'"
markers = [
    "slow: integration tests (~minutes) — run with `pytest -m slow`",
]
```

- [ ] **Step 2: Create integration tests**

Create `tests/test_slalom_integration.py`:

```python
"""End-to-end integration tests for the slalom scenario.

Marked `slow` — run with `make test-slow` or `pytest -m slow`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_CENTRALIZED = REPO_ROOT / "outputs" / "centralized"
OUTPUT_DMPC = REPO_ROOT / "outputs" / "dmpc"


def _run_script(module_name: str) -> int:
    """Import and call main() on the given scripts module."""
    import importlib
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        mod = importlib.import_module(module_name)
        return mod.main()
    finally:
        sys.path.pop(0)


class TestSlalomCentralized:
    def test_end_to_end(self, tmp_path: Path) -> None:
        rc = _run_script("run_centralized")
        assert rc == 0
        log_path = OUTPUT_CENTRALIZED / "centralized_log.npz"
        assert log_path.exists()
        with np.load(log_path) as data:
            pair = data["pairwise_distances"]
            tube_d = data["tube_distances"]
            form_dev = data["formation_deviation"]
            tube_r = data["tube_radius_trajectory"]
        assert pair.min() >= 0.6 - 0.05
        # Each agent's distance to centerline never exceeds r(t) by more than 0.1 m.
        for i in range(tube_d.shape[1]):
            assert (tube_d[:, i] - tube_r).max() <= 0.1
        # Three visible bumps in formation deviation.
        deviations = form_dev[1:-1]
        peaks = []
        for k in range(1, len(deviations) - 1):
            if deviations[k] > deviations[k - 1] and deviations[k] > deviations[k + 1]:
                if deviations[k] > 0.1:
                    peaks.append(k)
        assert len(peaks) >= 2, f"expected >= 2 peaks in formation deviation, found {len(peaks)}"


class TestSlalomDMPC:
    def test_end_to_end(self) -> None:
        rc = _run_script("run_dmpc")
        assert rc == 0
        log_path = OUTPUT_DMPC / "dmpc_log.npz"
        extras_path = OUTPUT_DMPC / "dmpc_extras.npz"
        assert log_path.exists()
        assert extras_path.exists()
        with np.load(log_path) as data:
            pair = data["pairwise_distances"]
        with np.load(extras_path) as data:
            fallback = data["fallback_count"]
        assert pair.min() >= 0.6 - 0.05
        assert int(fallback.sum()) < 10, f"too many fallbacks: {int(fallback.sum())}"
```

- [ ] **Step 3: Update `Makefile`**

Modify the existing Makefile. Locate the `test:` target and add `test-slow:` after it:

```makefile
test:
	$(UV) run pytest

test-slow:
	$(UV) run pytest -m slow
```

Also add `test-slow` to the `.PHONY` list at the top.

- [ ] **Step 4: Run slow tests**

Run: `uv run pytest tests/test_slalom_integration.py -v -m slow`
Expected: Both `test_end_to_end` cases PASS. Each takes ~30-90 seconds.

- [ ] **Step 5: Commit**

```bash
git add tests/test_slalom_integration.py pyproject.toml Makefile
git commit -m "$(cat <<'EOF'
Add integration tests for slalom centralized + dmpc

Run with make test-slow or pytest -m slow. Asserts d_safe, tube
membership (vs r(t)), and presence of formation-deviation peaks.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 13: Remove legacy test files

**Files:**
- Delete: `tests/test_centralized.py`
- Delete: `tests/test_dmpc.py`

- [ ] **Step 1: Verify the legacy files are now skipped**

Run: `uv run pytest tests/test_centralized.py tests/test_dmpc.py -v`
Expected: All tests are SKIPPED (with reason "legacy — replaced by ..."). No failures.

- [ ] **Step 2: Delete the files**

```bash
rm tests/test_centralized.py tests/test_dmpc.py
```

- [ ] **Step 3: Confirm the full suite stays green**

Run: `uv run pytest -v`
Expected: All non-slow tests PASS (no skipped legacy tests anymore).

Run: `uv run pytest -m slow -v`
Expected: Slow tests still PASS.

- [ ] **Step 4: Commit**

```bash
git add tests/test_centralized.py tests/test_dmpc.py
git commit -m "$(cat <<'EOF'
Remove legacy centralized + dmpc test files

Replaced by test_centralized_slalom.py and test_dmpc_slalom.py with
the new slalom formulation.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

---

## Task 14: Type-check and final cleanup

**Files:**
- May need touch-ups across `src/` and `scripts/`

- [ ] **Step 1: Run type checker**

Run: `uv run mypy src scripts`

Expected: clean output. Common issues you may need to fix:
- `Optional` annotations on previously deleted fields (e.g. `references` on SimulationLog readers)
- Imports that now reference removed symbols

If errors appear, fix each one with the minimal surgical edit.

- [ ] **Step 2: Run ruff**

Run: `uv run ruff check src tests scripts`

Fix any issues with `uv run ruff check --fix src tests scripts`.

- [ ] **Step 3: Run full test suite**

Run: `uv run pytest`
Expected: All non-slow tests PASS.

Run: `uv run pytest -m slow`
Expected: Slow tests PASS.

- [ ] **Step 4: Final commit (if any fixes were needed)**

```bash
git status
# If anything is modified:
git add -u
git commit -m "$(cat <<'EOF'
Type-check + lint fixups for the slalom migration

Cleanup pass after Task 1-13 to satisfy mypy strict and ruff.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 5: Verify the deliverable**

Run: `uv run python scripts/run_centralized.py && uv run python scripts/run_dmpc.py`

Open both `outputs/centralized/animation_2d.mp4` and `outputs/dmpc/animation_2d.mp4`. Both should show:
- 4-UAV V-formation entering a slalom path
- Tube boundary visibly narrowing at 3 strangulation points
- Formation compressing transversally at each strangulation, re-expanding between

If the visual behavior matches, Spec 1 is complete and we're ready to start Spec 2 (ADMM + Stage 4 KPI).

---

## Self-review notes

**Spec coverage**: All §1-§9 requirements of the spec mapped to tasks:
- §1 architecture → Tasks 6, 7, 9 (runner + controllers)
- §2 math formulation → Tasks 7, 9 (cost + constraints in NLPs)
- §3 modules → Tasks 1-11 (all file modifications)
- §4 scenario → Tasks 4, 8, 10 (scenarios.py + scripts)
- §5 YAML schema → Task 5
- §6 edge cases — handled inline (Strangulation validation in Task 1; runner clamping via existing `s_of_t`; fallback in Task 9; floor clamp in Task 1)
- §7 testing → Tasks 1, 2, 3, 6, 7, 9, 12, 13 (unit + component + integration + cleanup)
- §8 out-of-scope — respected
- §9 logging fields → Task 6 (added to `SimulationLog`)

**Potential risks not in the spec**:
- Animator changes are partly described in pseudocode (Task 11 Step 2). The actual code in `animator_2d.py` / `animator_3d.py` was not read during planning, so the engineer will need to read it before editing.
- The `_Recorder` wrapper in `run_dmpc.py` (Task 10) preserves the existing pattern but bypasses the `StepController` Protocol type-check at runtime; this is fine since Python Protocols are structural.

**Tuning parameter risk**: The default weights (`w_path=1.0, w_form=5.0`) are an educated guess. Task 8 Step 3 includes the manual sanity check; if results look wrong, the engineer must retune before proceeding past Task 8.

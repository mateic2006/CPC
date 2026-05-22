# Spec 1 — Strangulare tub + reconfigurare formație on-the-fly

**Data**: 2026-05-22
**Status**: Approved (brainstorm) — pending implementation plan
**Scope**: Spec 1 din decompunerea în 2 specs. Spec 2 (ADMM + Stage 4 KPI) va urma după ce Spec 1 e implementat.

## 1. Motivație și scop

Codul curent (`run_centralized.py`, `run_dmpc.py`) rulează 4 UAV-uri într-o formație V printr-un waypoint path cu un singur viraj de 90°, cu **tub de rază constantă** și **formație rigidă** (offset-uri fixe per agent). Acest spec extinde proiectul pe două axe simultan:

1. **Tubul devine time-varying** — raza `r(s)` are zone strâmte ("strangulări") care forțează formația să se comprime.
2. **Formația devine flexibilă** — offset-urile inter-agent nu mai sunt parametri fixi; MPC alege în fiecare moment configurația care minimizează cost-ul de formație + cost-ul de tub + cost-ul de tracking.

Rezultatul: pe un nou scenariu (slalom cu 3 strangulări), formația se vede "respirând" — se extinde la nominal în zonele largi, se comprimă natural în strangulări.

Acest spec **migrează complet** la noul scenariu: vechiul scenariu (waypoint cu 90° turn, tub constant, formație rigidă) este eliminat, nu păstrăm scripturi paralele.

## 2. Arhitectură generală

### Schimbarea fundamentală a referinței MPC

În codul curent, fiecare agent are o referință absolută `x_ref_i(k) = (tube_center(k) + d_i_nom, 0)` care îl trage spre poziția nominală în formație. În noua variantă, referința absolută per-agent **dispare** și e înlocuită de două cost-uri:

- `w_path · Σ_k ‖p_i(k) − tube_center(k)‖²` — atragere simetrică spre centerline pentru *toți* agenții
- `w_form · Σ_k Σ_{j∈N(i)} ‖(p_j(k) − p_i(k)) − d_ij_nom‖²` — atractor de formație pe perechi

Trade-off natural rezultat: când tubul e larg, cost-ul de formație domină → revine la V; când tubul se strâmtează, slack-ul de tub și cost-ul de path devin prohibitive → formația cedează spre o configurație mai compactă.

### Modificări structurale pe module

| Locație | Modificare |
|---|---|
| `tube/virtual_tube.py` | + `radius_trajectory(t0, dt, n_points)` |
| `tube/radius_profile.py` | **NOU** — generatori de profiluri (`multi_gaussian_strangulation`, `Strangulation` dataclass) |
| `tube/path.py` | (opțional) netezire C¹ la corners — vezi EC-2 |
| `simulation/formation.py` | + `relative_offsets(pattern, n, spacing) → (n,n,3)` |
| `controllers/mpc_centralized.py` | Rescriere NLP — drop `x_ref`, add path+form cost, `r_tube` parametric pe orizont |
| `controllers/mpc_dmpc.py` | La fel pentru `LocalMPC` și `DistributedMPC` |
| `simulation/runner.py` | Drop generare `x_ref_trajectory`; pass `r_tube_trajectory` |
| `simulation/scenarios.py` | + `build_default_slalom(n_agents) → SlalomScenario` |
| `configs/default.yaml` | Schimbări de schemă — vezi §5 |
| `scripts/run_centralized.py` | Migrare la noul scenariu (vechiul scenariu eliminat) |
| `scripts/run_dmpc.py` | La fel |
| `viz/animator_2d.py`, `animator_3d.py` | Randare tub cu rază variabilă |
| `viz/plots.py` | + `plot_formation_deviation` |

**Stage 1** (`run_single_agent.py`, `mpc_single.py`, `mpc_tube.py`) **rămâne neschimbat** structural:
- `SingleAgentMPC` și `TubeMPC` continuă să folosească `Q`, `Q_terminal` (păstrate ca legacy în YAML — vezi §5).
- `run_single_agent.py` se actualizează doar la o linie: `tube_cfg["radius"]` → `tube_cfg["r_max"]`.
- `TubeMPC` continuă cu rază constantă (API-ul `VirtualTube` rămâne `radius: float | Callable[[float], float]`).

### Aspect cheie de proiectare

Structura `Opti` a NLP-urilor (numărul de variabile, numărul de constrângeri) **nu se schimbă** — doar costul și parametrii. Asta înseamnă warm-start-ul existent continuă să funcționeze și pre-alocarea slot-urilor de coliziune din `LocalMPC` rămâne intactă.

## 3. Formulare matematică

### Variabile de decizie (per agent `i ∈ {0,…,n−1}`, orizont `k`)
- `x_i(k) ∈ ℝ⁶` — stare (poziție + viteză)
- `u_i(k) ∈ ℝ³` — accelerație, `k ∈ {0,…,N−1}`
- `ε_i(k) ≥ 0` — slack tub
- `δ_ij(k) ≥ 0` — slack coliziune (per pereche)

### Parametri (set la fiecare apel `solve_step`)
- `x_i(0)` — stare curentă
- `c(k) := tube_center(t + k·dt)` ∈ ℝ³
- `r(k) := r_tube(t + k·dt) > 0` *(NOU)*
- `d_ij_nom ∈ ℝ³` — offset-uri nominale relative (constante)

### Cost (centralized)
```
J = Σ_i Σ_{k=0}^{N-1}  u_i(k)ᵀ R u_i(k)                          # effort
  + w_path · Σ_i Σ_{k=0}^{N}  ‖p_i(k) − c(k)‖²                    # atragere centerline
  + w_form · Σ_{(i,j)∈E} Σ_{k=0}^{N}  ‖p_j(k) − p_i(k) − d_ij_nom‖²   # formație
  + w_vel  · Σ_i Σ_{k=0}^{N}  ‖v_i(k)‖²                           # damping viteză
  + λ_tube · Σ_i Σ_k ε_i(k)                                        # slack tub
  + λ_coll · Σ_{(i,j)} Σ_k δ_ij(k)                                 # slack coliziune
```

Cost terminal (la `k=N`): aceleași termeni cu coeficienți `w_path_term`, `w_form_term` (factor ~5x față de stage).

`E` = mulțimea de muchii a `CommunicationGraph`. La `Centralized`, `E = toate perechile`. La `DistributedMPC.LocalMPC` al agentului `i`, doar muchiile incidente cu `i`.

### Constrângeri
```
x_i(0) = x_i,current                                              # IC
x_i(k+1) = A x_i(k) + B u_i(k)                                    # dinamică ZOH
u_min ≤ u_i(k) ≤ u_max                                            # actuație
‖p_i(k) − c(k)‖² ≤ (r(k) + ε_i(k))²        ∀ i, k                 # tub variabil
‖p_i(k) − p_j(k)‖² ≥ d_safe² − δ_ij(k)     ∀ (i,j) ∈ E, k         # coliziune
ε_i(k) ≥ 0,  δ_ij(k) ≥ 0
```

### Formulare DMPC (per `LocalMPC` al agentului `i`)

Vecinii apar ca **parametri fixați** la valorile snapshot-ului de la pasul anterior (sweep Jacobi paralel — exact ca acum). Cost-ul de formație în `LocalMPC` devine:
```
w_form · Σ_{j: (i,j)∈E} Σ_k  ‖p_j_snapshot(k) − p_i(k) − d_ij_nom‖²
```
adică minimizare doar față de `p_i(k)`; ceilalți agenți contribuie ca termen liniar + constant.

### Valori inițiale ale ponderilor (de tunat la implementare)
| Pondere | Valoare | Comentariu |
|---|---|---|
| `R` | `diag(0.1)` | păstrat din codul curent |
| `w_path` | `1.0` | atragere centerline |
| `w_form` | `5.0` | formație > path (formația păstrează coerența) |
| `w_vel` | `0.5` | damping moale |
| `w_path_term` | `5.0` | terminal × 5 |
| `w_form_term` | `25.0` | terminal × 5 |
| `λ_tube` | `1.0e3` | slack tub |
| `λ_coll` | `1.0e4` | slack coliziune (>tub) |

### `d_ij_nom` din pattern

`d_ij_nom = o_j − o_i` unde `o_i = formation_offsets(pattern, n, spacing)[i]`. Funcție utilitară nouă: `relative_offsets(pattern, n, spacing) → ndarray (n, n, 3)`.

## 4. Scenariul slalom

### Path
```python
waypoints = np.array([
    [ 0.0,  0.0, 2.0],
    [ 3.0,  2.0, 2.0],
    [ 6.0, -2.0, 2.0],
    [ 9.0,  2.0, 2.0],
    [12.0,  0.0, 2.0],
])  # 4 segmente, L ≈ 17m
v_nominal = 0.8       # m/s — redus de la 1.0 pentru a tolera corners (vezi EC-2)
T_final = 14.0        # s
```

### Profil rază
```python
strangulations = [
    Strangulation(s_center= 3.5, r_min=0.5, sigma=0.7),
    Strangulation(s_center= 8.0, r_min=0.4, sigma=0.7),
    Strangulation(s_center=12.5, r_min=0.5, sigma=0.7),
]
r_max = 1.5
```
Formula: `r(s) = max(d_safe, r_max − Σ_k (r_max − r_min_k) · exp(−((s − s_k)/σ_k)²))`.

### Formație
```python
n_agents = 4
pattern  = "v"
spacing  = 1.0     # redus de la 1.5 pentru ca extent să fie ≤ r_min worst-case
```
`formation_extent ≈ 1.0m` (raza pattern V față de centroid). Cu `r_min = 0.4m` în strangularea worst, formația nu poate păstra structura V (extent > r) → trebuie să se aplatizeze longitudinal.

### Initial conditions
Agenții pornesc la `waypoints[0] + d_i_nom` — adică direct în configurația V. Primul pas e ușor (no formation deviation).

### Comm graph
`comm_radius = 5.0` → graf complet permanent. Reducerea comm-radius (graf intermitent) — defer la Spec 2.

## 5. Schimbări în `configs/default.yaml`

```yaml
simulation:
  dt: 0.05
  T_final: 14.0          # de la 20.0
  seed: 42

dynamics:
  mass: 1.5
  u_max: [4.0, 4.0, 4.0]
  u_min: [-4.0, -4.0, -4.0]

mpc:
  N: 20
  R: [0.1, 0.1, 0.1]
  # --- NOI: folosite de CentralizedMPC + DistributedMPC (Stage 2/3) ---
  w_path: 1.0            # atragere centerline
  w_form: 5.0            # atractor formație (> w_path → formația domină)
  w_vel: 0.5             # damping viteză
  w_path_term: 5.0       # terminal (× 5)
  w_form_term: 25.0      # terminal (× 5)
  slack_penalty_tube: 1.0e3
  slack_penalty_collision: 1.0e4
  # --- LEGACY: folosite doar de SingleAgentMPC + TubeMPC (Stage 1) ---
  Q: [10.0, 10.0, 10.0, 1.0, 1.0, 1.0]
  Q_terminal: [50.0, 50.0, 50.0, 5.0, 5.0, 5.0]

tube:
  r_max: 1.5             # REDENUMIT din `radius`
  path_type: "waypoints"
  path_params:
    points:
      - [ 0.0,  0.0, 2.0]
      - [ 3.0,  2.0, 2.0]
      - [ 6.0, -2.0, 2.0]
      - [ 9.0,  2.0, 2.0]
      - [12.0,  0.0, 2.0]
  v_nominal: 0.8
  strangulations:         # NOU
    - { s_center:  3.5, r_min: 0.5, sigma: 0.7 }
    - { s_center:  8.0, r_min: 0.4, sigma: 0.7 }
    - { s_center: 12.5, r_min: 0.5, sigma: 0.7 }

formation:
  pattern: "v"
  n_agents: 4
  spacing: 1.0           # redus de la 1.5

dmpc:
  scheme: "parallel"
  comm_radius: 5.0
  max_iters: 5

collision:
  d_safe: 0.6
```

## 6. Edge cases și mitigare

| ID | Situație | Mitigare |
|----|---|---|
| EC-1 | `r_min < d_safe / 2` (imposibil fizic) | `assert r_min >= d_safe/2` în `Strangulation`; log slack-uri separat |
| EC-2 | Tangentă discontinuă la corners | `v_nominal=0.8` inițial; dacă apar oscilații, netezim `WaypointPath` cu Catmull-Rom |
| EC-3 | Suprapunere strangulări → `r(s) < 0` | `r(s) = max(d_safe, …)` clamp în `multi_gaussian_strangulation` |
| EC-4 | DMPC infeasibility în strangulare | Fallback existent + flag nou `info["fallback_unsafe"]` |
| EC-5 | IC | Start în nominal (`waypoints[0] + d_i_nom`) |
| EC-6 | `t > T_path` | `s_of_t` clamp la `[0, L]` — agenții settle la ultimul waypoint |
| EC-7 | Warm-start prim pas | Comportament curent OK |
| EC-8 | Comm topology dinamică | Out of scope — Spec 2 |

## 7. Strategie de testare

### Nivel 1 — Unit tests (`make test`, rapid)

**`tests/test_radius_profile.py`** *(NOU)*
- `test_constant_radius_returns_constant`
- `test_single_gaussian_peak_at_center`
- `test_single_gaussian_far_returns_r_max`
- `test_multi_gaussian_no_interaction_when_separated`
- `test_multi_gaussian_floor_clamp`
- `test_strangulation_validates_r_min`

**`tests/test_virtual_tube.py`** *(extins)*
- `test_radius_trajectory_constant`
- `test_radius_trajectory_varying`
- `test_radius_trajectory_clamped_after_path_end`

**`tests/test_formation.py`** *(extins)*
- `test_relative_offsets_skew_symmetric`
- `test_relative_offsets_diagonal_zero`
- `test_relative_offsets_v_pattern`

### Nivel 2 — Component tests (controllers)

**`tests/test_centralized_slalom.py`** *(NOU, înlocuiește `test_centralized.py`)*
- `test_centralized_builds_without_error`
- `test_centralized_solves_one_step_constant_tube`
- `test_centralized_holds_formation_in_wide_tube` — `formation_deviation_max < 0.05m`
- `test_centralized_compresses_in_strangulation` — distanța transversală scade
- `test_centralized_respects_d_safe`
- `test_centralized_respects_tube_with_slack`

**`tests/test_dmpc_slalom.py`** *(NOU, înlocuiește `test_dmpc.py`)*
- Aceleași teste + `test_dmpc_fallback_count_zero_in_wide_tube`, `test_dmpc_predictions_buffered_correctly`, `test_dmpc_matches_centralized_loosely`

### Nivel 3 — Integration tests (`make test-slow`, ~2 min)

**`tests/test_slalom_integration.py`** *(NOU, marcat `@pytest.mark.slow`)*
- `test_slalom_centralized_end_to_end` — log: min pair ≥ d_safe-0.05, max tube ≤ r_max+0.1, 3 vârfuri în `formation_deviation`, solve median < 500ms
- `test_slalom_dmpc_end_to_end` — la fel + `fallback_count < 5`
- `test_slalom_centralized_log_saves_correctly`
- `test_slalom_animations_produce_files` *(skip dacă `ffmpeg` lipsește)*

### Ce NU testăm
- Valoarea exactă a `formation_deviation` la fiecare pas (depinde de tuning) — doar forma calitativă (vârfuri la strangulări).
- Performanța absolută de solve-time (variază pe mașini).
- ADMM (out of scope — Spec 2).

### Make targets
- `make test` → nivel 1+2 (< 30s)
- `make test-slow` *(NOU)* → integration tests (~2 min)

## 8. Out of scope (defer la Spec 2)

- Schemă coordonare ADMM
- Stage 4 KPI driver (`run_comparison.py`)
- Reducere `comm_radius` pentru graf intermitent
- Heterogen agenți (mass/u_max diferite)
- Disturbance/wind robust MPC

## 9. Logging adițional în `SimulationLog`

Câmpuri noi salvate în `.npz`:
- `formation_deviation: NDArray (T,)` — mean RMSE peste muchii și agenți la fiecare pas
- `tube_radius_trajectory: NDArray (T,)` — `r_tube` aplicat (debugging/visualization)
- (DMPC only) `fallback_unsafe_count: NDArray (T,)` — fallback-uri care produc prediction în afara tubului

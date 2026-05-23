# Spec 2 — ADMM coordination + Stage 4 KPI driver + `fallback_unsafe_count`

**Data**: 2026-05-23
**Status**: Implemented with deviation (vezi §0)
**Scope**: Spec 2 din decompunerea în 2 specs. Spec 1 (strangulare tub + reconfigurare formație) este implementat și merged.

## 0. Implementation deviation — ADMM → multi-iter Jacobi

> **Important pentru cititorii viitori:** restul acestui document descrie schema ADMM clasică cu termen quadratic de consens (`(ρ/2)‖p_i − z_ij‖² + (p_i − z_ij)ᵀμ_ij` în LocalMPC, plus update primal/dual standard pe muchii). La implementare (Task 5/6 din plan), această schemă **nu a convers**: pe scenariul slalom default, ADMM rămânea cu 28 cm în spatele Jacobi-ului 1-iter la `formation_dev_max` și sparge formația chiar în tub larg. Cauza: termenul ADMM `(ρ/2)‖p_i − z_ij‖²` trage agentul `i` spre poziția vecinului `j` (z_ij e consensul pe poziția vecinului), ceea ce colapsează formația. Un design ADMM corect ar fi cerut variabile primale duplicate (copia lui i a stării lui j inclusă în NLP-ul lui i) — refactor major peste scope.
>
> **Decizia adoptată:** `ADMMDistributedMPC` păstrează numele public (pentru config-file și API compatibility), dar rulează intern **multiple iterații Jacobi sincrone per step**. La fiecare iterație, fiecare agent re-rezolvă LocalMPC-ul propriu cu snapshot-ul vecinilor actualizat cu predicțiile lor curente. Termenul ADMM din LocalMPC este construit dar dezactivat (fiecare instanță e creată cu `rho=0.0`).
>
> **Consecințe ale deviației:**
> - Reziduul primal `r_prim` măsoară schimbarea snapshot-ului între iterații (`max‖p_i_new − p_i_old‖`), nu deviația de la consens.
> - Reziduul dual `r_dual_final` din `info` este mereu `0.0` (nu se calculează).
> - Parametrii `rho` și `tol_dual` din YAML (`dmpc.admm`) sunt acceptați pentru back-compat dar **ignorați**.
> - Doar `max_iters` și `tol_prim` modelează comportamentul.
> - Rezultate empiric: ADMM-ul rebrand ajunge la `formation_dev_max ≈ 0.79 m` față de Centralized `0.64 m` și Jacobi 1-iter `1.97 m` — rivalizează cu oracle-ul.
>
> **Restul specului** (§§ 3.1–3.6) descrie designul original ADMM ca referință pentru un eventual refactor corect cu variabile primale duplicate. Citește cu această distincție în minte.

## 1. Motivație și scop

După Spec 1, Stage 3 (Jacobi DMPC) funcționează în tub larg dar **ratează ~80% din pași în strangulări**: snapshot-ul de la pasul anterior nu mai e o aproximare bună pentru pozițiile vecinilor când formația se comprimă rapid. Fallback-ul existent (`u shifted` + roll-out cu A,B) reia loop-ul fără să garanteze că predicția rezultată rămâne în tub sau respectă `d_safe`. Lipsesc două lucruri:

1. O **schemă de coordonare care convergează între agenți în timpul unui pas** — ADMM.
2. O **distincție semantică** între fallback-uri "safe" (predicția rămâne validă) și "unsafe" (predicția sparge tub-ul sau d_safe).

În plus, Stage 4 (`run_comparison.py`) e stub — nu există un mod canonic de a compara head-to-head Centralized vs Jacobi vs ADMM pe același scenariu.

Spec 2 livrează trei lucruri complementare:

1. **ADMM coordination** — clasă nouă `ADMMDistributedMPC` lângă `DistributedMPC` (Jacobi), sincronă, round-robin, cu max_iters și early-stop pe reziduuri primal/dual. Selectabil prin `dmpc.scheme: "parallel" | "admm"`.
2. **`fallback_unsafe_count`** — discriminare: un fallback e *unsafe* dacă predicția roll-out iese din tub **sau** sparge `d_safe` față de snapshot-ul vecinilor. Înlocuiește flag-ul `info["fallback_unsafe"]` menționat în EC-4 din Spec 1 (care nu există încă în cod).
3. **Stage 4 KPI driver** (`run_comparison.py`) — rulează cele 3 controllere pe `build_default_slalom()` cu același config, emite tabel KPI (stdout + CSV), figură overlay `formation_deviation`, și animații side-by-side.

Jacobi-ul rămâne ca baseline ("naive distributed") — Spec 2 nu îl elimină, ci îl pune în context.

## 2. Arhitectură generală

### 2.1 Schimbarea fundamentală în coordonare

```
Jacobi (existent):                       ADMM (nou):
  step t                                   step t
    snapshot ← predictions[t-1]              z, μ ← warm-start din step t-1
    for i in parallel:                       for iter in 1..max_iters:
        solve LocalMPC(z=snapshot)             for i in parallel:
    commit predictions                            solve LocalMPC(z, μ, ρ)
                                               update z_ij = (p_i_pred + p_j_pred)/2 + ...
                                               update μ_ij += ρ · (p_i_pred − z_ji)
                                               if ‖r_prim‖ < tol_p and ‖r_dual‖ < tol_d: break
                                             commit predictions
```

Jacobi ≡ "1 ADMM-like sweep cu ρ=0, no consensus update". ADMM ≡ "K sweeps cu termen quadratic ρ pe abaterea de la consens".

### 2.2 Layout modulelor

| Locație | Modificare |
|---|---|
| `controllers/mpc_dmpc.py` | Extinde `LocalMPC` cu params ADMM gated (`z_neighbors`, `dual_neighbors`, `rho`). Adaug `ADMMDistributedMPC` lângă `DistributedMPC`. Adaug `_classify_fallback` module-level helper. |
| `controllers/__init__.py` | Export `ADMMDistributedMPC`. |
| `simulation/runner.py` | Adaug câmpurile opționale `fallback_count_per_step`, `fallback_unsafe_count_per_step`, `admm_iters_per_step` în `SimulationLog`. Populez din `info` în `run()`. |
| `simulation/kpi.py` | **NOU** — pure functions: `ControllerKPI` dataclass + `compute_kpi(log, label)`. |
| `scripts/run_comparison.py` | Implementare ne-stub: 3 controllere, CSV + overlay + animație side-by-side. |
| `scripts/run_dmpc.py` | CLI flag `--scheme {parallel,admm}` (override pe YAML). Logging `fallback_unsafe_count_per_step` + (dacă scheme=admm) `admm_iters_per_step` în `dmpc_extras.npz`. |
| `configs/default.yaml` | Adaug bloc `dmpc.admm` (max_iters, rho, tol_prim, tol_dual). |
| `viz/multi_animator.py` | **NOU** — helper `make_side_by_side_3d` (și echivalent 2D). |
| `tests/test_dmpc_admm.py` | **NOU** — unit tests ADMM. |
| `tests/test_dmpc_admm_closed_loop.py` | **NOU** — ADMM în SimulationRunner. |
| `tests/test_classify_fallback.py` | **NOU** — unit tests `_classify_fallback`. |
| `tests/test_kpi.py` | **NOU** — unit tests `compute_kpi`. |
| `tests/test_comparison_integration.py` | **NOU**, `@pytest.mark.slow` — Stage 4 e2e. |
| `tests/test_dmpc_slalom.py` | Extins cu `test_dmpc_logs_fallback_unsafe_count`. |
| `tests/test_runner.py` | Extins cu `test_log_has_fallback_unsafe_field_optional`. |
| `README.md` | Stage 4 din "stub" la "implementat" + paragraf scurt despre ADMM + status table updated. |

### 2.3 Decizii arhitecturale cheie

- **`LocalMPC` rămâne O CLASĂ.** Toți params noi (`z_neighbors`, `dual_neighbors`, `rho`) sunt parametri Opti opționali — `rho=0` face termenul ADMM zero, comportament identic cu Jacobi. Structura `Opti` rămâne identică ⇒ warm-start cross-step și pre-alocarea slot-urilor de coliziune din Spec 1 rămân intacte.
- **`ADMMDistributedMPC` nu moștenește din `DistributedMPC`.** Compoziție: ține lista de `LocalMPC` (la fel ca `DistributedMPC`), dar `solve_step` are buclă internă de iterații cu update z/μ. Cele două scheme partajează `_classify_fallback` și `_fallback` ca module-level helpers.
- **`fallback_unsafe_count` e calculat pe predicție** (după roll-out fallback), nu pe state realizat: `unsafe` ⇔ ∃k a.î. `‖p_i(k) − c(k)‖ > r(k) + tol` SAU `∃j a.î. ‖p_i(k) − p_j_snapshot(k)‖ < d_safe − tol`.
- **Centralized nu se modifică structural.** Stage 4 îl folosește ca-i; `fallback_unsafe_count_per_step` rămâne `None` (nu există fallback la Centralized — IPOPT failure ⇒ runner raise).

## 3. Formulare matematică ADMM

### 3.1 Variabile

Per agent `i ∈ {0,…,n−1}`, orizont `k ∈ {0,…,N}`:

**Variabile primare locale (Opti — ca în Jacobi):**
- `x_i(k) ∈ ℝ⁶`, `u_i(k) ∈ ℝ³`, `ε_i(k) ≥ 0`, `δ_ij(k) ≥ 0`.

**Variabile de consens (ținute în orchestrator, NU în Opti):**
- `z_pair_e(k) ∈ ℝ³` — o variabilă de consens unică per muchie nesortată `e = {i, j} ∈ E`, shared între cei doi agenți. Reprezintă "poziția comună acceptată de ambii agenți pe orizont".
- `μ_ij(k) ∈ ℝ³` — dual multiplier per agent `i` pentru vecinul `j`. NU simetric (`μ_ij ≠ μ_ji` în general).

Implementare:
- `Z_pair[e, :, k] ∈ ℝ³` — tensor `(|E|, 3, N+1)` indexat de muchii ordonate canonic `(min(i,j), max(i,j))`.
- `M[i, j, :, k] ∈ ℝ³` — tensor `(n, n, 3, N+1)` cu slotul diagonal `j = i` neutilizat.

În slalom default `E` = toate perechile ⇒ `|E| = n(n-1)/2 = 6` la 4 agenți.

### 3.2 NLP local (per agent i, per iterație ADMM)

**Parametri Opti la fiecare iterație ADMM** (la `set_value`):
- `x_i(0)` — IC (constant pe toată iter-ele ADMM dintr-un step)
- `c_i(k)` — tube center (constant)
- `r(k)` — radius (constant)
- `z_pair(j, :, k)` — pentru fiecare vecin `j ∈ N(i)`, variabila de consens a muchiei `{i, j}`. **Se schimbă între iterații.**
- `μ_ij(:, k)` — pentru fiecare vecin `j ∈ N(i)`, multiplicatorul dual al lui `i` față de `j`. **Se schimbă între iterații.**
- `ρ` — scalar (constant pe toată simularea în Spec 2)
- `d_safe_j` — gating coliziune (Spec 1 — păstrat)

În cele ce urmează notăm `z_ij(k) := z_pair_{i,j}(k)` (notație asimetrică pentru lizibilitate, dar valoarea e simetrică: `z_ij = z_ji`).

**Cost:**

```
J_i = Σ_k u_i(k)ᵀ R u_i(k)                                                    # effort
    + w_path · Σ_k ‖p_i(k) − c_i(k)‖²                                          # path
    + w_form · Σ_{j: (i,j)∈E} Σ_k ‖(z_ij(k) − p_i(k)) − d_ij_nom‖²            # formation (vs consensus)
    + w_vel  · Σ_k ‖v_i(k)‖²
    + (terminal × 5 pentru path și form)
    + λ_tube  · Σ_k ε_i(k)                                                     # slack tub
    + λ_coll  · Σ_{j} Σ_k δ_ij(k)                                              # slack coliziune
    + (ρ/2)   · Σ_{j: (i,j)∈E} Σ_k ‖p_i(k) − z_ij(k) + μ_ij(k)/ρ‖²            # ADMM term
```

Termenul de formație folosește `z_ij` ca proxy pentru poziția vecinului `j` (în Jacobi era folosit `p_j_snap` direct — vezi §3.6 pentru relație). Termenul ADMM trage `p_i` spre `z_ij` corectat cu dual-ul propriu al lui `i`, închizând bucla de consens.

**Constrângeri:** identice cu Spec 1 (dinamică, input bounds, tub variabil, coliziune cu slot-uri pre-alocate). Niciuna nu se modifică.

### 3.3 Update z (primal, după ce toți agenții au rezolvat local)

Pentru fiecare muchie nesortată `(i, j) ∈ E`:
```
z_ij(k) ← (p_i_pred(k) + p_j_pred(k)) / 2  +  (μ_ji(k) − μ_ij(k)) / (2ρ)
```
Termenul `(μ_ji − μ_ij)/(2ρ)` apare din închiderea formulară standard ADMM cu doi termeni quadratici și constraint de egalitate. La inițializare `μ = 0` deci primul update e exact media. La convergență `μ_ij ≈ μ_ji` deci termenul corectiv se anulează.

### 3.4 Update dual (per agent, după update z)

```
μ_ij(k) ← μ_ij(k) + ρ · (p_i_pred(k) − z_ij(k))            # pentru fiecare j ∈ N(i)
```

### 3.5 Reziduuri și criteriu de stop

```
r_prim(iter) = max over (i, j, k) of  ‖p_i_pred(k) − z_ij(k)‖             # consensus mismatch
r_dual(iter) = max over (i, j, k) of  ρ · ‖z_ij_new(k) − z_ij_old(k)‖     # consensus drift
```

Stop dacă `r_prim < tol_prim` ȘI `r_dual < tol_dual`. Tipic: `tol_prim = 0.01 m`, `tol_dual = 0.1 m`.

### 3.6 Cross-step warm-start și relația cu Jacobi

**Warm-start.** La începutul fiecărui step de simulare:
- `z_ij(k)` se inițializează cu `z_ij_previous_step(k+1)` shifted by one; `z_ij(N) := z_ij_previous_step(N)` (repeat last).
- `μ_ij(k)` la fel.
- La primul step, `z_ij := (p_i(0) + p_j(0)) / 2` (media inițială a perechii broadcasted pe orizont), `μ := 0`.

**Relația cu Jacobi.** Cele două scheme **nu** sunt strict echivalente la ρ → 0. Jacobi folosește `p_j_snap` direct ca target în formation cost; ADMM folosește `z_ij = (p_i_pred + p_j_pred)/2` care e un consens simetric între cei doi agenți. Diferența:
- Jacobi vede vecinul *exact unde era la step-ul precedent*.
- ADMM vede vecinul *la consensul mediat în iterația curentă*.
La ρ = 0, termenul ADMM dispare, dar formation target-ul (z) tot diferă de snapshot-ul Jacobi. Echivalența asimptotică e doar în limită `ρ → 0` ȘI `iter = 1` ȘI `z := p_j_snap` (i.e., dacă forțăm z să fie snapshot-ul). Asta nu face parte din `ADMMDistributedMPC`; păstrăm formularea curată.

### 3.7 Valori inițiale (în `configs/default.yaml` sub `dmpc.admm`)

| Param | Valoare inițială | Comentariu |
|---|---|---|
| `max_iters` | `5` | upper-bound; tipic converge în 3-5 în tub larg |
| `rho` | `1.0` | tunabil; prea mic ⇒ convergență lentă; prea mare ⇒ over-conservative |
| `tol_prim` | `0.01` | m, deviation primal |
| `tol_dual` | `0.1` | m, drift consens |

## 4. Clasificare fallback și `fallback_unsafe_count`

### 4.1 Helper `_classify_fallback`

Module-level function în `mpc_dmpc.py`, folosit de ambele scheme.

```python
def _classify_fallback(
    x_pred: NDArray[np.float64],          # (6, N+1) — roll-out fallback al agentului i
    p_tube_i: NDArray[np.float64],        # (3, N+1) — centerline pe orizont
    r_tube: NDArray[np.float64],          # (N+1,)
    neighbor_preds: NDArray[np.float64],  # (n_other, 3, N+1) — snapshot vecini
    d_safe: float,
    tol: float = 1e-4,
) -> bool:
    """True dacă predicția fallback iese din tub SAU sparge d_safe față de snapshot."""
```

Logica:
- Tub: `np.any(np.linalg.norm(p_i - p_tube_i, axis=0) > r_tube + tol)` ⇒ unsafe.
- Coliziune: pentru fiecare vecin j, `np.any(np.linalg.norm(p_i - neighbor_preds[j], axis=0) < d_safe - tol)` ⇒ unsafe.

`tol = 1e-4` absoarbe noise numeric din roll-out (A,B aplicate la `u_shifted` produc small drift). Helper-ul nu privilegiază vecinii gated (graf complet în slalom default ⇒ irrelevant); folosește toți vecinii, evaluare conservatoare.

### 4.2 Integrare în `solve_step` (Jacobi și ADMM)

```python
try:
    u_first, x_pred, info_i = self.local_mpcs[i].solve(...)
    ...
except Exception:
    u_first, x_pred = self._fallback(i, x_i)
    fallback_count += 1
    if _classify_fallback(x_pred, p_tube_i, r_tube, neighbor_preds_all, self.d_safe):
        fallback_unsafe_count += 1
    solve_ms[i] = 0.0
```

**`neighbor_preds_all` = TOATE celelalte n−1 agente** (nu doar cei conectați prin `comm_graph`). Motivație: clasificarea trebuie să fie conservatoare — un fallback care intră în coliziune cu un agent gated de comm_graph e totuși fizic unsafe; doar că DMPC-ul nu vede pericolul. La Jacobi `neighbor_preds_all` = `snapshot` (vectorul plin de poziții pred la step t−1); la ADMM e `snapshot` din iter precedentă a aceluiași step.

Invariant by construction: `fallback_unsafe_count ≤ fallback_count`, ambele `∈ [0, n_agents]` per step.

### 4.3 Informații emise în `info` (per `solve_step`)

În plus față de Spec 1:
```python
info["fallback_unsafe_count"] = int(fallback_unsafe_count)
info["admm_iters"]            = int(iters_used)           # ADMM only
info["r_prim_final"]          = float(r_prim)             # ADMM only
info["r_dual_final"]          = float(r_dual)             # ADMM only
```

`fallback_count` rămâne neschimbat semantic (Spec 1 — orice fallback).

### 4.4 Logging în `SimulationLog`

Câmpuri noi opționale:
```python
fallback_count_per_step:        NDArray[np.int64] | None = None    # (T,)
fallback_unsafe_count_per_step: NDArray[np.int64] | None = None    # (T,)
admm_iters_per_step:            NDArray[np.int64] | None = None    # (T,)
```

Populate din `info` în `runner.run()`. Toate `None` pentru Centralized. `save_npz`: dacă None, skip key; la reload prin KPI driver, missing key ⇒ NaN coloana.

### 4.5 Backwards compat

`run_dmpc.py` (Spec 1) deja salvează `fallback_count` în `dmpc_extras.npz`. Spec 2 adaugă `fallback_unsafe_count_per_step` și (dacă scheme=admm) `admm_iters_per_step` în același `.npz`. Câmpurile vechi rămân.

## 5. KPI driver (Stage 4)

### 5.1 `simulation/kpi.py` (NOU)

Pure-function module — fără dep de filesystem/YAML.

```python
@dataclass
class ControllerKPI:
    label: str
    # Formation
    formation_dev_max: float
    formation_dev_mean: float
    formation_dev_rmse: float
    # Safety
    min_pairwise_dist: float
    tube_excursion_max: float           # max(tube_distance - r_tube, 0).max()
    # Compute
    solve_time_p50_ms: float
    solve_time_p95_ms: float
    solve_time_total_s: float
    # DMPC-specific (NaN pentru Centralized)
    fallback_count_total: float
    fallback_unsafe_count_total: float
    admm_iters_avg: float

def compute_kpi(log: SimulationLog, label: str) -> ControllerKPI:
    ...
```

Note:
- `formation_dev_rmse = sqrt(mean(formation_deviation**2))`.
- `tube_excursion_max` din `log.tube_distances` (max over agents) − `log.tube_radius_trajectory` (broadcastat), clipped la 0, max peste timp.
- Dacă `log.fallback_count_per_step is None` ⇒ NaN pe coloana respectivă.

### 5.2 `scripts/run_comparison.py` — pseudocod

```python
def main(config_path=DEFAULT_CONFIG) -> int:
    cfg = load_yaml(config_path)
    scenario = build_default_slalom(n_agents=cfg["formation"]["n_agents"])

    # Build shared infra (path, tube, dynamics, offsets, initial_states)
    # — factor-uit local; aceleași obiecte la toate 3 controllere

    runs = [
        ("centralized", lambda: _make_centralized(...)),
        ("dmpc_jacobi", lambda: _make_dmpc(scheme="parallel")),
        ("dmpc_admm",   lambda: _make_dmpc(scheme="admm")),
    ]

    logs: dict[str, SimulationLog] = {}
    kpis: list[ControllerKPI] = []

    for label, factory in runs:
        controller = factory()
        runner = SimulationRunner(controller, dynamics, tube, offsets, initial_states, ...)
        try:
            log = runner.run()
        except Exception as e:
            print(f"[{label}] failed: {e}", file=sys.stderr)
            kpis.append(_nan_kpi(label))
            continue
        logs[label] = log
        kpis.append(compute_kpi(log, label=label))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _emit_table_csv(kpis, OUTPUT_DIR / "comparison_kpi.csv")
    _emit_table_stdout(kpis)
    _emit_overlay_figure(logs, OUTPUT_DIR / "formation_deviation_overlay.png")
    _emit_side_by_side_animations(logs, tube, OUTPUT_DIR / "animation_3way")
    return 0 if all(k.formation_dev_max == k.formation_dev_max for k in kpis) else 1
```

Helper-i interni `scripts/run_comparison.py`:
- `_make_centralized(cfg, scenario, dynamics)` — factory pentru `CentralizedMPC` cu params din YAML.
- `_make_dmpc(cfg, scenario, dynamics, scheme)` — factory pentru `DistributedMPC` sau `ADMMDistributedMPC`.
- `_nan_kpi(label)` — construiește un `ControllerKPI` cu NaN pe toate câmpurile numerice (folosit la eșec catastrofic).
- `_emit_table_csv`, `_emit_table_stdout`, `_emit_overlay_figure`, `_emit_side_by_side_animations` — output helpers.

Note de design:
- **Acelaș `tube` object** la toate 3 (același `r_fn` + waypoints) ⇒ scenariu identic garantat.
- **Acelaș `initial_states`** la toate 3.
- **Determinism**: dt-based simulation; nicio randomness intrinsecă; nu setăm seed.
- **Eșec parțial:** dacă unul dintre runs aruncă, restul continuă; CSV-ul are NaN pe rândul eșuat; exit code 1.

### 5.3 Format tabel CSV

Header + 3 rânduri:
```csv
label,formation_dev_max,formation_dev_mean,formation_dev_rmse,min_pair_dist,tube_excursion_max,solve_time_p50_ms,solve_time_p95_ms,solve_time_total_s,fallback_count,fallback_unsafe_count,admm_iters_avg
centralized,0.123,0.045,0.067,0.612,0.000,15.4,42.1,4.32,,,
dmpc_jacobi,0.451,0.182,0.234,0.589,0.078,3.2,8.1,1.05,142,38,
dmpc_admm,0.198,0.089,0.118,0.601,0.012,18.6,45.3,5.21,12,0,3.4
```

Empty cells (`,,,`) la Centralized pentru DMPC-specific — pandas `read_csv` le interpretează ca NaN.

Stdout format (aliniat, no extra deps):
```
========================================================================
                Centralized      DMPC-Jacobi       DMPC-ADMM
formation max_dev       0.123          0.451           0.198   m
formation mean_dev      0.045          0.182           0.089   m
formation RMSE          0.067          0.234           0.118   m
min pair dist           0.612          0.589           0.601   m  (d_safe=0.6)
tube excursion max      0.000          0.078           0.012   m
solve time p50           15.4            3.2            18.6   ms
solve time p95           42.1            8.1            45.3   ms
solve time total          4.3            1.1             5.2   s
fallback (total)            —            142              12
fallback unsafe             —             38               0
admm iters avg              —              —             3.4
========================================================================
```

### 5.4 Figură overlay

Single `formation_deviation_overlay.png`:
- x-axis: `t [s]`, y-axis: `formation_deviation [m]`
- 3 line plots (Centralized, Jacobi, ADMM) — colors `C0, C1, C2`
- Shaded background bands la zonele unde `r_tube_trajectory < 0.7` (strangulări) — gri deschis
- Title cu max values per controller

### 5.5 Animații side-by-side

În modul nou `viz/multi_animator.py`:
```python
def make_side_by_side_3d(
    logs: dict[str, SimulationLog],
    tube: VirtualTube,
    output_path: Path,
    fps: int = 20,
    decimate: int = 1,
) -> None:
    """3 subploturi 3D side-by-side, axe partajate, animație sincronizată."""

def make_side_by_side_2d(
    logs: dict[str, SimulationLog],
    tube: VirtualTube,
    output_path: Path,
    fps: int = 20,
    decimate: int = 1,
) -> None:
    """Echivalent 2D."""
```

Sub-figures partajează `tube` (singurul scenariu rulat) și folosesc același decimate. Title per subfigure = label.

## 6. Config & edge cases

### 6.1 Schimbări în `configs/default.yaml`

Sub-bloc nou `dmpc.admm`; restul din Spec 1 neschimbat.

```yaml
dmpc:
  scheme: "parallel"     # "parallel" | "admm"; default rămâne Jacobi pentru back-compat
  comm_radius: 5.0
  max_iters: 5           # DEPRECATED — folosit nicăieri în Spec 1, păstrat pentru back-compat
  admm:                  # NOU
    max_iters: 5
    rho: 1.0
    tol_prim: 0.01       # m
    tol_dual: 0.1        # m
```

### 6.2 `scripts/run_dmpc.py` modificări

Adaug CLI flag `--scheme {parallel,admm}` (override pe YAML).

```python
def main(config_path=DEFAULT_CONFIG, scheme_override: str | None = None) -> int:
    cfg = load_yaml(config_path)
    scheme = scheme_override or cfg["dmpc"].get("scheme", "parallel")
    if scheme == "parallel":
        dmpc = DistributedMPC(...)
    elif scheme == "admm":
        admm_cfg = cfg["dmpc"]["admm"]
        dmpc = ADMMDistributedMPC(
            ...,  # aceleași params ca DistributedMPC
            max_iters=admm_cfg["max_iters"],
            rho=admm_cfg["rho"],
            tol_prim=admm_cfg["tol_prim"],
            tol_dual=admm_cfg["tol_dual"],
        )
    else:
        raise ValueError(f"Unknown scheme: {scheme}")
    ...
```

`if __name__ == "__main__":` adaugă argparse pentru `--scheme`.

### 6.3 Edge cases

| ID | Situație | Mitigare |
|----|---|---|
| EC-1 | Toți agenții IPOPT failure într-o iter ADMM | Per iter, fallback per agent (la fel ca Jacobi). Dacă toți cad în toate iter, predicția consensus rămâne din iter precedentă; runner continuă; fallback_count crește. |
| EC-2 | `max_iters` hit cu reziduuri mari | Log warning în `info["admm_residuals_warn"] = True`, continuă cu predicția din ultima iter. KPI driver vede `admm_iters_avg = max_iters`. |
| EC-3 | `ρ → 0` (user setează prost) | `rho < 1e-6` ⇒ raise `ValueError` la construcția `ADMMDistributedMPC` (împărțim cu ρ în formula z update). |
| EC-4 | Centralized eșuează catastrofic în Stage 4 | KPI driver prinde excepția per `runner.run()`, emite NaN pe rândul respectiv, continuă cu restul, exit code 1. |
| EC-5 | Animation side-by-side fără ffmpeg | Helper prinde `FileNotFoundError`, log warning, skip animation; tabel + overlay PNG totuși emise. |
| EC-6 | Predicție fallback pe agent fără vecini conectați | `_classify_fallback` cu `neighbor_preds` empty array — bucla pe j nu rulează, doar tube check. Funcționează by construction. |
| EC-7 | `admm_iters` la Centralized în CSV | Coloana e empty string (CSV) / NaN (CSV→pandas). Stdout: `—`. |
| EC-8 | Warm-start `z, μ` la primul step | Inițializare: `z_pair := (p_i(0) + p_j(0))/2` broadcasted pe orizont, `μ := 0`. |

### 6.4 Compatibilitate cu run-urile existente

- `run_dmpc.py` cu YAML default ⇒ Jacobi (`scheme: "parallel"`) ⇒ comportament identic Spec 1.
- `run_dmpc.py --scheme admm` ⇒ ADMM nou.
- `run_centralized.py` neschimbat.
- Toate testele din Spec 1 trec.

## 7. Strategie de testare

### Nivel 1 — Unit tests (rapid, în `make test`)

**`tests/test_kpi.py` (NOU)** — testează `compute_kpi` pe input cunoscut:
- `test_compute_kpi_centralized_log` — input log sintetic (formation_deviation fixă, fallback fields = None) ⇒ output NaN pe DMPC-specific.
- `test_compute_kpi_dmpc_log` — input cu `fallback_count_per_step=[2,3,0]`, `fallback_unsafe_count_per_step=[1,1,0]` ⇒ totals 5 și 2.
- `test_compute_kpi_tube_excursion` — input cu tube_distance > r_tube pe câteva steps ⇒ excursion_max corect.
- `test_compute_kpi_rmse_vs_mean` — log cu deviation `[0, 0, 1, 1]` ⇒ mean=0.5, RMSE=0.707.
- `test_compute_kpi_p50_p95_solve_time` — solve_times_ms cunoscute ⇒ percentile corecte.

**`tests/test_classify_fallback.py` (NOU)**:
- `test_safe_when_inside_tube_and_apart` — x_pred în tub, vecini departe ⇒ False.
- `test_unsafe_when_tube_excursion` — predicția iese din tub la un k ⇒ True.
- `test_unsafe_when_collision_breach` — predicția intră în d_safe față de un snapshot vecin ⇒ True.
- `test_safe_with_no_neighbors` — neighbor_preds empty array ⇒ doar tube check.
- `test_tolerance_absorbs_numeric_noise` — predicție la `r + 1e-6` cu `tol=1e-4` ⇒ False (safe).

**`tests/test_dmpc_admm.py` (NOU)**:
- `test_admm_builds_without_error`
- `test_admm_rejects_rho_zero` — `rho < 1e-6` ⇒ ValueError.
- `test_admm_one_step_constant_tube` — tub larg, agenți în nominal ⇒ u finite, fallback=0, admm_iters ≤ max_iters.
- `test_admm_warm_start_z_mu_first_step` — primul step inițializează `z_ij` la media perechii, `μ=0`.
- `test_admm_stays_finite_with_small_rho` — cu `rho=1e-3`, predicțiile rămân finite și fără NaN pe un step simplu (nu testăm echivalență cu Jacobi — vezi §3.6).
- `test_admm_residuals_decrease_over_iters` — instrumentez `solve_step` cu hook care înregistrează r_prim, r_dual pe iter; assert că `r_prim[end] ≤ r_prim[0]` (nu impunem monotonie strictă).
- `test_admm_logs_admm_iters_in_info` — info["admm_iters"] e prezent și pozitiv.

**Extinderi pe teste existente:**
- `tests/test_dmpc_slalom.py` — adaug `test_dmpc_logs_fallback_unsafe_count` (prezență + invariant ≤ fallback_count).
- `tests/test_runner.py` — adaug `test_log_has_fallback_unsafe_field_optional` (default None pentru Centralized; populat pentru DMPC).

### Nivel 2 — Component tests

**`tests/test_dmpc_admm_closed_loop.py` (NOU)**:
- `test_admm_holds_formation_in_wide_tube` — log fără strangulări ⇒ `formation_dev_max < 0.05` și `fallback_count_total == 0`.
- `test_admm_compresses_in_strangulation` — vârf de deviation în fereastra corectă.
- `test_admm_safe_in_strangulation` — `fallback_unsafe_count_total ≤ 1` pe slalom default (tolerant).
- `test_admm_outperforms_jacobi_on_max_dev` — pe slalom mic (2s, 1 strangulare), assert `admm.formation_dev_max < jacobi.formation_dev_max + 1e-2`.

### Nivel 3 — Integration tests (`make test-slow`)

**`tests/test_comparison_integration.py` (NOU, `@pytest.mark.slow`)** — Stage 4 e2e:
- `test_run_comparison_emits_csv_with_three_rows` — CSV are 3 rânduri + header.
- `test_run_comparison_csv_has_nan_for_centralized_dmpc_fields` — coloanele DMPC-specific la Centralized sunt empty/NaN.
- `test_run_comparison_admm_at_most_jacobi_max_dev` — ADMM `formation_dev_max ≤ Jacobi + 5%` (tolerant).
- `test_run_comparison_produces_overlay_figure` — PNG există și size > 10KB.
- `test_run_comparison_produces_side_by_side_animation` — skip dacă `ffmpeg` lipsește; altfel mp4 există.

### Ce NU testăm
- Valoarea exactă a `formation_dev` la fiecare step pe ADMM (depinde de tuning).
- ADMM optimality (nu testăm `ADMM ⟶ centralized cu max_iters→∞`).
- Animation visual content (doar prezență + dimensiune).
- Performanță absolută p50/p95 (variază pe mașini).

### Make targets
Nicio modificare. `make test` și `make test-slow` rămân.

## 8. Livrabile & out of scope

### 8.1 Definition of done

**Cod:**
- `_classify_fallback` în `mpc_dmpc.py`, folosit de Jacobi și ADMM.
- `ADMMDistributedMPC` în `mpc_dmpc.py` — round-robin sync, max_iters cu early-stop pe reziduuri, ρ fix, warm-start cross-step pe z/μ.
- `LocalMPC` extins cu params opționali ADMM (ρ=0 ⇒ termen zero).
- `SimulationLog` cu câmpurile opționale `fallback_count_per_step`, `fallback_unsafe_count_per_step`, `admm_iters_per_step`.
- `simulation/kpi.py` cu `ControllerKPI` + `compute_kpi`.
- `viz/multi_animator.py` cu helperi `make_side_by_side_3d` și `make_side_by_side_2d`.
- `scripts/run_comparison.py` ne-stub.
- `scripts/run_dmpc.py` cu CLI flag `--scheme {parallel,admm}` și logging extins.
- `configs/default.yaml` cu blocul `dmpc.admm` (`scheme` rămâne `"parallel"` ca default).

**Teste:**
- Toate testele unit + component din §7 pass.
- `make test` rămâne < 30s.
- `make test-slow` < ~5 min.

**Documentare:**
- README updated: Stage 4 din "stub" la "implementat" + paragraf scurt despre ADMM + status table.

**Demo:**
- `make run-comparison` rulează end-to-end fără erori, scoate fișierele așteptate în `outputs/comparison/`.

### 8.2 Out of scope (explicit) — defer

| Topic | De ce defer |
|---|---|
| Adaptive ρ (Boyd-style) | Spec 2 stabilește baseline cu ρ fix; adaptive e îmbunătățire incrementală. |
| Comm topology dinamică / graf intermitent | Slalom default folosește graf complet. Necesită scenarii noi. |
| Agenți heterogeni (mass / u_max diferite) | Spec 1 deja a presupus omogenitate. |
| Robust MPC / disturbance | Nu există model de noise în Spec 1-2. |
| Sweep peste `max_iters` ADMM ca experiment | E tuning, nu produs. Manual ad-hoc dacă-i nevoie. |
| Multirotor 12-state | Stub deja prezent. Schimbare orthogonală. |
| Async ADMM | Mult mai complex; nu adaugă insight în slalom static. |
| `.npz` sub-loguri per controller în `outputs/comparison/` | Nu salvăm — animations sunt randate din log în memorie. Pentru debug individual, `run_centralized.py` / `run_dmpc.py` separat. |

### 8.3 Risk register

| Risk | Probabilitate | Mitigare |
|---|---|---|
| ADMM nu converge cu ρ=1.0 în strangulări (oscilații) | Mediu | Tunăm ρ ∈ {0.5, 1.0, 2.0, 5.0}; testul `test_admm_outperforms_jacobi_on_max_dev` dă semnal. Dacă eșuează ⇒ follow-up adaptive ρ. |
| ADMM solve time > Centralized (max_iters × LocalMPC > 1 × Centralized) | Mare la 4 agenți | În natura ADMM; KPI tabelul arată explicit. Acceptat ca tradeoff. |
| `_classify_fallback` clasifică totul ca unsafe (toleranțe prea strânse) | Mic | `tol=1e-4` larg; testat explicit. |
| CSV / animation side-by-side fail în CI fără ffmpeg | Mediu | Skip explicit cu warning. |
| `dmpc.max_iters` legacy creează ambiguitate cu `dmpc.admm.max_iters` | Mic | Comentariu deprecated în YAML; nu citim `dmpc.max_iters` nicăieri. |

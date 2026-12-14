# Setup progress (copy of the setup guide §10.5)

Ticked items are done and verified by the named tests or files. Notes in *italics*.

**M1 — Repo ready**
- [x] 1.1 New GitHub repo created (original untouched)
- [x] 1.1 `pyproject.toml`, `uv.lock`, `Makefile`, `.gitignore`, pre-commit
- [x] 1.1 `paths.py`, `logging.py`, `__init__.py` with `__version__`
- [x] 1.1 CI matrix (2 OS × 2 Python) + torch job green *(GitHub Actions on the setup branch)*
- [x] 1.12 `docs/legacy_audit.md` with L1–L14, original repo commit SHA

**M2 — Configs + builder**
- [x] 1.2 Pydantic models with `extra="forbid"`, cross-field validators
- [x] 1.2 12 negative config tests
- [x] 1.3 `covid.yaml` (SEIRS + counter)
- [x] 1.3 `flu.yaml` (SIRS + seasonal)
- [x] 1.3 `dengue.yaml` (SEIR-SEI with births/deaths)
- [x] 1.3 `countries.yaml` with weather points for all configured countries
- [x] 1.3 `load_disease_config`, `load_all_diseases`, `load_countries`, `config_hash`
- [x] 1.4 `NumpyBackend`, `TorchBackend`, `get_backend`, lazy torch import
- [x] 1.5 `ParameterSpec` with pack/unpack/bounds/with_overrides + round-trip property test
- [x] 1.6 Transmission registry: `constant`, `seasonal`
- [x] 1.6 Rate registry: `linear`, `force_of_infection`, `group_inflow` with required-arg checks
- [x] 1.6 `build_model`, `CompartmentModel.rhs/flows/rhs_numpy/initial_state/describe`
- [x] 1.6 Reference-equation tests for all three diseases (T-BLD-1)
- [x] 1.6 Conservation, batch, torch parity + gradcheck
- [x] 1.6 Toy fourth-disease test (NFR-9)
- [x] Integration: T-DYN-1 … T-DYN-7 pass

**M3 — Data contract**
- [x] 1.7 `weekly.py` with all edge-case and property tests
- [x] 1.8 `schema.py`: observation/covariate schemas, validators, `filter_as_of`, `DropReport`
- [x] 1.8 `docs/standard_format.md` + doc-drift test
- [x] 1.9 `RawCache` with manifest, offline mode, retries, atomic writes, integrity errors

**M4 — Loaders**
- [x] 1.10 Fixtures (real headers, synthetic values) for OWID, FluNet, OpenDengue, FluView
- [x] 1.10 `owid_covid.py`: observations, covariates, populations
- [x] 1.10 `flunet.py`: per-country fetch, origin-source aggregation, sentinel option
- [x] 1.10 `opendengue.py`: pinned release, weekly filter, mid-week mapping, duplicate resolution
- [x] 1.10 `fluview.py` (stretch; excluded from the default build per Q-5)
- [x] 1.10 `finalize_observations` shared post-processing
- [x] 1.11 `calendar.py` week-of-year sin/cos
- [x] 1.11 `weather.py` Open-Meteo, weighted points, NaN renormalization
- [x] Leakage tests T-LEAK-1/2/3 pass

**M5 — Panel + coverage**
- [x] 1.13 `build_panel` → `panel.parquet`, `covariates.parquet`, `populations.parquet`, `panel_metadata.json`
- [x] 1.13 Byte-identical rebuild (T-REPRO-1)
- [x] 1.14 `reports/coverage.md` generated and committed; disease configs' `countries` updated *(all-three set BRA, COL, PER)*
- [x] 1.14 India dengue decision recorded (Q-2) *(docs/data_sources.md, docs/decisions.md)*
- [x] 1.15 CLI `build-data`, `coverage`, `show-model` with exit codes
- [x] 1.15 README (install, data, test, add-a-disease, licenses)
- [x] Benchmarks B-1, B-2, B-4 recorded in `docs/benchmarks.md`
- [x] `docs/data_sources.md` written (§7.1 + known lags + licenses)
- [x] Definition of Done (§11) reviewed item by item (table below)

## Definition of Done (§11), checked 2026-12-11

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | New repo; original untouched | ✅ | Covid-Spread-SIR-Modeling head still `b617b50` (2025-03-21) |
| 2 | Clean clone: sync, lint, test exit 0 | ✅ | Fresh clone of the setup branch: ruff, ruff format, mypy (strict for models + schema) clean; 159 passed, 8 torch skipped |
| 3 | CI green on `main` | ✅ | Run 48750894996: ubuntu/macos × 3.11/3.12 + torch job all green |
| 4 | Offline suite < 60 s | ✅ | 167 tests in 20 s (16 s warm in a fresh clone; 55 s on the very first cold run) |
| 5 | Coverage ≥ 90% (models, data) | ✅ | 96% overall; models 98–100%, data 73–100% per file (coverage.py 73%, rest ≥ 94%) |
| 6 | Three disease YAMLs, plan's models | ✅ | `show-model`: covid SEIRS (4 + 1 counter), flu SIRS seasonal, dengue 7 compartments + 1 counter, 10 transitions |
| 7 | countries.yaml covers all configured countries | ✅ | 9 countries, 4–7 weather points each |
| 8 | One builder; no disease names in models | ✅ | `grep -rE "covid\|flu\|dengue" src/epiforecast/models/` → no matches |
| 9 | T-BLD-1/2/8, T-DYN-1…7 | ✅ | pass (T-DYN-3, T-DYN-7 adjustments in `docs/decisions.md`) |
| 10 | Toy fourth disease | ✅ | T-BLD-9 with `tests/fixtures/toy_disease.yaml` |
| 11 | Format documented, doc-drift test | ✅ | `docs/standard_format.md`, `test_schema.py` drift test |
| 12 | Validation in every loader and on artifacts | ✅ | `finalize_observations`, `build_panel` |
| 13 | `make data`: 3 diseases, ≥ 3 locations, ≥ 104 ok weeks | ✅ | covid 9 locations, flu 9, dengue 4; BRA/COL/PER qualify for all three |
| 14 | Six covariates for every location | ✅ | `covariates.parquet` (NaN where sources end) |
| 15 | MANIFEST.json committed with SHA-256 | ✅ | `data/raw/MANIFEST.json` |
| 16 | `make data-offline` byte-identical | ✅ | Same SHA-256 for all 4 files after online build, offline rebuild, and offline rebuild in a fresh clone |
| 17 | All §8.2–8.4 tests; network tests run once | ✅ | 5 live tests passed 2026-12-11 (`docs/data_sources.md`) |
| 18 | T-LEAK-1/2/3 | ✅ | pass |
| 19 | Legacy audit L1–L14 | ✅ | `docs/legacy_audit.md` |
| 20 | coverage.md committed, configs match | ✅ | Qualifying set BRA, COL, PER; MEX/IND extras explained in `dengue.yaml` comment and docs |
| 21 | Appendix A answered or deferred | ✅ | `docs/decisions.md` table (Q-8 → learned baselines, Q-9 → ablations) |
| 22 | README instructions work on a fresh clone | ✅ | Fresh clone: install, lint, test, offline rebuild all reproduce |

# Physics baselines progress (plan weeks 3–4)

Scope from the plan: *fix the original SIR issues, add a reporting rate ρ, fit each disease's model
with `solve_ivp` + `least_squares`*, plus the open decisions in §12.3 of the setup guide (answered
in `docs/decisions.md`, "Physics baselines" section).

- [x] Observation model `ρ · N · Δcounter` per week (`fitting/problem.py`), T-FIT-1
- [x] Legacy L6, L7, L11 fixed and verified (T-FIT-2, T-FIT-3, T-FIT-6, T-FIT-7; `docs/legacy_audit.md`)
- [x] Fitted initial state from config seeds (`configs/fitting.yaml`, `initial_state`)
- [x] Losses: sqrt (default), log1p, Poisson deviance, T-FIT-9
- [x] Multi-start `least_squares` (Latin hypercube, grid starts for phases and seeds), deterministic, T-FIT-15
- [x] Known parameters recovered from noisy synthetic data (COVID T-FIT-8, flu phase T-FIT-10, dengue T-FIT-11)
- [x] Causal fits: data after a window cannot change it (T-FIT-13); `forecast()` for the backtest (T-FIT-14)
- [x] Runner, report, figures, `epiforecast fit` / `make fit` (T-FIT-RUN-1/2)
- [x] Real fits: 191 fits (COVID 72, flu 70, dengue 49) in `reports/fits/README.md`; 15 windows skipped
  (COVID after reporting stopped in mid-2023; dengue years with no weekly data in PER 2015 and MEX)
- [x] Flu importation term added after the first run (decision entry)
- [x] Lint clean; 197 tests pass offline; `epiforecast.fitting` 98% line coverage; CI green

## What the fits show (2026-12-11 snapshot)

| disease | windows | fits | median R² (log counts) | median rel. MAE | 4-wk forecast MAE / naive | fits beating naive |
|---|---|---:|---:|---:|---:|---:|
| COVID | 12-week rolling | 72 | 0.85 | 0.11 | 1.37 | 34% |
| flu | yearly | 60 | 0.81 | 0.23 | 1.13 | 31% |
| flu | multi-season | 10 | 0.45 | 0.47 | 1.14 | 40% |
| dengue | yearly | 41 | 0.90 | 0.10 | 1.04 | 46% |
| dengue | multi-season | 8 | 0.37 | 0.62 | 0.90 | 67% |

1. **Inside a window the mechanistic models fit well** (R² 0.8–0.9 on log counts for short windows).
2. **Out of the window they are worse than naive most of the time.** A fitted epidemic curve keeps
   its growth or decline, so it overshoots at turning points (see the dashed lines in the COVID and
   flu figures). This is the gap the neural ODE targets: β(t) learned from inputs instead of
   constant.
3. **One parameter set across several seasons explains the average season, not the year-to-year
   differences** (multi-season R² 0.4 flu, 0.4 dengue). Dengue's multi-season fits still beat naive
   4 weeks ahead more often than not, because they know the seasonal timing.
4. **ρ is weakly identified** against the immune share at the window start; individual ρ values
   (some at bounds) should not be read as reporting rates. Predictions are what is evaluated.

Full run: ~12 min of wall time on 8 workers when the machine is idle (`make fit`).

# Backtest progress (evaluation, plan week 5)

Scope from the plan: *rolling backtest (1–4 weeks ahead), MAE / MASE / interval coverage, results
by wave phase and by disease, no data leakage*. Choices in `docs/decisions.md` ("Backtest").

- [x] Rolling-origin backtest on as-of data (`evaluation/backtest.py`), horizons 1–4,
  `configs/backtest.yaml`; COVID weekly origins, flu and dengue every 4 weeks
- [x] Models: naive, seasonal naive (flu, dengue), the physics baseline refitted at every origin
- [x] Metrics: MAE (counts, per location), MASE (origin-dated scale), relative MAE vs naive,
  share beating naive, on a common set of cells (`evaluation/metrics.py`)
- [x] Split-conformal 50% / 95% intervals from past errors, coverage and width
  (`evaluation/intervals.py`)
- [x] Wave-phase labels (growth, peak, decline, low) and results by phase (`evaluation/phases.py`)
- [x] Leakage tests T-EVAL-1/2/3 (spy forecaster, future-corruption invariance incl. physics,
  guard), causal intervals and MASE scales; 16 tests in `tests/unit/test_evaluation.py`
- [x] Report, figures, `epiforecast backtest` / `make backtest`, `--rescore`, progress lines
- [x] Full run: 41,040 forecast rows (COVID 9 × 188 origins, flu 9 × 207, dengue 3 × 143) in
  `reports/backtest/`; 136 of 3,984 physics origins had no usable fit window
- [x] Lint clean; 213 tests pass offline (~50 s); CI green

## What the backtest shows (2026-12-11 snapshot)

Relative MAE = geometric mean over locations of MAE / naive MAE (< 1 beats naive).

| disease | physics rel. MAE h=1 | h=4 | seasonal naive h=1 | h=4 | physics beats naive | physics 50% / 95% coverage |
|---|---:|---:|---:|---:|---:|---:|
| COVID | 1.28 | 2.07 | – | – | 44% | 0.44 / 0.90 |
| flu | 1.36 | 1.86 | 3.33 | 1.42 | 42% | 0.51 / 0.94 |
| dengue | 1.47 | 1.23 | 6.45 | 2.49 | 38% | 0.46 / 0.91 |

1. **Naive is the strongest baseline at every horizon for every disease.** Physics wins 38–45% of
   individual forecasts but its misses are larger, so its MAE is 1.2–2.1× naive. This confirms
   the physics fits' out-of-window check on every origin and all 9 countries.
2. **The physics gap grows with horizon for COVID and flu**, not for dengue, where physics is
   closest to naive (1.14 at 3 weeks) and beats seasonal naive at every horizon.
3. **Turning points are the failure.** COVID physics ties naive during growth (1.02) and in low
   stretches (1.03) but is 2.55× worse in declines and 1.45× at peaks: a constant-β fit keeps the
   last trend going. Flu physics is worst at peaks (1.99). This is the case for β(t) learned from
   inputs in the neural ODE.
4. **Seasonal naive is weak**: year-to-year differences in timing and size are too large; it only
   approaches naive for flu at 4 weeks.
5. **Conformal intervals are calibrated on average** (50%: 0.44–0.51, 95%: 0.88–0.95) but too
   narrow in low phases (physics 95% coverage 0.85 COVID, 0.75 dengue), because errors are pooled
   over phases and locations. Later models get the same intervals, so the comparison stays fair.
6. **Mean MASE is outlier-heavy** (COVID peaks reach MASE 40 for naive, because the scale comes
   from quieter history); relative MAE is the headline comparison.
7. **COVID-era flu** (2020–2021) produced a few extreme physics forecasts (BRA up to 3·10⁶ against
   observed near zero); they are included, not filtered.

Full run: ~1 h 55 min on 8 workers (`make backtest`); re-scoring saved forecasts takes ~20 s
(`epiforecast backtest --rescore`).

# Learned baselines progress (plan week 6)

Scope from the plan: *naive, physics only, LightGBM, LSTM, PatchTST, Chronos / TimesFM
(zero-shot)*. Choices in `docs/decisions.md` ("Learned baselines").

- [x] Naive and physics only: from the backtest, rows reused unchanged
- [x] LightGBM, LSTM, PatchTST: global per disease, retrained every 13 (COVID) or 26 (flu,
  dengue) weeks on the as-of panel, log-change targets, L1 loss, direct 1–4-week heads
  (`evaluation/windows.py`, `evaluation/learned.py`)
- [x] Chronos-3 small and TimesFM 2.5 200M, zero-shot median forecasts on CPU
- [x] All plugged into the backtest (`GlobalJob` in `evaluation/backtest.py`): same
  origins, horizons, MASE / relative MAE, conformal intervals, wave phases and common set
- [x] Leakage tests for global jobs (T-EVAL-1 spy, T-EVAL-2 future corruption for every new model,
  zero-shot step alignment); 14 tests in `tests/unit/test_baselines.py` (marker `baselines`,
  new CI job)
- [x] `epiforecast backtest --models ...` keeps saved rows of other models; `make baselines`
- [x] Full run: 120,720 forecast rows; common set unchanged from the first backtest (COVID 6,250, flu 7,188,
  dengue 1,612 cells per model); the new models miss only where naive misses (stale data)
- [x] Lint clean; 235 tests pass offline with the baselines extra (~60 s)

## What the backtest shows (2026-12-12 snapshot)

Relative MAE vs naive (geometric mean over locations, < 1 beats naive), all horizons:

| model | COVID | flu | dengue | COVID h=1 / h=4 | flu h=1 / h=4 | dengue h=1 / h=4 |
|---|---:|---:|---:|---:|---:|---:|
| physics | 1.77 | 1.62 | 1.23 | 1.28 / 2.07 | 1.36 / 1.86 | 1.47 / 1.23 |
| lightgbm | 0.92 | 0.78 | 0.82 | 0.83 / 0.99 | 0.80 / 0.76 | 0.94 / 0.81 |
| lstm | 1.06 | 0.90 | 0.81 | 0.94 / 1.10 | 0.88 / 0.92 | 0.94 / 0.78 |
| patchtst | 1.43 | 0.91 | 0.90 | 1.02 / 1.80 | 0.90 / 0.91 | 1.04 / 0.89 |
| chronos | 0.83 | **0.73** | **0.71** | 0.77 / 0.85 | 0.78 / 0.71 | 0.75 / 0.71 |
| timesfm | **0.77** | 0.80 | 0.80 | 0.70 / 0.78 | 0.85 / 0.77 | 0.83 / 0.81 |

1. **The zero-shot foundation models are the strongest baselines**: TimesFM for COVID (23% below
   naive's MAE), Chronos for flu and dengue (27–29% below). They beat naive at every horizon for
   every disease, without seeing any of our data in training.
2. **LightGBM is the best model trained here** (8–22% below naive) and close to the foundation
   models for flu. The LSTM beats naive for flu and dengue but not COVID; PatchTST is the weakest
   learner, worst on COVID at 4 weeks (1.80), where 13-week refits leave it little data early on.
3. **Physics only is now the weakest model** apart from seasonal naive, for every disease.
4. **Peaks stay hard for everyone**: at peaks the best models are only 7–13% better than naive and
   several are worse; the foundation models gain most in declines (COVID TimesFM 0.60, flu Chronos
   0.58) and low stretches, exactly where constant-β physics failed.
5. **Intervals stay calibrated** (50%: 0.41–0.52, 95%: 0.86–0.95); the foundation models are a bit
   under-covered for COVID (95%: 0.86–0.88).
6. **The bar for the neural ODE**: a physics-informed model has to reach about 0.75 (COVID) and 0.7 (flu,
   dengue) relative MAE to beat the best baseline. Caveat: the foundation models may have seen
   these public series in pretraining (decisions.md).

Full baseline run: ~9.5 min on 8 workers (`make baselines`, 56 CPU-minutes; Chronos on flu is the
longest single job, ~9 min). The full `make backtest` (all models) is about 2 h because of physics.

# Physics-informed models progress (plan weeks 7–9)

Scope from the plan: *PINN (reference), neural ODE with β = NN(inputs) (main model), hybrid
(optional). COVID first, then flu and dengue via config.* Choices in `docs/decisions.md`
("Physics-informed models").

- [x] `neural` transmission kind; every disease's config ODE runs with β supplied by a network
  (`physics_informed/spec.py`), no disease-specific code
- [x] Neural ODE (`physics_informed/neural_ode.py`): GRU encoder → initial state + β(t) =
  NN(h, t, time of year) → torchdiffeq RK4 → change in weekly incidence; global per disease,
  retrained in the learned baselines' blocks; inputs COVID stringency + vaccination, flu temperature + time
  of year, dengue temperature + rainfall + time of year (as of the cutoff only)
- [x] COVID first (2 min run), then flu and dengue by config only
- [x] PINN reference (`physics_informed/pinn.py`): fitted per location and origin; `pinn` (ODE
  rollout from the PINN's end state) and `pinn_extrap` (the network extrapolated)
- [x] Covariates joined onto the panel before the as-of cut; T-EVAL-2 corrupts covariates too
- [x] Settings chosen on development periods only; the report scores dev and test separately
- [x] 15 new tests in `tests/unit/test_physics_informed.py` (solver vs LSODA, adjoint = backprop,
  flat start, covariate windows, leakage, PINN recovers a synthetic β, end to end)
- [x] Full run: 168,528 forecast rows; common set unchanged (COVID 6,250, flu 7,188, dengue
  1,612 cells per model)
- [ ] Hybrid model: not built (first in the plan's cut order)

## What the backtest shows (2026-12-12 snapshot)

Relative MAE vs naive (geometric mean over locations, < 1 beats naive), all horizons, with the
best learned baselines:

| model | COVID | flu | dengue | COVID test | flu test | dengue test |
|---|---:|---:|---:|---:|---:|---:|
| lightgbm (best trained baseline) | 0.92 | 0.78 | 0.82 | 0.88 | 0.78 | 0.78 |
| chronos | 0.83 | **0.73** | **0.71** | 0.80 | **0.72** | **0.69** |
| timesfm | **0.77** | 0.80 | 0.80 | **0.75** | 0.80 | 0.79 |
| **neural_ode** | 0.89 | 0.84 | 0.77 | 0.83 | 0.81 | 0.73 |
| pinn | 1.64 | 2.76 | 1.53 | 1.87 | 2.87 | 1.54 |
| pinn_extrap | 0.87 | 1.29 | 1.39 | 0.83 | 1.28 | 1.40 |

"Test" = origins after the development period (COVID from 2021-07, flu from 2015, dengue from
2017), which played no part in any choice.

1. **The neural ODE does not beat the foundation models.** Its error is 8–16% higher than the best zero-shot
   model for each disease (COVID 0.89 vs TimesFM 0.77, flu 0.84 vs Chronos 0.73, dengue 0.77 vs
   Chronos 0.71). Caveat from the learned baselines: those models may have seen these public series in
   pretraining.
2. **It is the best model trained here for COVID and dengue**, beating LightGBM (COVID 0.89 vs
   0.92, test 0.83 vs 0.88; dengue 0.77 vs 0.82), the LSTM and PatchTST, and it beats constant-β
   physics everywhere by a wide margin (COVID 0.89 vs 1.77). For flu it is behind LightGBM (0.84
   vs 0.78), mostly at 4 weeks (0.88 vs 0.76) and at peaks (1.09).
3. **Where physics failed, the neural ODE mostly fixes it**: in COVID declines it goes from 2.55
   (physics) to 0.78, and in low stretches it is the best COVID model (0.55). Growth is its weak
   phase for COVID (1.08): a time-varying β still has to be predicted from the past.
4. **Data-starved early COVID is hard**: on the COVID development period (first year) it is worse
   than naive (1.26), as are all trained models (LightGBM 1.13).
5. **The PINN reference is poor as a forecaster, but not in the textbook way.** Running the ODE on
   from the PINN's end state with β held (`pinn`) is worse than constant-β physics for flu (2.76)
   and as bad for COVID (1.64): β at the window edge is the least constrained value. The network's
   own extrapolation (`pinn_extrap`) is much better for COVID (0.87, close to the neural ODE)
   because the tanh network continues the recent trend smoothly, but fails for the seasonal
   diseases (flu 1.29, dengue 1.39), where it cannot turn a season around.
6. **Intervals stay calibrated** for the new models (50%: 0.45–0.51, 95%: 0.91–0.95).

Run cost: neural ODE ~2 min (COVID) and ~10 min (all) on 8 workers; the full neural ODE run with the
PINN (one fit per location and origin, ~2.5 s for 12 weeks) took 54.5 min (`make
physics-informed`).

# Neural ODE tuning progress

Scope from the tuning brief: better inputs for the weak spots, global vs per-country training,
ensembles with the foundation models, tuning on the development periods only. Choices in
`docs/decisions.md` ("Neural ODE tuning").

- [x] Inputs, COVID: `variant_novel_share` from CoVariants clade counts, placed 6 weeks after each
  two-week collection period (upload lag); new source `covariants`
- [x] Inputs, flu: `specific_humidity_gkg` from Open-Meteo dew point and surface pressure; new source
  `weather_humidity` (temperature was already a flu input)
- [x] Rebuilt data: `panel.parquet` byte-identical, old covariate columns unchanged
- [x] Per-country training (`per_location`) and a learned per-country vector
  (`location_embedding`) on the shared model, designed so cross-disease transfer can reuse it
- [x] Ensembles with Chronos-3 and TimesFM 2.5 (equal weights and rolling inverse-error
  weights), with FM-only and LightGBM controls; conformal intervals from their own past errors
- [x] Protocol: `--dev-only` runs; seed spread measured; options judged on 3-seed means; final model a
  3-seed average; test period scored once (`reports/tuning_dev/` holds every dev run)
- [x] Leakage tests for the new inputs (upload-lag placement, no filling in the data layer) and
  T-EVAL-2 for every new variant; per-country model shown not to read other countries; ensembles'
  weights shown not to change when later observations change (21 new tests)
- [x] Full run: 324,836 forecast rows, 96 min on 8 workers. Common set unchanged for COVID (6,250)
  and dengue (1,612); flu 7,184 (was 7,188: the tuned model's 26-week window has too few
  observed weeks at one origin, which drops that cell for every model)
- [x] Figure of learned β(t) before and after (`reports/backtest/figures/beta_before_after.png`)

## What the backtest shows (2026-12-12 snapshot)

Relative MAE vs naive (< 1 beats naive), all horizons. *Test* = origins after the development
period (COVID from 2021-07, flu from 2015, dengue from 2017), never used for any choice.

| model | COVID | COVID test | flu | flu test | dengue | dengue test |
|---|---:|---:|---:|---:|---:|---:|
| lightgbm | 0.92 | 0.88 | 0.78 | 0.78 | 0.82 | 0.78 |
| chronos | 0.83 | 0.80 | 0.73 | 0.72 | 0.71 | 0.69 |
| timesfm | 0.77 | 0.75 | 0.80 | 0.80 | 0.80 | 0.79 |
| neural_ode (base) | 0.89 | 0.83 | 0.84 | 0.81 | 0.77 | 0.73 |
| + variant share (COVID) | 0.96 | 0.88 | | | | |
| + humidity (flu) | | | 0.78 | 0.77 | | |
| + per-country vector | 0.84 | 0.75 | 0.82 | 0.79 | 0.77 | 0.74 |
| one model per country | 1.35 | 1.00 | 0.88 | 0.81 | 0.87 | 0.77 |
| **neural_ode_tuned** | 0.84 | 0.76 | 0.79 | 0.78 | 0.75 | 0.72 |
| ens_fm (Chronos + TimesFM) | 0.78 | 0.77 | 0.73 | 0.73 | 0.74 | 0.72 |
| ens_lgbm_fm (+ LightGBM) | 0.81 | 0.79 | 0.72 | 0.71 | 0.73 | 0.71 |
| **ens_node_fm** (+ neural ODE) | 0.77 | 0.74 | 0.72 | 0.71 | 0.72 | 0.70 |
| ens_node_fm_inv (learned weights) | 0.77 | 0.74 | 0.72 | 0.71 | 0.72 | 0.69 |

Block-bootstrap 95% intervals on the test period (origins resampled in blocks, 500 draws) for the
ratio of relative MAEs:

| comparison | COVID | flu | dengue |
|---|---|---|---|
| tuned / base neural ODE | 0.92 [0.84, 1.08] | 0.96 [0.90, 1.02] | 0.99 [0.95, 1.02] |
| ens_node_fm / ens_fm | 0.97 [0.95, 1.00] | 0.97 [0.94, 1.01] | 0.96 [0.94, 1.00] |
| ens_node_fm / ens_lgbm_fm | 0.94 [0.90, 0.995] | 0.99 [0.97, 1.01] | 0.98 [0.95, 1.03] |
| ens_node_fm / best single FM | 0.99 [0.95, 1.03] (TimesFM) | 0.99 [0.96, 1.01] (Chronos) | 1.01 [0.95, 1.07] (Chronos) |

1. **Adding the neural ODE to the two foundation models helps, consistently but modestly.** In all
   three diseases the ensemble with the neural ODE has about 3% less error than the
   foundation-model pair alone on the test period (COVID 0.744 vs 0.767, flu 0.708 vs 0.729,
   dengue 0.697 vs 0.724). Each interval just touches 1, so no single disease is conclusive, but
   the sign is the same in all three. The neural ODE adds more than LightGBM does in each disease
   (clearly for COVID, marginally for flu and dengue).
2. **The ensemble does not clearly beat the best single foundation model.** It is level with
   TimesFM for COVID and Chronos for flu and dengue (ratios 0.99, 0.99, 1.01). The best pairing
   per disease (neural ODE + TimesFM for COVID 0.733, + Chronos for dengue 0.671) is lower, but
   picking it uses hindsight, so it is not claimed. Learned (inverse-error) weights match equal
   weights.
3. **The improved neural ODE closes part of the gap.** Test error falls from 0.83 to 0.76 for
   COVID (now level with TimesFM's 0.75), 0.81 to 0.78 for flu, 0.73 to 0.72 for dengue; the
   intervals include no change, so this is suggestive, not proven. It is now the best model
   trained here for every disease on the test period (LightGBM 0.88 / 0.78 / 0.78).
4. **What helped:** humidity for flu (0.81 → 0.77 test, the largest single gain) and the
   per-country vector for COVID (0.83 → 0.75). **What did not:** the variant input (COVID 0.83 →
   0.88): with an honest 6-week upload lag it arrives after fast sweeps such as Omicron have
   peaked. One model per country is much worse everywhere (COVID 1.35): a country alone has too
   little history, so sharing across countries is what makes the neural ODE work, which is good
   news for cross-disease transfer. The dev-tuned windows did not carry over to test (the embedding alone beat the
   tuned COVID model on test, humidity alone beat the tuned flu model), as expected when dev
   differences are within the seed spread.
5. **The weak spots did not improve.** COVID growth: 1.08 (base) → 1.11 (tuned); flu peaks:
   1.09 → 1.08. The gains came in declines (COVID 0.78 → 0.63, flu 0.74 → 0.62) and at longer
   horizons (flu 4 weeks 0.88 → 0.79). In the ensemble the neural ODE does help where it is weak
   alone: COVID peaks 0.92 (ens_fm) → 0.89.
6. **Intervals:** ensemble coverage is close to its members' (COVID 50% 0.42, 95% 0.89; flu 0.51 /
   0.94; dengue 0.49 / 0.94), i.e. still under-covering for COVID like the foundation models.

Run cost: dev tuning runs 12 + 6 + 18 min; full tuning run 96 min (the 3-seed tuned models are
most of it); `--rescore` 50 s.

# Cross-disease transfer progress

Scope from the plan (weeks 10–11): leave one disease out, joint vs single-disease training,
few-shot fine-tuning on dengue. Choices in `docs/decisions.md` ("Cross-disease transfer"); full tables in
`reports/cross_disease/RESULTS.md` (`make cross-disease-results`).

- [x] Cross-disease neural ODE with every learned weight shared: it outputs log(R / R_flat) and
  S/E/I/R state offsets, and each disease's own ODE turns them into cases; no-physics control
  with the same encoder (`kind: direct`)
- [x] Leave-one-disease-out (`xd_lodo`), single-disease (`xd_single`) and all-diseases
  (`xd_joint`) training; every disease cut as of the training origin; equal steps per disease
- [x] Few-shot dengue: 8 or 26 weeks of history at every origin; pretrained as is, fine-tuned,
  from scratch, and Chronos with the same history; recipe chosen on COVID, not dengue
- [x] Leakage tests: no week after the origin from any disease (T-EVAL-2 across diseases), the
  left-out disease never changes the trained model, few-shot models never read older weeks
  (17 new tests)
- [x] Dev checks found and fixed a built-in start-up jump for dengue (truly flat start for every
  disease) and chose case-history-only inputs over weather; test period scored once
- [x] Full run: 4.7 h on 8 workers (`make cross-disease`), outputs in `reports/cross_disease` with their own
  common sets, so the main backtest's numbers are unchanged

## What the backtest shows (2026-12-12 snapshot)

Test-period relative MAE vs naive (< 1 beats naive), each comparison on its common cells:

| model | COVID | flu | dengue |
|---|---:|---:|---:|
| trained on the disease (`xd_single`) | 1.12 | 0.79 | 0.78 |
| **never saw the disease** (`xd_lodo`) | 1.31 | 1.72 | 1.00 |
| trained on all three (`xd_joint`) | 0.99 | 0.79 | 0.79 |
| no physics, trained on it (`xd_single_direct`) | 1.08 | 0.79 | 0.77 |
| no physics, never saw it (`xd_lodo_direct`) | 1.20 | 0.97 | 0.86 |
| tuned neural ODE | 0.76 | 0.78 | 0.72 |
| Chronos (zero-shot foundation model) | 0.80 | 0.72 | 0.69 |

Ratios on the test period with 95% block-bootstrap intervals:

| comparison | COVID | flu | dengue |
|---|---|---|---|
| never saw it / trained on it | 1.16 [1.03, 1.69] | 2.19 [1.88, 2.51] | 1.28 [1.17, 1.40] |
| all diseases / one | 0.88 [0.83, 1.11] | 1.01 [0.98, 1.04] | 1.00 [0.94, 1.06] |
| physics / no physics, never saw it | 1.09 [1.03, 1.23] | 1.78 [1.59, 1.97] | 1.16 [1.04, 1.31] |
| physics / no physics, trained on it | 1.04 [0.99, 1.06] | 1.00 [0.98, 1.02] | 1.01 [0.99, 1.05] |

Few-shot dengue (test period):

| history | pretrained as is | fine-tuned (30 steps) | from scratch | Chronos, same history | full-history model |
|---|---:|---:|---:|---:|---:|
| 8 weeks | 1.00 | 1.01 | 1.36 | 0.91 | 0.78 |
| 26 weeks | 1.00 | 0.95 | 1.19 | 0.95 | 0.78 |

1. **A model that never saw a disease does not forecast it usefully.** Its error is 16% (COVID),
   119% (flu) and 28% (dengue) higher than the same model trained on that disease, and it is no
   better than naive in any disease (COVID 1.31, flu 1.72, dengue 1.00). The answer to research
   question 2, for this model and these three diseases, is no. The COVID dev period looked
   promising (1.02, best of all models there), but it did not hold on the test period.
2. **The physics makes transfer worse, not better.** The same network without the ODE transfers
   better in all three diseases (flu 0.97 vs 1.72). Likely reason: the shared output is a change
   in R, and the same change in R means very different weekly growth for diseases with different
   generation times (in the configs: flu ~4 days, COVID ~12 days from a 5-day latent and 7-day
   infectious period, dengue 3–4 weeks through the mosquito). The no-physics model
   learns weekly growth directly, which carries across diseases. When the model is trained on the
   disease, physics and no physics are level (ratios 1.00–1.04).
3. **Training on all three diseases does not hurt, and may help COVID.** Joint vs single: COVID
   0.99 vs 1.12 (ratio 0.88, interval includes 1), flu and dengue level. Extra diseases act as
   extra data for the shared parts, as more countries did in the tuning.
4. **Few-shot: pretraining beats starting from scratch, but does not beat a foundation model.**
   With 8 weeks of dengue, the model pretrained on COVID and flu is at naive level (1.00) and much
   better than the same model trained only on those weeks (1.36). Fine-tuning changes nothing at 8
   weeks and helps slightly at 26 (0.95 vs 1.00, interval includes 1), the same direction as the
   COVID dev check at 1 week ahead. Chronos given the same short history is better at 8 weeks
   (0.91) and level at 26 weeks.
5. **The shared design costs accuracy on COVID.** Even trained on the disease, the shared model is
   worse than the tuned neural ODE for COVID (1.12 vs 0.76) and slightly for dengue (0.78
   vs 0.72), level for flu. It gives up what made the tuned model work for COVID (country vectors,
   stringency and vaccination inputs, the absolute level), all disease-specific by nature.

Possible follow-up (not run, it would need a fresh test protocol): make the shared output the
weekly growth rate and let each disease's ODE convert it to its own β via its generation time.

Run cost: dev runs 57 + 20 min of compute; full run 4.7 h on 8 workers (LODO and joint models
train on up to ~7,000 windows of two or three diseases; 3 seeds each).

# Ablations progress

Scope from the plan (week 12): physics on/off, inputs on/off, number of countries, 5 seeds,
plots of the learned β(t); agreed additions: weather per disease, ensemble vs each model alone
from existing forecasts. Choices in `docs/decisions.md` ("Ablations"); full tables in
`reports/ablations/RESULTS.md` (`make ablation-results`), per-ablation numbers in
`reports/ablations/ablation_summary.csv`.

- [x] Ablations as configuration: each one change to the frozen tuned model (`neural_ode_tuned`),
  expanded into single-seed variants; no-physics head (`kind: direct`); training-country subsets
- [x] 5 seeds for physics, inputs and weather; 3 for time of year, stringency, vaccination,
  country vector, 1 and 3 training countries; ratios with block-bootstrap intervals and
  seed-by-seed counts
- [x] Ensemble vs each model alone from the tuned-model forecasts, plus the ensemble with physics off
- [x] β(t) for every country and disease, 5 seeds, annotated with lockdowns (stringency ≥ 60),
  vaccination (1 and 50 per 100) and the usual season (`make ablation-beta`)
- [x] Resumable runs: each trained job saved as it finishes (`data/cache/ablation_jobs`)
- [x] Test period scored once; nothing tuned in the ablations; 10 new tests (`tests/unit/test_ablations.py`)

## What the ablations show (2026-12-13 snapshot)

Test period, relative MAE vs naive. Ratio = ablation / full model (> 1: the part helps), 95%
block-bootstrap interval, and in how many seeds the ablation is worse than the full model trained
from the same seed:

| ablation | COVID | flu | dengue |
|---|---|---|---|
| full model, single seeds (mean, range) | 0.80 (0.75–0.85) | 0.82 (0.79–0.86) | 0.73 (0.70–0.75) |
| **physics off** (same network, no ODE) | 1.02 [0.98, 1.05], 3/5 | 1.01 [0.99, 1.04], 4/5 | 1.00 [0.98, 1.03], 4/5 |
| all inputs off (case history only) | 0.95 [0.88, 1.04], 1/5 | **1.08 [1.01, 1.15], 5/5** | 0.98 [0.91, 1.07], 2/5 |
| weather swapped (COVID +, flu and dengue −) | 0.99 [0.94, 1.11], 2/5 | **1.10 [1.05, 1.16], 5/5** | 0.99 [0.92, 1.06], 3/5 |
| time of year off | – | 0.98 [0.96, 1.00], 1/3 | 1.00 [0.97, 1.03], 1/3 |
| stringency off | **1.12 [1.03, 1.18], 3/3** | – | – |
| vaccination off | 0.99 [0.92, 1.06], 2/3 | – | – |
| country vector off | 1.05 [0.93, 1.12], 2/3 | – | 1.00 [0.97, 1.04], 1/3 |
| trained on 3 countries (scored on BRA, COL, PER) | 1.36 [0.82, 1.70], 3/3 | 1.02 [0.99, 1.06], 3/3 | (3 = all) |
| trained on 1 country (each alone) | **1.28 [1.01, 1.63], 3/3** | 1.03 [0.98, 1.09], 3/3 | 1.03 [0.97, 1.09], 3/3 |

Ensembles (tuned-model forecasts, test period):

| comparison | COVID | flu | dengue |
|---|---|---|---|
| NODE + Chronos + TimesFM / Chronos + TimesFM | 0.98 [0.95, 1.00] | 0.98 [0.95, 1.01] | 0.96 [0.94, 0.99] |
| same ensemble with physics off / on (5-seed models) | 1.01 [0.99, 1.02] | 1.00 [0.99, 1.01] | 1.00 [0.99, 1.01] |
| tuned NODE alone / NODE + FM ensemble | 1.02 [0.95, 1.16] | 1.10 [1.04, 1.17] | 1.03 [0.97, 1.12] |

1. **The physics does not make the forecasts more accurate.** With the ODE switched off and
   everything else kept, error changes by 0–2% (ratios 1.02, 1.01, 1.00), every interval includes
   no change, and the ODE wins in only 3–4 of 5 seeds. The same holds by wave phase and horizon
   (`RESULTS.md`). Together with cross-disease transfer (the ODE transfers *worse* to an unseen disease), the
   honest claim is that the physics costs no accuracy and buys interpretability (β(t), below),
   not accuracy.
2. **Weather is what makes the flu model work, and only for flu.** Removing temperature and
   humidity from flu costs 10% (1.10 [1.05, 1.16], worse in 5 of 5 seeds), the clearest effect in
   the ablations. Removing weather from dengue changes nothing (0.99), and adding it to COVID changes
   nothing (0.99). This reconciles the tuning and cross-disease results: weather helps a model of flu, not a shared model
   of all three diseases.
3. **For COVID the lockdown input matters, but the input set as a whole does not.** Removing
   stringency costs 12% (1.12 [1.03, 1.18], 3 of 3 seeds); removing vaccination changes nothing;
   removing both is, if anything, better (0.95, interval includes 1). So vaccination on its own
   hurts, and stringency is useful only to undo that. The time of year does not help flu or dengue
   on top of weather (0.98, 1.00).
4. **Training on many countries is what makes COVID work.** Scored on Brazil, Colombia and Peru,
   the COVID model trained on all nine countries has error 0.83; trained on each country alone,
   1.05 (ratio 1.28 [1.01, 1.63], 3 of 3 seeds), and on the three together 1.13 (1.36, wide
   interval). Flu and dengue lose 2–3% with fewer countries (3 of 3 seeds each, intervals include
   no change): they have 10–15 years of history per country, COVID about three.
5. **The ensemble gain does not need the physics.** Adding the neural ODE to Chronos + TimesFM
   lowers error by 2–4% in each disease (dengue's interval excludes no change), but the no-physics
   network gives exactly the same gain (ratios 1.00–1.01). What helps the ensemble is a model
   trained on these countries, not the ODE inside it.
6. **Seeds matter as much as most parts.** One seed of the full COVID model ranges from 0.75 to
   0.85; averaging three seeds (the tuned model, 0.76) is worth about as much as the largest
   input effect. Every ablation is therefore read on the seed counts as well as the interval.
7. **The learned β(t) is stable across seeds and tracks known events** (`figures/beta_*.png`,
   `figures/beta_key.png`; median seed spread 12–15% of β). COVID: β peaks in every one of the
   nine countries within four weeks of New Year 2022 (Omicron; China in February), and China's β
   jumps when zero-COVID ended (December 2022). β is *not* simply lower in strict-lockdown weeks:
   its correlation with stringency in 2020–21 is positive in six countries (0.26–0.54), as
   expected when governments tighten measures in response to rising transmission, so the figure
   cannot be read as a lockdown effect. Flu: in the four northern countries β rises every autumn
   and peaks a median of 5–8 weeks before the case peak, the timing an SIR model needs to produce
   a wave; in the tropical countries with sparse counts β is noisy. Dengue: β peaks at the start
   of each season; the human-to-mosquito β (`beta_vh`) swings more sharply than the
   mosquito-to-human β (`beta_hv`).
8. **Cross-disease check** (not rerun, from cross-disease transfer): physics off transfers better to an unseen
   disease (flu 0.97 vs 1.72), so the physics ablation points the same way in both settings.

Run cost: one seed of the full model for all three diseases 17 min; whole ablation run 5.0 h on
8 workers (2,316 jobs), β figures 7 min; `make ablation-results` about 2 min.

# Rigour fixes progress (dev/test boundary, reporting delays)

Raised in review on 2026-12-13. Choices in `docs/decisions.md` ("Rigour fixes"); tables in
`reports/rigour/RESULTS.md` (`make rigour`).

- [x] Dev targets end by `dev_end`; boundary cells used for nothing (`evaluation/periods.py`)
- [x] Dev runs read no week after each disease's own `dev_end`, for any disease (`dev_panel`)
- [x] Tuning dev choices re-made on the rescored dev forecasts: all unchanged
- [x] Cross-disease dev run redone under the new rules (`reports/cross_disease_dev_clean`): all choices unchanged
- [x] Headline test comparisons on the strict test set (without the 27 shared COVID weeks)
- [x] "Retrospective backtest" wording; vintages looked for and not obtainable
- [x] `--test-only` and `--reporting-lag k`; lag 1 and 2 reruns of the tuned and ablation models and
  the cross-disease transfer comparison (`reports/lag/`)
- [x] 7 new tests (`tests/unit/test_rigour.py`): period labels, the 27-pair overlap, dev panel,
  test-only training blocks, test-only reproduces the full run, withheld weeks are never read

## What the checks show (2026-12-13)

1. **The boundary fix changes no choice and no conclusion.** Every headline ratio moves by at
   most 0.002 (transfer ratio 1.086 → 1.087). A second leak was larger, cross-disease dev runs training
   on other diseases' test weeks, but closing it also left every choice the same.
2. **A one-week reporting delay leaves the conclusions intact.** The NODE + foundation-model
   ensemble beats the foundation models alone in all three diseases (0.96 each, intervals
   excluding 1), as at lag 0.
3. **At two weeks the advantages narrow.** The ensemble gain is 0.97–0.99 with intervals
   including 1, and dengue's tuned NODE falls behind Chronos (1.15).
4. **The physics findings are unchanged by delay:** physics off vs on stays near 1, and the ODE
   still transfers worse than the no-physics network to a disease it never saw.

Run cost: lag 1 and 2 reruns about 17 h wall-clock on 8 workers (including Mac sleep);
`make rigour` about 3 min.

# Early-warning progress (early warning from β(t))

Choices in `docs/decisions.md` ("Early warning"); tables in `reports/early_warning/RESULTS.md`.

- [x] Real-time β(t): every retraining block's own network (3 seeds), run on the data as of
  each week (`make realtime-beta`, 198 trained models, about 5 h on 3 workers while sharing the CPU with the lag runs)
- [x] Peak and upturn events, rolling out-of-sample logistic models, AUC, Brier skill, block
  bootstrap of the AUC gain, lead times at a 20% false-alarm rate (`make early-warning`)
- [x] Season/weather control (week of year, temperature, humidity, rainfall)
- [x] 4 new tests (`tests/unit/test_early_warning.py`): events, AUC, signals use only past
  weeks, fits use only labels known at the time

**Result:** β(t) adds to the case trend only where it carries the season (dengue peaks, flu
upturns); given the week of year and weather, β adds nothing for any disease, question or
horizon (AUC change −0.021 to +0.026, every interval including zero). β(t) is an
interpretable summary, not an early-warning signal.

# Lockdown confounding progress

Choices in `docs/decisions.md` ("Lockdown confounding"); tables in `reports/lockdown/RESULTS.md`
(`make lockdown`, about 3 min with the learned effect cached).

- [x] Lagged policy regressions: levels and changes, three levels of control, three samples,
  case growth and real-time β as outcomes, week-block bootstrap
- [x] Event study of tightening and loosening relative to the other countries
- [x] IV-style 2SLS with the other countries' mean stringency
- [x] The network's learned partial effect of stringency (3 seeds)
- [x] 2 new tests (`tests/unit/test_lockdown.py`): fixed effects and 2SLS recover a known
  effect under confounding; event detection

**Result:** no credible lockdown effect can be identified from nine countries' weekly cases; the
sign depends on the specification, loosening follows falling growth, and the IV estimate has the
sign of a common-shock violation. The best-controlled estimate is a 1–3% fall of β in the three
weeks after a 10-point tightening, with intervals including zero once recent growth is
controlled. The network learned the reverse (+1.6% β per 10 points): stringency is a marker of
the epidemic state, which is why it helps the forecast.

# Generation-time-aware transfer progress

Choices in `docs/decisions.md` ("Generation-time-aware transfer"); tables in
`reports/generation/RESULTS.md` (`make gen-results`).

- [x] `generation_time` option for the shared cross-disease ODE: the network outputs weekly
  growth, each disease's ODE scales it by its generation time (`physics_informed/generation.py`)
- [x] Two sources fixed before any run: model-implied (COVID 11.5 d, flu 18.0, dengue 36.3) and
  published (5.0, 3.2, 16)
- [x] Dev run of both on the clean dev period (`make gen-dev`, 215 jobs, 27 min): model-implied
  chosen (mean leave-one-out 1.21 vs 1.33; plain cross-disease ODE 1.49)
- [x] Test run of the chosen source, zero-shot and few-shot (`make gen-test`, 557 jobs, 113 min
  of compute plus Mac sleep)
- [x] 4 new tests (`tests/unit/test_generation.py`): values, config validation, constant output
  gives the same weekly growth for every disease, published values do not

**Result:** on a disease the network never saw, generation time cuts the error 14% for COVID and
17% for flu and raises it 11% for dengue. The ODE still transfers worse than the no-physics
network for flu (1.48) and dengue (1.29); for COVID it is now level (0.93, interval including
1). The cross-disease conclusion stands.

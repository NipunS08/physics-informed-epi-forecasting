# Step 1 progress (copy of guide §10.5)

Ticked items are done and verified by the named tests or files. Notes in *italics*.

**M1 — Repo ready**
- [x] 1.1 New GitHub repo created (original untouched)
- [x] 1.1 `pyproject.toml`, `uv.lock`, `Makefile`, `.gitignore`, pre-commit
- [x] 1.1 `paths.py`, `logging.py`, `__init__.py` with `__version__`
- [x] 1.1 CI matrix (2 OS × 2 Python) + torch job green *(GitHub Actions on branch `step1-setup`)*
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
| 2 | Clean clone: sync, lint, test exit 0 | ✅ | Fresh clone of `step1-setup`: ruff, ruff format, mypy (strict for models + schema) clean; 159 passed, 8 torch skipped |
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
| 21 | Appendix A answered or deferred | ✅ | `docs/decisions.md` table (Q-8 → Step 4, Q-9 → Step 8) |
| 22 | README steps work on a fresh clone | ✅ | Fresh clone: install, lint, test, offline rebuild all reproduce |

# Step 2 progress (physics baselines, plan weeks 3–4)

Scope from the plan: *fix the original SIR issues, add a reporting rate ρ, fit each disease's model
with `solve_ivp` + `least_squares`*, plus the open decisions in §12.3 of the Step 1 guide (answered
in `docs/decisions.md`, "Step 2" section).

- [x] Observation model `ρ · N · Δcounter` per week (`fitting/problem.py`), T-FIT-1
- [x] Legacy L6, L7, L11 fixed and verified (T-FIT-2, T-FIT-3, T-FIT-6, T-FIT-7; `docs/legacy_audit.md`)
- [x] Fitted initial state from config seeds (`configs/fitting.yaml`, `initial_state`)
- [x] Losses: sqrt (default), log1p, Poisson deviance, T-FIT-9
- [x] Multi-start `least_squares` (Latin hypercube, grid starts for phases and seeds), deterministic, T-FIT-15
- [x] Known parameters recovered from noisy synthetic data (COVID T-FIT-8, flu phase T-FIT-10, dengue T-FIT-11)
- [x] Causal fits: data after a window cannot change it (T-FIT-13); `forecast()` for Step 3 (T-FIT-14)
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
   flu figures). This is the gap the Step 5 model targets: β(t) learned from inputs instead of
   constant.
3. **One parameter set across several seasons explains the average season, not the year-to-year
   differences** (multi-season R² 0.4 flu, 0.4 dengue). Dengue's multi-season fits still beat naive
   4 weeks ahead more often than not, because they know the seasonal timing.
4. **ρ is weakly identified** against the immune share at the window start; individual ρ values
   (some at bounds) should not be read as reporting rates. Predictions are what is evaluated.

Full run: ~12 min of wall time on 8 workers when the machine is idle (`make fit`).

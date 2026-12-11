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
| 3 | CI green on `main` | ⏳ | Green on `step1-setup` (4 OS/Python jobs + torch job); needs the merge into `main` |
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

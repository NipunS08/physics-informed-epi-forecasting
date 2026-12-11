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
- [ ] 1.14 `reports/coverage.md` generated and committed; disease configs' `countries` updated *(waiting on Nipun's choice of the all-three set)*
- [ ] 1.14 India dengue decision recorded (Q-2) *(pending the same choice)*
- [x] 1.15 CLI `build-data`, `coverage`, `show-model` with exit codes
- [x] 1.15 README (install, data, test, add-a-disease, licenses)
- [x] Benchmarks B-1, B-2, B-4 recorded in `docs/benchmarks.md`
- [x] `docs/data_sources.md` written (§7.1 + known lags + licenses)
- [ ] Definition of Done (§11) reviewed item by item

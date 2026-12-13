# physics-informed-epi-forecasting

Physics-informed neural ODE forecasting for COVID, influenza and dengue.

This project asks two questions: **does teaching a neural network how epidemics spread make it
better at predicting cases**, and **can a model trained on some diseases predict a disease it has
never seen?** It extends [Covid-Spread-SIR-Modeling](https://github.com/NipunS08/Covid-Spread-SIR-Modeling)
(left unchanged) into a disease-agnostic framework: COVID-19 (SEIR with waning immunity), influenza
(SIRS with seasonal forcing) and dengue (host–mosquito SEIR-SEI), all defined in YAML and built
by one compartment builder that runs on NumPy (for SciPy fitting) and PyTorch (for neural ODEs).

This repository currently contains **Step 1 (setup)**: configs, the compartment builder, a
standard weekly data format, loaders for all three diseases plus covariates, and tests; and
**Step 2 (physics baselines)**: each disease's model fitted to weekly data with `solve_ivp` +
`least_squares` through a reporting-rate observation model (results in
[`reports/fits/README.md`](reports/fits/README.md)); **Step 3 (evaluation)**: a leakage-free
rolling backtest; **Step 4 (baselines)**: LightGBM, LSTM, PatchTST, Chronos-3 and TimesFM 2.5;
and **Step 5 (physics-informed models)**: a neural ODE with β = NN(inputs) and a PINN reference
(results for Steps 3 to 5 in [`reports/backtest/README.md`](reports/backtest/README.md)).

## Install

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 itself).

```bash
uv sync --extra dev                 # core + test/lint tools
uv sync --extra dev --extra torch   # also PyTorch + torchdiffeq (Torch backend, Step 5)
```

Without uv: `python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"`.

## Data

```bash
make data           # download raw snapshots (cached in data/raw/) and build data/processed/
make data-offline   # rebuild from the cache only; byte-identical output
make coverage       # write reports/coverage.md from the processed panel
```

The first `make data` downloads about 210 MB and takes about 5 minutes (Open-Meteo rate limits).
`data/raw/MANIFEST.json` records the URL, SHA-256, size and retrieval time of every raw file and is
committed, so anyone can check they have the same snapshot. Outputs:

| File | Content |
|---|---|
| `data/processed/panel.parquet` | Observations, long format: one row per (disease, location, ISO week) |
| `data/processed/covariates.parquet` | Covariates, wide: one row per (location, ISO week) |
| `data/processed/populations.parquet` | Population per country (OWID) |
| `data/processed/panel_metadata.json` | Config hashes, raw hashes, row counts, drop counts, warnings |

The format is documented in [docs/standard_format.md](docs/standard_format.md). The data layer
never smooths, interpolates or fills values; missing weeks are explicit rows with
`quality_flag = "missing"`.

## Models

```bash
uv run epiforecast show-model covid    # equations, parameter table, config hash
uv run epiforecast show-model dengue
```

```python
from scipy.integrate import solve_ivp
from epiforecast.config import load_disease_config
from epiforecast.models import build_model

model = build_model(load_disease_config("covid").model)
y0 = model.initial_state({"E": 1e-4, "I": 1e-4})  # population fractions
sol = solve_ivp(model.rhs_numpy(), (0, 365), y0, method="LSODA")
```

## Physics-only fits (Step 2)

```bash
make fit            # all diseases and countries in configs/fitting.yaml -> reports/fits/
uv run epiforecast fit --diseases covid --countries BRA --workers 4
```

Weekly predicted counts are `ρ · N · Δ(cumulative-incidence counter)`; the initial state is fitted
per window. Loss, windows, starts and the initial-state seeds live in `configs/fitting.yaml`; the
choices are explained in `docs/decisions.md`.

```python
from epiforecast.fitting import fit_window, forecast, load_fitting_config, window_data
from epiforecast.fitting import FitProblem
from epiforecast.config import load_disease_config

cfg = load_fitting_config()
problem = FitProblem.from_configs(load_disease_config("covid"), cfg.diseases["covid"])
data = window_data(panel, problem, "BRA", "2021-01-04", "2021-03-22")
result = fit_window(problem, data, cfg.defaults)
forecast(problem, result, horizon_weeks=4)
```

## Rolling backtest (Step 3)

```bash
make backtest       # every origin in configs/backtest.yaml -> reports/backtest/ (~2 h, 8 workers)
uv run epiforecast backtest --diseases covid --countries BRA --workers 4
uv run epiforecast backtest --rescore    # re-score saved forecasts without refitting
```

At each Monday origin every model sees only weeks that ended before it and forecasts 1–4 weeks
ahead. Scores: MAE, MASE, relative MAE vs naive, 50%/95% interval coverage (intervals from past
errors), by disease, horizon and wave phase. Leakage rules and choices: `docs/decisions.md`.

This is a **retrospective backtest**: each origin sees the latest *revised* snapshot of every
source, cut at the origin, with no reporting delay (none of the sources publish archived
vintages). `--reporting-lag k` withholds the most recent k weeks at every origin to simulate
publication delay; `make lag LAG=1` and `make lag LAG=2` rerun the headline models that way and
`make rigour` compares them (`reports/rigour/RESULTS.md`). Settings were chosen on a development
period whose targets end before each disease's `dev_end`; the rest is the test period.

## Baselines and physics-informed models (Steps 4 and 5)

```bash
make install-baselines && make baselines   # LightGBM, LSTM, PatchTST, Chronos, TimesFM (~10 min)
make install-all && make physics-informed  # neural ODE + PINN reference (~1 h, 8 workers)
```

Both run only their own models and keep every other saved row of
`reports/backtest/forecasts.csv.gz`. The neural ODE is each disease's own compartment model with
β(t) = NN(case window, covariates, time of year), trained through torchdiffeq
(`src/epiforecast/physics_informed/`).

## Tests

```bash
make lint           # ruff + mypy (strict for models and the data schema)
make test           # offline suite, ~20 s
uv run pytest -m torch      # Torch parity, neural ODE and PINN tests (needs --extra torch)
make test-network   # live smoke tests against every source (opt-in)
```

## Repository layout

```
configs/                 disease YAMLs (covid, flu, dengue), countries.yaml, fitting.yaml, backtest.yaml
src/epiforecast/config   Pydantic schema + loader (config_hash)
src/epiforecast/models   backend shim, ParameterSpec, transmission + rate registries, builder
src/epiforecast/data     raw cache, ISO-week utilities, schema, sources/, panel builder, coverage
src/epiforecast/fitting  Step 2: observation model, losses, multi-start fitter, runner, report
src/epiforecast/evaluation  Steps 3–4: as-of backtest, forecasters, baselines, intervals, report
src/epiforecast/physics_informed  Step 5: neural ODE (beta = NN(inputs)), PINN reference
src/epiforecast/cli.py   epiforecast build-data | coverage | show-model | fit | backtest
tests/                   unit, integration (ODE dynamics), e2e (fixtures → panel), network
docs/                    standard format, data sources, decisions, legacy audit, benchmarks
reports/                 coverage, Step 2 fits, Step 3 backtest (generated, committed per snapshot)
```

## Adding a disease

1. Write `configs/diseases/<name>.yaml`: compartments grouped by population, transitions that
   name a rate kind (`linear`, `force_of_infection`, `group_inflow`), a transmission function
   (`constant`, `seasonal`), counters, parameters with bounds, the observation block and the data
   block. See `tests/fixtures/toy_disease.yaml` for a minimal SIS example.
2. If the data comes from a new source, add one module under `src/epiforecast/data/sources/` that
   implements `fetch` and `load_observations` and calls `finalize_observations`.

No changes to the builder or the schema are needed.

## Data sources and licenses

| Source | License / terms |
|---|---|
| [Our World in Data](https://ourworldindata.org/covid-cases) COVID-19 data | CC BY 4.0 (underlying WHO and OxCGRT terms apply) |
| [WHO FluNet](https://www.who.int/tools/flunet) | WHO terms of use; cite FluNet |
| [OpenDengue](https://opendengue.org) V1.4 | CC BY 4.0; cite Clarke et al., *Scientific Data* |
| [CDC FluView via Delphi Epidata](https://cmu-delphi.github.io/delphi-epidata/) (optional) | Public; cite Delphi Epidata and CDC |
| [Open-Meteo](https://open-meteo.com) historical weather (ERA5) | CC BY 4.0, non-commercial free tier |

Details, caveats and known lags: [docs/data_sources.md](docs/data_sources.md).

Code is MIT-licensed (see `LICENSE`).

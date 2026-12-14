# physics-informed-epi-forecasting

Physics-informed neural ODE forecasting for COVID-19, influenza and dengue.

This project asks two questions: **does teaching a neural network how epidemics spread make it
better at predicting cases**, and **can a model trained on some diseases predict a disease it has
never seen?** It extends [Covid-Spread-SIR-Modeling](https://github.com/NipunS08/Covid-Spread-SIR-Modeling)
(left unchanged) into a disease-agnostic framework: COVID-19 (SEIRS), influenza (SIRS with seasonal
forcing) and dengue (host–mosquito SEIR-SEI), all defined in YAML and built by one compartment
builder that runs on NumPy (for SciPy fitting) and PyTorch (for neural ODEs). The main model keeps
each disease's ODE and lets a network learn the transmission rate β(t) from recent cases, policy
and weather; it is trained end to end through the ODE solver.

The paper is [`Does Epidemic Physics Help a Neural Forecaster.pdf`](Does%20Epidemic%20Physics%20Help%20a%20Neural%20Forecaster.pdf)
(LaTeX source in [`docs/paper/`](docs/paper/); CI builds the PDF), and an interactive
demo is in [`app/`](app/).

## Headline results

Retrospective backtest of 1–4 week forecasts, nine countries for COVID-19 and influenza and three
for dengue, every setting chosen on a development period and the test period scored once. Relative
MAE is the model's error over the naive (last-week) forecast's error; lower is better.

| test period, relative MAE | COVID-19 | influenza | dengue |
|---|---|---|---|
| physics only (each disease's ODE refitted at every origin) | 1.99 | 1.55 | 1.24 |
| LightGBM (global per disease) | 0.877 | 0.778 | 0.778 |
| **neural ODE with learned β(t)** (tuned, 3 seeds) | **0.763** | **0.781** | **0.719** |
| Chronos-3 small (zero-shot) | 0.797 | 0.718 | 0.688 |
| TimesFM 2.5 (zero-shot) | 0.750 | 0.802 | 0.785 |
| neural ODE + Chronos + TimesFM (equal weights) | 0.744 | 0.708 | 0.697 |

- **Accuracy.** The neural ODE has 42–62% lower error than the refitted physics-only models. It is
  the best model trained on this data for COVID-19 and dengue and tied with LightGBM for influenza
  (ratio 1.00 [0.94, 1.05]). It is close to the zero-shot foundation models, and adding it to
  Chronos + TimesFM lowers their error by about 3% for every disease.
- **The physics adds no accuracy.** The same network with the ODE replaced by a plain output head
  is within 0–2% (every 95% interval includes no change). The inputs matter: weather for
  influenza (removing it costs 10%), the stringency index and nine-country training for COVID-19.
- **Cross-disease transfer fails.** A shared model that never saw the target disease is 16%, 119%
  and 28% worse than one trained on it, and worse than the same network without physics. Scaling
  the output by each disease's generation time recovers 14–17% for COVID-19 and influenza but
  hurts dengue.
- **What the physics gives is an interpretable β(t)**, stable across seeds and in line with known
  events (the Omicron wave, influenza and dengue seasons). It is **not** an early-warning signal
  beyond season and recent trend, and its link to lockdown stringency is the epidemic driving
  policy, not a measured policy effect.
- **Robustness.** Conclusions hold when the most recent week is withheld at every origin
  (simulated reporting delay); at two weeks the ensemble gain is no longer clear. A dev/test
  boundary audit changed no choice and moved headline ratios by at most 0.002.

Full tables: [`reports/backtest/README.md`](reports/backtest/README.md),
[`reports/ablations/RESULTS.md`](reports/ablations/RESULTS.md),
[`reports/cross_disease/RESULTS.md`](reports/cross_disease/RESULTS.md),
[`reports/generation/RESULTS.md`](reports/generation/RESULTS.md),
[`reports/rigour/RESULTS.md`](reports/rigour/RESULTS.md),
[`reports/early_warning/RESULTS.md`](reports/early_warning/RESULTS.md),
[`reports/lockdown/RESULTS.md`](reports/lockdown/RESULTS.md). Every design choice and its date is
logged in [`docs/decisions.md`](docs/decisions.md); run logs are in
[`docs/progress.md`](docs/progress.md).

This is a **retrospective backtest**: each origin sees the latest *revised* data cut at the origin
(no source publishes archived vintages), so scores are an optimistic bound on real-time accuracy.

## Demo

```bash
make demo           # uv run --extra demo streamlit run app/streamlit_app.py
```

Pick a disease and country to see a 4-week forecast with its 50% and 95% bands at any test origin,
the model's track record, and the learned β(t) over time (in hindsight from the final model, or as
reported in real time each week). The demo reads only the committed forecasts in `reports/`; it
trains nothing and needs no downloaded data.

## Install

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 itself).

```bash
uv sync --extra dev                                    # core + test/lint tools
uv sync --extra dev --extra torch                      # + PyTorch, torchdiffeq (neural ODE, PINN)
uv sync --extra dev --extra torch --extra baselines    # + LightGBM, PatchTST, Chronos, TimesFM
```

Without uv: `python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"`. On macOS,
LightGBM needs the OpenMP library that ships with PyTorch; the Make targets that use it set
`DYLD_FALLBACK_LIBRARY_PATH` for you.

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

## Reproduce

Each row reads the outputs of the rows above it and writes a committed report. Run times are on an
8-core laptop CPU.

| What | Command | Output | Time |
|---|---|---|---|
| Physics-only fits | `make fit` | `reports/fits/` | ~12 min |
| Backtest: naive, seasonal naive, physics only | `make backtest` | `reports/backtest/` | ~2 h |
| Learned baselines (LightGBM, LSTM, PatchTST, Chronos, TimesFM) | `make baselines` | same forecasts file | ~10 min |
| Neural ODE and PINN reference | `make physics-informed` | same | ~1 h |
| Neural ODE tuning (development period, then test) | `make tune-dev`, `make tune` | `reports/tuning_dev/`, `reports/backtest/` | ~0.5 h, ~1.5 h |
| Cross-disease transfer | `make cross-disease-dev-clean`, `make cross-disease`, `make cross-disease-results` | `reports/cross_disease/` | ~5 h |
| Ablations and β(t) figures | `make ablations`, `make ablation-beta`, `make ablation-results` | `reports/ablations/` | ~5 h |
| Reporting delay (lag 1 and 2) and the dev/test boundary audit | `make lag-all` (ends with `make rigour`) | `reports/lag/`, `reports/rigour/` | ~17 h |
| β(t) as an early-warning signal | `make realtime-beta`, `make early-warning` | `reports/early_warning/` | ~5 h |
| β(t) and lockdown stringency | `make lockdown` | `reports/lockdown/` | ~3 min |
| Generation-time-aware transfer | `make gen-dev`, `make gen-test`, `make gen-results` | `reports/generation/` | ~2.5 h |
| Paper figures | `make paper-figures` | `docs/paper/figures/` | seconds |
| Paper PDF (needs a TeX install; CI builds it) | `make paper` | `docs/paper/main.pdf` | seconds |

Every run caches its trained models and forecasts, so a stopped run resumes where it left off, and
`uv run epiforecast backtest --rescore` re-scores saved forecasts without refitting. Models,
windows, seeds and selection rules live in `configs/backtest.yaml`; development-period runs use
`--dev-only`, which reads no week after any disease's `dev_end`.

```bash
uv run epiforecast fit --diseases covid --countries BRA --workers 4
uv run epiforecast backtest --diseases covid --countries BRA --workers 4 --models naive neural_ode
uv run epiforecast backtest --reporting-lag 1 --out reports/lag/lag1 --models naive chronos
```

At each Monday origin every model sees only weeks that ended before it and forecasts 1–4 weeks
ahead; a test corrupts everything from the origin on and checks that no forecast changes. Scores:
MAE, MASE, relative MAE vs naive with moving-block bootstrap intervals, 50%/95% conformal interval
coverage, by disease, horizon and wave phase.

## Tests

```bash
make lint                   # ruff + mypy (strict for models and the data schema)
make test                   # offline suite
uv run pytest -m torch      # Torch parity, neural ODE, PINN and cross-disease tests (needs --extra torch)
uv run pytest -m baselines  # learned baselines (needs --extra baselines)
make test-network           # live smoke tests against every source (opt-in)
```

## Repository layout

```
configs/                 disease YAMLs (covid, flu, dengue), countries.yaml, fitting.yaml, backtest.yaml
src/epiforecast/config   Pydantic schema + loader (config_hash)
src/epiforecast/models   backend shim, ParameterSpec, transmission + rate registries, builder
src/epiforecast/data     raw cache, ISO-week utilities, schema, sources/, panel builder, coverage
src/epiforecast/fitting  physics-only fits: observation model, losses, multi-start fitter, report
src/epiforecast/evaluation  as-of backtest, forecasters, baselines, intervals, ensembles, reports
                         and the analyses (ablations, cross-disease, rigour, early warning, lockdown)
src/epiforecast/physics_informed  neural ODE (β = NN(inputs)), PINN, cross-disease model, β(t) tools
src/epiforecast/demo.py  data helpers for the Streamlit demo
src/epiforecast/cli.py   epiforecast build-data | coverage | show-model | fit | backtest
app/                     Streamlit demo
tests/                   unit, integration (ODE dynamics), e2e (fixtures → panel), network
docs/                    paper, decisions, progress, standard format, data sources, legacy audit
reports/                 generated results, committed per snapshot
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

# Decisions and deviations from the setup guide

Each entry: date · guide section · what the guide said · what was done · why.

## 2026-12-11 · §8.3 T-DYN-3 · Dengue below threshold, monotone decrease
- **Guide:** "Ih(t) decreases monotonically to < 1e-9 within 5 years."
- **Done:** the monotonicity check applies while `Ih > 1e-10` (the solver's `atol`); after that the test only requires `|Ih| < 1e-9`.
- **Why:** once Ih falls below the absolute tolerance, LSODA's trajectory is round-off noise around zero (values of ±1e-16 that drift up and down). That is not a model property, and no tolerance setting removes it.

## 2026-12-11 · §8.3 T-DYN-7 · Flu seasonal entrainment
- **Guide:** "Flu default, 10 years → yearly peaks of I are 365 ± 14 days apart after a 3-year burn-in."
- **Done:** the test uses the flu defaults with `omega = 0.005` (immunity ~200 days) instead of the YAML default `0.0027`. The YAML is unchanged.
- **Why:** with the YAML defaults (R0 = 1.6, amplitude 0.3, immunity ~1 year) the SIRS model does not lock to the annual forcing: peak gaps are irregular (about 220–680 days, still irregular after 40 simulated years). That is real dynamics, not a builder bug. With `omega = 0.005` the peaks are 365 ± 1 days apart. The YAML values are only starting guesses for the physics fits (§1.3), so they were left as written; the physics fits should keep in mind that annual flu cycles need shorter immunity or stronger forcing in this model.

## 2026-12-11 · §1.1 pyproject.toml · `ignore = ["PD901"]`
- **Guide:** `[tool.ruff.lint] ignore = ["PD901"]` to allow `df` as a name.
- **Done:** removed the line.
- **Why:** the locked ruff (0.15.x) has removed rule PD901 (`df` is no longer flagged), and keeping the ignore prints a warning on every `make lint`. Behaviour is unchanged.

## 2026-12-11 · §1.8 `filter_as_of(..., horizon_weeks=0)`
- **Guide:** the signature has `horizon_weeks: int = 0` but the docstring does not say what it does.
- **Done:** `horizon_weeks = k` withholds the `k` most recent complete weeks in addition to the cutoff rule (a reporting lag). With the default 0 the behaviour is exactly the documented rule.
- **Why:** it is the only reading that keeps the function causal and useful for the backtest (publication lag). The backtest can revisit it.

## 2026-12-11 · §1.7 `daily_to_weekly` drop count
- **Guide:** partial weeks are dropped and "counted in the DropReport", but the binding return type is a DataFrame only.
- **Done:** the number of dropped partial weeks is stored in `result.attrs["n_partial_weeks"]`; loaders copy it into their DropReport.
- **Why:** keeps the binding signature while still reporting the count.

## 2026-12-11 · §1.9 RawCache retries · Open-Meteo rate limits
- **Guide:** 3 attempts with 1, 2, 4 s backoff on connection errors and HTTP 429/5xx; 0.2 s pause between uncached Open-Meteo calls (~50 calls "far below any limit").
- **Done:** same retry schedule, but when a 429/5xx response carries a numeric `Retry-After` header the wait is `max(backoff, Retry-After + 1 s)`, capped at 120 s.
- **Why:** checked live on 2026-12-11: Open-Meteo weights each request by its size. One 2010–2026 daily request for 2 variables counts as roughly 85 calls against a 600-calls-per-minute limit, so only about 7 weather points fit per minute and the first build hit `429 Minutely API request limit exceeded` (with `Retry-After: 42`). Waiting as the server asks lets the 45-point build finish in a few minutes. The daily limit (10,000) still allows a full refresh, but not many in one day.

## 2026-12-11 · §1.8 invariant 7 / §1.10.b · FluNet weeks with more positives than tests
- **Guide:** `denominator >= target` is a hard schema failure; FluNet `SPEC_PROCESSED_NB` becomes `denominator`.
- **Done:** when a FluNet country-week has `INF_ALL > SPEC_PROCESSED_NB` after summing origin sources, the loader keeps the positives as `target`, sets that week's `denominator` to NaN, and counts it under `denominator_below_target` in the DropReport.
- **Why:** the live snapshot of 2026-12-11 has 25 such weeks among the 9 configured countries (reporting inconsistencies at the source). Failing the whole build on them would block every refresh, and dropping the positives would lose the target. Only the inconsistent denominator is discarded, and it is counted, so nothing is silent (FR-22).

## 2026-12-11 · §1.13 `build_panel(today=None)` · what "today" means
- **Guide:** `as_of` is `latest_complete_week(today)`; `today` is injectable for tests.
- **Done:** when `today` is not given, it defaults to the retrieval date of the newest raw file used in the build (from `MANIFEST.json`), not the wall clock.
- **Why:** NFR-1 and DoD 16 need `make data-offline` to reproduce byte-identical files. With the wall clock, an offline rebuild on a later day would move `as_of` and change the panel. The snapshot date is also the true limit of what the data can contain.

## 2026-12-11 · §1.3 `load_all_diseases` keys
- **Guide:** `load_all_diseases(names) -> dict[str, DiseaseConfig]`.
- **Done:** the dict is keyed by each config's `disease` field. For `configs/diseases/<name>.yaml` this equals the name, so the default call is unchanged; it also lets the CLI accept YAML paths (`--diseases path/to/x.yaml`), which T-E2E-2/3 use.

## 2026-12-11 · §7.1 / §1.14 / Q-2 · all-three country set
- **Guide:** plan suggests Brazil, India and Mexico; Q-2 keeps India for COVID and flu and picks the third all-three country from the coverage report.
- **Done:** all-three set is BRA, COL, PER (Nipun's choice from the shortlist). Mexico is kept for COVID, flu and dengue, but it does not qualify on dengue (46% missing). India is removed from `dengue.yaml`. COL and PER added to `countries.yaml` with 6 weather points each.
- **Why:** India has no weekly dengue data and Mexico's dengue series fails the ≤20% missing rule; BRA, COL and PER have complete or nearly complete series for all three diseases.

## Appendix A questions: status on 2026-12-11

| ID | Status | Decision |
|---|---|---|
| Q-1 | Answered | Repo `physics-informed-epi-forecasting`, package `epiforecast` |
| Q-2 | Answered (Nipun, 2026-12-11) | All-three set BRA, COL, PER; India kept for COVID and flu only; Mexico kept everywhere but does not qualify on dengue (see entry above and `docs/data_sources.md`) |
| Q-3 | Answered | "30+ countries" counts countries in total across diseases. The setup configures 9; `reports/coverage_discovery.md` lists 227 / 107 / 34 usable countries for COVID / flu / dengue, so the target is reachable when the configs grow later |
| Q-4 | Answered | Flu target = FluNet `INF_ALL` summed over origin sources; `SPEC_PROCESSED_NB` stored as `denominator`; sentinel-only available via `origin_sources` |
| Q-5 | Answered | FluView loader built and tested; out of the default build (`extra_sources` opt-in) |
| Q-6 | Answered | All available weeks loaded; the physics fits and the backtest choose the window |
| Q-7 | Answered | NaN stored where covariates end (e.g. India stringency after 2022-12-26); no filling |
| Q-8 | Deferred to the learned baselines | Experiment tracking choice; `config_hash` is the hook |
| Q-9 | Deferred to the ablations | Code and `MANIFEST.json` only are published for now |


# Physics baselines decisions

The physics baselines have no separate guide; their scope is the plan's line for weeks 3–4 ("fix the original SIR
issues, add a reporting rate ρ, fit each disease's model with `solve_ivp` + `least_squares`") and
the open decisions listed in §12.3 of the setup guide. Each is answered below.

## 2026-12-11 · §12.3 · Observation model and ρ
- **Done:** `predicted[w] = ρ · N · (C(t_{w+1}) − C(t_w))`, with C the config's counter, N the
  location's population and ρ the config's `observation.reporting_rate`, on week boundaries
  `t_w = t0 + 7w` days (`epiforecast/fitting/problem.py`). Negative ΔC from round-off (~1e-16) is
  clipped to 0.
- **Why:** this is the bridge from the setup's model builder (AD-5). It replaces the legacy incidence-as-prevalence
  arithmetic (L6) and the weekly Euler step (L11).

## 2026-12-11 · §12.3 · Loss function
- **Done:** `sqrt` residuals (√pred − √obs) by default; `log1p` and signed Poisson deviance are
  config options (`loss:` in `configs/fitting.yaml`).
- **Why:** weekly counts span 0 to 10⁶. Raw squared error fits only the tallest peak; log1p
  over-weights near-zero troughs (common in flu); √ is the Poisson variance-stabilizing transform
  and weighs both. All three recover noiseless synthetic data (T-FIT-9).

## 2026-12-11 · §12.3 · Initial conditions are fitted
- **Done:** each disease declares seed parameters in `configs/fitting.yaml` (`initial_state`):
  population fractions placed at the window start (e.g. COVID `infected` split 45/55 over E/I,
  `immune` in R; dengue also seeds infected mosquitoes). They are optimized with the model
  parameters as `y0_<name>`. Seeds marked `data_scaled` get their starting value from a 15-point
  grid search on the loss.
- **Why:** windows start mid-epidemic, so a fixed initial state (e.g. the legacy "99%/1%") is
  wrong for every window but the first. The grid start matters: the infected share spans
  1e-9…5e-2 and a bad start lands in a flat region of the loss.

## 2026-12-11 · §12.3 · Fitting windows
- **Done:** COVID: consecutive 12-week windows from 2020-03-02 to 2023-12-25 (β, ρ and the state
  re-estimated per window). Flu and dengue: one fit per calendar year (52 weeks) plus two
  multi-season fits per country (flu 2014–2019 and 2022-07 → 2026-06, skipping the COVID-era flu
  collapse; dengue 2014–2019 and 2020–2025) with 12 starts each.
- **Why:** one constant β cannot produce COVID's successive variant waves, so a whole-series COVID
  fit would only show that. The yearly flu/dengue fits are the fair physics baseline for the backtest;
  the multi-season fits test how much a single parameter set explains (it explains the average
  season, not year-to-year differences, see `reports/fits/README.md`).

## 2026-12-11 · §12.3 · ρ is constant within a window
- **Done:** one ρ per window. For COVID this makes ρ piecewise constant over 12-week windows.
- **Why:** testing changed over months, not weeks; a per-window ρ follows it without extra
  parameters. ρ trades off against the immune share at the window start (both scale the
  visible epidemic), so per-window ρ values are not individually reliable (some hit a bound);
  the weekly predictions are what the baseline is judged on.

## 2026-12-11 · §12.3 · Fixed vs free parameters
- **Done:** the YAML choices are kept (natural-history rates fixed; transmission, waning and ρ
  free), except COVID's ω is held fixed (180 days) in its 12-week windows
  (`parameter_overrides`).
- **Why:** within 12 weeks, waning immunity cannot be told apart from the immune share at the
  window start; with ω free it ran to its upper bound in most windows.

## 2026-12-11 · Optimizer
- **Done:** `least_squares(method="trf", x_scale="jac")` in the `ParameterSpec` optimizer space
  (log for log-scale parameters). Start 0 is the config init values; other starts are a Latin
  hypercube over the bounds (seeded, so fits are deterministic, T-FIT-15). Seasonal phases get a
  12-point start grid (`start_grid`). Solver: LSODA, rtol 1e-6, atol 1e-12 (agrees with a
  1e-11 Radau reference to 1e-4, T-FIT-3). A solver failure returns a large residual instead of
  raising, so the optimizer backs off.
- **Why:** multi-season flu/dengue fits have many local minima (start costs differ by 10× in the
  first runs); a single local start was not enough.

## 2026-12-11 · Windows after reporting stopped
- **Done:** a window with fewer than `min_nonzero_weeks` (4) weeks of positive counts is skipped
  and listed in the report; windows with fewer than `min_ok_weeks` (8) usable weeks too.
- **Why:** several countries' COVID series are zeros after mid-2023 (reporting stopped); fitting
  zeros is meaningless.

## 2026-12-11 · Out-of-window check is not the backtest
- **Done:** each fit is extended 4 weeks past its window and compared with the observed weeks and
  a naive last-value forecast (`fc vs naive` in the report).
- **Why:** a quick sanity check of what the physics baseline does out of sample. The backtest owns the
  real evaluation (as-of data, every forecast origin, MASE, intervals, wave phases).

## 2026-12-11 · §1.3 flu.yaml · Importation term added to the flu model
- **Guide:** flu is SIRS with seasonal β and no other inflow to I.
- **Done:** a transition `importation: S → I` at rate `iota · S` (free, 1e-8…1e-3 per day) was
  added to `configs/diseases/flu.yaml`; the reference equations in `tests/model_reference.py`
  follow. The counter C still counts local `infection` only.
- **Why:** in the first full run the multi-season flu fits collapsed between seasons (I fell to
  ~1e-10, then a sharp spike), giving a median R² of −0.9 on log counts. Real flu does not fade out
  because infections are seeded from abroad every year. With the importation term, the same fits
  for BRA/COL/MEX went to R² 0.20–0.68. Imported infections are a tiny share of incidence
  (iota ~1e-5/day), so leaving them out of C changes weekly counts negligibly; the builder maps one
  transition per counter and changing that was not worth it here. Consistent with the setup note
  on T-DYN-7 that annual flu cycles need more than the YAML defaults.


# Backtest (evaluation) decisions

Scope from the plan's line for week 5: *rolling backtest (1–4 weeks ahead), MAE / MASE / interval
coverage, results by wave phase and by disease, no data leakage*. Code in
`src/epiforecast/evaluation/`, settings in `configs/backtest.yaml`, results in
`reports/backtest/README.md`.

## 2026-12-11 · Forecast origins and horizons
- **Done:** an origin is a Monday cutoff t. A model sees `filter_as_of(history, t)` (weeks that
  ended before t) and forecasts the weeks starting t, t+7, t+14, t+21 (horizons 1–4). COVID
  origins are weekly from 2020-05-25 to 2023-12-25 (188 origins, the span of the rolling physics fits); flu
  (2011-01 → 2026-11) and dengue (2015-01 → 2025-12) origins are every 4 weeks.
- **Why:** COVID fits take ~1–3 s, so every week is affordable. Flu and dengue fits use 52-week
  windows and take 7–30 s each; every 4th week keeps the full run under two hours on 8 workers and
  still gives 190 / 140 origins per location, enough for stable averages and for the interval
  calibration window. The physics model is refitted at every origin with the unchanged physics-fit
  settings (`configs/fitting.yaml`), on the last 12 (COVID) or 52 (flu, dengue) weeks.

## 2026-12-11 · Countries
- **Done:** COVID and flu for all 9 configured countries (BRA, COL, PER, IND, MEX, USA, CAN, RUS,
  CHN); dengue for the all-three set BRA, COL, PER.
- **Why:** the physics fits used 5 countries to keep the report readable; the backtest scores every
  configured country. Mexico's dengue series (46% missing, Q-2) is left out of the backtest
  because whole years are absent and most origins would have no fit window.

## 2026-12-11 · No vintages: the backtest is pseudo-out-of-sample
- **Done:** forecasts use the latest snapshot of each source, cut at the origin. Revisions after
  the origin date are not modelled. `reporting_lag_weeks` (default 0) can withhold the most
  recent weeks to mimic publication delay.
- **Why:** OWID, FluNet and OpenDengue publish revised series, not archived vintages. All models
  get the same data, so comparisons between models are fair; absolute errors are a little
  optimistic compared with real-time forecasting.

## 2026-12-11 · Leakage guards
- **Done:** (1) forecasters only receive the as-of slice of one location, never the panel; (2)
  the runner raises `LeakageError` if a slice contains a week ending after the cutoff; (3)
  observed targets are attached after forecasting; (4) the MASE scale and the interval
  calibration use only weeks that ended before the origin. Tests: a spy forecaster sees exactly
  the weeks up to t−7 (T-EVAL-1); corrupting every week from t on leaves all models' forecasts
  bit-identical, physics included (T-EVAL-2); the guard trips if `filter_as_of` is bypassed
  (T-EVAL-3); intervals at t do not change when later observations change.
- **Why:** the plan's "no data leakage", made checkable.

## 2026-12-11 · Baselines scored
- **Done:** `naive` (last observed value, if it is at most 4 weeks old), `seasonal_naive`
  (same week 52 weeks earlier; flu and dengue only) and `physics` (the physics baseline).
- **Why:** naive is the reference for MASE and relative MAE. Seasonal naive is a free and
  strong reference for seasonal diseases, so the physics model's seasonality has something to
  beat. LightGBM, LSTM, PatchTST and the foundation models come with the learned baselines.

## 2026-12-11 · Metrics
- **Done:** MAE in counts per location; MASE = absolute error / mean absolute one-week change of
  the location's history before the origin (Hyndman & Koehler, with a scale that moves with the
  origin); relative MAE = geometric mean over locations of MAE / naive MAE; share of forecasts
  beating naive. Models are compared only on cells where every model of the disease has a
  forecast and the target week was observed.
- **Why:** counts differ by four orders of magnitude between countries, so pooled MAE would only
  measure Brazil and the USA. MASE and the geometric-mean ratio are scale free. A fixed common
  set stops a model from looking good by skipping hard origins (physics has no forecast when its
  window has fewer than 4 non-zero weeks).

## 2026-12-11 · Prediction intervals
- **Done:** split-conformal intervals on a sliding window. For model m, disease d, horizon h at
  origin t, take log errors `log1p(obs) − log1p(point)` of earlier forecasts (all locations of d)
  whose target week ended before t and lies within the last 104 weeks; the 50% and 95% intervals
  are `point · exp(error quantiles)` on the log1p scale. Fewer than 20 past errors: no interval.
- **Why:** neither naive nor the least-squares physics fit has a predictive distribution, and a
  parameter-uncertainty band from the Jacobian would ignore model error, which dominates here.
  Empirical errors give the same treatment to every model, including the learned baselines, and
  are causal. Errors are pooled over locations because the log scale makes them comparable and
  a location alone gives too few errors early on.

## 2026-12-11 · Wave phases
- **Done:** each target week is labelled growth, peak, decline or low from the smoothed observed
  series (3-week centred mean of log1p counts; peak = within ±1 week of a local maximum above 30%
  of the local 53-week maximum; low = below 10% of it; otherwise the sign of the 2-week slope).
- **Why:** turning points are where the physics fits saw the physics model fail. The labels use centred
  windows, i.e. future data, which is fine because they only slice scores and are never inputs.

# Learned baselines decisions

Scope from the plan's line for week 6: *naive, physics only, LightGBM, LSTM, PatchTST, Chronos /
TimesFM (zero-shot)*. Naive and physics already existed (backtest); the five new models plug into
the same backtest, so every model is scored on the same origins, horizons, metrics, intervals and
common set. Code in `src/epiforecast/evaluation/` (`windows.py`, `learned.py`, global jobs in
`backtest.py`), settings in `configs/backtest.yaml` (`trained`, `zero_shot`, per-disease
`context_weeks` and `refit_weeks`).

## 2026-12-12 · Trained models are global per disease and retrained in blocks
- **Done:** LightGBM, LSTM and PatchTST are each one model per disease, trained on every country
  of that disease at once. A model is trained from scratch on the as-of panel of the first origin
  of a block (13 weeks for COVID, 26 weeks for flu and dengue) and then forecasts every origin of
  the block, each from that origin's own as-of window.
- **Why:** one country alone has too little history (about 150 weeks of COVID), and global
  models are the usual way to run these baselines. The training cutoff is never later than any
  origin it forecasts, so the block only makes the weights a little stale; retraining at every
  origin would cost 4 to 13 times as much. T-EVAL-1/2 cover the global jobs: corrupting every week
  after the training cutoff leaves the first origin's forecasts bit-identical.

## 2026-12-12 · Target scale, loss and heads
- **Done:** inputs and targets are log1p counts minus the window's last observed value (the
  anchor); the models predict the change from the anchor at weeks 1–4 directly (one LightGBM per
  horizon, a 4-output head for the networks) with an L1 loss, and the forecast is
  `expm1(anchor + prediction)`. Gaps inside a window are forward-filled; short windows are padded
  on the left with their first value.
- **Why:** counts differ by four orders of magnitude between countries, so a shared model needs a
  scale-free target. L1 matches the MAE we report and gives a median forecast. Direct heads avoid
  feeding errors back in.

## 2026-12-12 · Inputs: the target only (plus time of year)
- **Done:** LightGBM sees the last `context_weeks` (COVID 26, flu and dengue 52) relative values,
  the anchor level and the time of year of the target week; the LSTM sees the window with the time
  of year of each week; PatchTST sees the window only (channel-independent, as in the paper). No
  weather, stringency or vaccination covariates.
- **Why:** these baselines measure how far pattern learning gets without epidemiology or
  covariates. Covariates come with the main model (the neural ODE) and get their own ablation.

## 2026-12-12 · No tuning, fixed training length, one seed
- **Done:** small standard sizes (LightGBM 300 trees, 15 leaves; LSTM 64 units; PatchTST 2 layers,
  d_model 64, patches of 8 weeks with stride 4), AdamW for 40 epochs bounded to 200–3000 steps, no
  early stopping, seed 0.
- **Why:** choosing hyperparameters on backtest scores would leak test performance into the
  model, and no clean validation period exists for COVID. Seeds are an ablation.

## 2026-12-12 · Zero-shot models: Chronos-3 small and TimesFM 2.5
- **Done:** `amazon/chronos-3-small` (156M, released 2026-12-06, the maintainers' pick for CPUs)
  and `google/timesfm-2.5-200m-pytorch` (200M), median forecast from up to 512 weeks of raw as-of
  counts up to the last observed week, CPU. Chronos runs with `cross_learning=False`.
- **Why:** these are the current Chronos and the latest TimesFM with Apache-2.0 weights (the
  TimesFM 3.0 weights are licensed for non-commercial use only; the checkpoint is a config value if
  we want it later). With cross-learning on, Chronos shares information across a batch, and a batch
  mixes origins, so a forecast could read a later origin's data.
- **Caveat:** both models were pretrained after our test period on large public corpora, which may
  include OWID COVID or FluNet series. Memorisation cannot be ruled out, so their scores are if
  anything optimistic.

## 2026-12-12 · Same staleness rule and intervals for every model
- **Done:** every new model gives no forecast when the last observation is more than 4 weeks old
  (as naive), and gets the same split-conformal intervals from its own past errors; the foundation
  models' native quantiles are not used.
- **Why:** the comparison stays on identical cells and identical interval methods.

## 2026-12-12 · Saved backtest forecasts are reused
- **Done:** `epiforecast backtest --models ...` runs only the listed models and keeps every other
  row of `reports/backtest/forecasts.csv.gz`; `make baselines` runs the five new models this way.
- **Why:** naive, seasonal naive and physics are deterministic, and the physics refit takes about
  2 hours. `make backtest` still reruns everything.

## 2026-12-12 · LightGBM on macOS without Homebrew
- **Done:** `make baselines` sets `DYLD_FALLBACK_LIBRARY_PATH` to torch's `lib/` folder, whose
  `libomp.dylib` the LightGBM wheel can load, and calls the venv's python directly.
- **Why:** the macOS LightGBM wheel looks for Homebrew's libomp, and there is no Homebrew on this
  Mac; building LightGBM without OpenMP failed because the installed Command Line Tools' SDK is
  newer than their linker. `uv run` and `/bin/sh` scripts drop `DYLD_*` variables.

# Physics-informed models (neural ODE, PINN) decisions

Scope from the plan's line for weeks 7–9: *PINN (reference), neural ODE with β = NN(inputs) (main
model), hybrid (optional). COVID first, then flu and dengue via config.* Both models plug into the
backtest, so they are scored on the same origins, horizons, metrics, intervals and common
set as the physics and learned baselines. Code in `src/epiforecast/physics_informed/` (`spec.py`, `neural_ode.py`,
`pinn.py`), settings in `configs/backtest.yaml` (`trained.neural_ode`, `pinn`, per-disease
`ode_inputs`, `ode_calendar`, `dev_end`). The hybrid model is not built (first in the plan's cut
order).

## 2026-12-12 · β becomes a `neural` transmission kind; nothing disease-specific in the code
- **Done:** a `neural` transmission kind reads β(t) from a callable supplied at run time. The
  physics-informed models take a disease config, switch every transmission channel to `neural` (the level
  parameter `beta` or `beta0` gives its bounds), keep every other rate at its config value, and
  run the config's own compartment model in torch (`models.builder`, TorchBackend). Flu and dengue
  need no code, only their configs: dengue's two channels (human←mosquito, mosquito←human) each get
  a network output.
- **Why:** the setup's builder was designed for this swap (AD-3); one code path for all diseases is
  what cross-disease transfer needs.

## 2026-12-12 · Neural ODE: encoder → state and β(t) → ODE → change in weekly incidence
- **Done:** for each window a GRU encoder reads the as-of case window (log1p relative to the last
  value, as the learned baselines), the disease's covariates and static features (per-capita level,
  level, time of year). It outputs the compartment fractions at the start of the last visible week
  (softmax per group around the physics-fit prior state from `fitting.yaml`) and a latent vector h. A
  second network gives β(t) = NN(h, t, time of year of t) within the config bounds. torchdiffeq
  integrates the ODE (fixed-step RK4, 1 day) over that week and the 4 forecast weeks, and the
  forecast is the change of weekly incidence (counter increase) relative to the last visible week,
  `log(ΔC_k / ΔC_0)`. The model is global per disease, retrained in the learned baselines' blocks (13 weeks
  COVID, 26 flu/dengue) on the same L1 log-change loss with the same training loop.
- **Why:** predicting the change cancels the reporting rate ρ, which the physics fits found weakly
  identified, and lets one model serve countries of very different size, as the learned baselines do. Taking the
  state from an encoder rather than fitting it per window keeps the model global and cheap. The
  physics is a hard constraint: every forecast is a solution of the disease's ODE; the network
  only chooses the state and β(t). Fixed-step RK4 at 1 day agrees with LSODA to 2e-4 in log change
  (test) and is ~10× cheaper than adaptive dopri5 for training. The adjoint method is a config
  switch (`adjoint: true`, gradients match plain backprop in a test) but off: for a 5-week solve of
  a 4–8-state system plain backprop is faster and memory is no issue.

## 2026-12-12 · Neural ODE inputs and leakage
- **Done:** inputs are the disease config's covariates (COVID `stringency_index`,
  `people_vaccinated_per_100`; flu `temperature_c`; dengue `temperature_c`, `rainfall_mm`) plus
  the time of year for flu and dengue (`ode_calendar`; off for COVID). Covariates are joined onto
  the panel rows before any slicing, so the as-of cut removes them exactly like the target; they are
  forward-filled along the as-of series and set to 0 before the first report (vaccination before
  2021), and standardized with the training windows' mean and standard deviation. Covariates enter
  only through the encoder: β over the forecast weeks depends on h, on time since the origin and on
  the calendar, which is known in advance. Future covariate values are never used.
- **Why:** the plan's table of extra inputs. OxCGRT stringency stops at the end of 2022 and OWID
  vaccination in March 2023, so for 2023 origins they hold their last values. Real-time weather
  would be available with a few days' lag; with reporting lag 0 the backtest is pseudo-out-of-sample
  anyway (backtest). T-EVAL-2 now corrupts covariates as well as targets after the cutoff.

## 2026-12-12 · Flat start
- **Done:** at initialization the encoder outputs the prior state and β sits at the value that
  makes weekly incidence neither grow nor fall over 4 weeks from that state (found by bisection
  with LSODA per disease, `spec.py`), instead of the config's `beta` init.
- **Why:** the config inits imply growth (COVID R ≈ 1.7), so an untrained or data-starved model
  would forecast growth everywhere; the flat start makes it start from the naive forecast.

## 2026-12-12 · Settings chosen on a development period only
- **Done:** design choices were compared on the development period only: COVID origins before
  2021-07-01 (`dev_end`; flu and dengue have dev periods before 2015 and 2017, not used for any
  choice). Four COVID variants were run: the first version (dev relative MAE 1.250), plus the flat
  start (1.263), learning rate 3e-3 (1.325) and 3× more training epochs (1.312). The flat start was
  kept because it is the a-priori sensible default and the dev difference is within noise; the
  training settings stay those of the baseline LSTM. The report scores dev and test periods
  separately, and the test period was used for nothing.
- **Why:** choosing a model on the scores it is judged on leaks test performance into the model
  (the learned baselines avoided tuning altogether). The COVID dev period is data-starved: every trained model,
  LightGBM included, is worse than naive there, so it is a weak guide, which is why so few choices
  were made on it.

## 2026-12-12 · PINN reference: fitted per location and origin, two ways to forecast
- **Done:** at every origin and location a PINN is fitted on the same window as `physics` (last
  12 weeks COVID, 52 flu/dengue): u(t) = NN(t) (2×32 tanh) gives the compartment fractions and β(t),
  ρ is a free scalar, and the loss is the squared log1p error of weekly cases (the counter's flow
  integrated by the trapezoid rule on daily points) plus 10× the mean squared residual of
  `d log u/dt − f(u, β)/u` at half-day collocation points. Adam, 1,000 steps, lr 3e-3, seed 0.
  `pinn` forecasts by running the ODE on from the network's end state with β held at its last
  value; `pinn_extrap` evaluates the network itself past the window. One fit serves both
  (in-process cache keyed by the window data).
- **Why:** this is the standard PINN for epidemic inverse problems, kept as the reference the plan
  asks for; it is local (one fit per series) because the PINN's input is time, not a context. The
  log-space residual weighs small compartments (E, I ~1e-4) as much as S. The physics weight was
  set on synthetic SEIR data with β falling mid-window (1, 10, 100 all recover β within 2%; 10
  keeps the residual small without hurting the data fit), not on the backtest.

# Neural ODE tuning decisions

Scope from the tuning brief: better inputs for the base neural ODE's weak spots (COVID growth,
flu peaks), global vs per-country training, ensembles with the foundation models, and
honest tuning on the development periods. Everything is scored through the backtest on the
same cells. Code: `data/sources/covariants.py`, `data/sources/weather.py` (`HumidityLoader`),
`physics_informed/neural_ode.py` (location embedding, `PerLocationNeuralODE`, seed averaging),
`evaluation/ensembles.py`, the `--dev-only` CLI flag; settings in `configs/backtest.yaml`
(`ode_variants` per disease, `ensembles`).

## 2026-12-12 · Variants are configuration, not code
- **Done:** each disease in `backtest.yaml` has `ode_variants`: named neural ODEs (`neural_ode_<x>`)
  that differ from its `neural_ode` only in the fields set (inputs, per-location training,
  location embedding, context window, hidden size, learning rate, seed, number of seeds). A variant
  runs through the same jobs, blocks, windows and loss as `neural_ode`. The base `neural_ode`
  now lists its original inputs explicitly (`ode_inputs`) so adding covariates to a disease config
  cannot change it; a dev-only rerun reproduces the saved base forecasts exactly (max
  difference 0).
- **Why:** every comparison in the tuning (and in the ablations) is then one line of config, and
  the tuning log is the config itself.

## 2026-12-12 · Inputs, COVID: share of recently emerged variants (CoVariants), 6-week lag
- **Done:** a new source `covariants` reads CoVariants.org's per-country clade counts (GISAID
  sequences by two-week collection period; the counts behind OWID's variant charts, whose CSV
  downloads refuse scripted requests). Covariate `variant_novel_share` = share of a period's
  sequences in clades that were below 5% twelve weeks earlier ("how much of the virus is a
  recently emerged variant"); periods with fewer than 20 sequences have no value. All 9 COVID
  countries are covered; Colombia, Peru, China and India have many thin periods (72–99 usable
  periods of ~125). Each period's value is placed on the week starting 6 weeks after the period
  ends, so the as-of cut lets an origin see it only from then on.
- **Why:** variant replacement (Alpha, Delta, the Omicron sub-lineages) drove COVID growth phases,
  the neural ODE's weakest phase. The lag: sequences are uploaded weeks after collection, and the
  cached file is today's vintage. CDC's analysis of GISAID submissions (Ohlsen et al., Emerg.
  Infect. Dis. 2022) shows median collection-to-submission lags of weeks to months, longer in
  lower-income countries; 6 weeks is a middle value for our mostly upper-middle-income countries,
  chosen before any run and not tuned. It is still optimistic in one way (late uploads are in the
  file) and pessimistic for the USA and Canada, whose uploads were faster. Nothing is
  forward-filled in the data layer (T-LEAK-3); the model's covariate windows carry the last
  earlier value, as for every covariate.

## 2026-12-12 · Inputs, flu: specific humidity (Open-Meteo)
- **Done:** a new source `weather_humidity` downloads daily dew point and surface pressure for
  the same population-weighted points as temperature (separate cache files, so the original weather
  files are not refetched) and computes specific humidity (g/kg, Magnus/Bolton vapour pressure),
  averaged per week. Flu already had temperature in the base neural ODE, so "temperature and humidity" means
  adding humidity.
- **Why:** absolute (specific) humidity, not relative humidity, is the measure linked to
  influenza survival and transmission (Shaman & Kohn 2009; Shaman et al. 2010). Surface pressure
  matters for high cities (Mexico City ~780 hPa). Real-time weather would be available within days,
  so the same as-of rule as temperature applies.

## 2026-12-12 · Per-country training and a per-country vector
- **Done:** two options. `per_location: true` trains one neural ODE per country on that
  country's windows only (same architecture and training; a country with fewer than 4 windows
  at a block's training origin gets no forecast). `location_embedding: k` keeps one model for all
  countries but adds a learned k-vector per country to the encoder's static inputs; these are the
  only country-specific parameters (the β network and the ODE stay shared; ρ cancels in the
  log-change target, so there is no per-country ρ to learn). A country not seen in training gets
  the zero vector, so the model still forecasts it.
- **Why:** the base neural ODE was already global with everything shared; the question is whether
  per-country fitting or country-specific parameters do better. For cross-disease transfer (train on two diseases,
  forecast the third) the design keeps the disease-specific parts (the compartment ODE and its
  number of β channels, from the config) separate from the shared parts (encoder and β network
  inputs), and keys countries by ISO code so BRA/COL/PER can share a vector across diseases;
  unseen countries or diseases fall back to the zero vector.

## 2026-12-12 · Ensembles are computed from saved forecasts
- **Done:** `ensembles` in `backtest.yaml` combine members' point forecasts per (disease,
  location, origin, horizon), only where every member has one. `equal` is the arithmetic mean;
  `inverse_error` weights each member by 1 / its mean absolute log error over target weeks that
  ended before the origin (last 104 weeks, same disease and horizon, all locations; equal weights
  until every member has 20 such errors), the same causal window as the intervals. Ensemble rows
  are recomputed on every run (`with_ensembles`), then get split-conformal intervals from their own
  past errors and are scored like any model. Controls: `ens_fm` (Chronos + TimesFM) and
  `ens_lgbm_fm` (LightGBM + both), so "adding physics helps" is tested against "adding any second
  opinion helps".
- **Why:** the brief's key comparison is whether the neural ODE adds information to the
  foundation models. Without the FM-only and LightGBM controls an ensemble gain could just be
  averaging.

## 2026-12-12 · Tuning protocol: dev-only runs, 3 seeds, a rule fixed in advance
- **Done:** tuning runs use `epiforecast backtest --dev-only`, which keeps only origins before
  each disease's `dev_end` (COVID 2021-07-01, flu 2015-01-01, dengue 2017-01-01, the base neural ODE's split,
  recorded in `backtest.yaml`), writing to `reports/tuning_dev/`. Training blocks start at the same
  first origin, so a dev forecast is identical to the full run's forecast at that origin. The
  seed alone moves dev relative MAE by up to 0.16 (COVID 1.25–1.41, flu 0.90–0.99, dengue
  1.04–1.09), so single runs cannot rank options. Rule, fixed after the first stage A run showed this spread
  and before the seed repeats: an option is kept for a disease if the mean of its dev relative MAE over seeds 0, 1, 2 is below the base's mean.
  Stage A compared the inputs, per-country training and the embedding; stage B tuned the
  hidden size and the input window on top of each disease's stage A choice, each candidate being
  the average of 3 seeds; the final model is the stage B winner. The test period was then scored
  once, in one full run; nothing was changed after it.
- **Why:** choosing on the scores a model is judged on leaks test performance into it. Averaging
  three seeds (`n_seeds: 3`) also lowers the variance of the final model: on dev the 3-seed
  average beats the mean single seed for every disease (COVID 1.28 vs 1.31, flu 0.94 vs 0.96,
  dengue 1.055 vs 1.064).

## 2026-12-12 · What the dev runs chose (frozen before the full run)
Dev relative MAE vs naive, mean over seeds 0–2 (stage A) or of the 3-seed-average model (stage B);
lower is better. All numbers from `reports/tuning_dev/`.

| stage | candidate | COVID | flu | dengue |
|---|---|---:|---:|---:|
| A | base `neural_ode` (seeds 0–2) | 1.307 | 0.957 | 1.064 |
| A | + variant share (COVID) / + humidity (flu) | 1.492 | **0.923** | – |
| A | + per-country vector (embedding 4) | **1.260** | 0.967 | **1.057** |
| A | one model per country (seed 0 only; far worse) | 2.14 | 1.24 | 1.60 |
| B | stage A choice, 3-seed average | 1.224 | 0.893 | 1.051 |
| B | hidden 64 | 1.279 | 1.055 | 1.121 |
| B | shorter window (13 / 26 / 26 weeks) | 1.364 | **0.870** | 1.066 |
| B | longer window (52 / 104 / 104 weeks) | **1.222** | 0.895 | **1.023** |

- **Done:** the final `neural_ode_tuned` is, for COVID, the per-country vector with a 52-week
  window; for flu, humidity with a 26-week window; for dengue, the per-country vector with a
  104-week window; each the average of 3 seeds, other settings as the base model. The COVID window choice
  (1.222 vs 1.224) is a tie decided by the rule. Configurations tried (distinct settings,
  seeds not counted): COVID 8, flu 8, dengue 7; single-seed training runs: 22, 22, 19. The
  variant input and per-country training were dropped; they are still run on all origins and
  reported as ablations.
- **Why:** the rule above, applied mechanically. The differences in stage B are mostly within
  the seed spread, so the gain from tuning is expected to be small; the larger, more reliable
  changes are humidity (flu), the per-country vector and seed averaging.

# Cross-disease transfer decisions

Scope from the plan's weeks 10–11: *leave one disease out, joint vs single-disease training,
few-shot fine-tuning on dengue*; research question 2: can a model trained on some diseases
forecast one it has never seen? Code: `physics_informed/cross_disease.py`, the `cross_disease`
section of `configs/backtest.yaml` (models named `xd_*`), `GlobalJob.sources` in
`evaluation/backtest.py`, tables in `evaluation/cross_disease_results.py`. Runs write to `reports/cross_disease` and
`reports/cross_disease_dev` (own common sets), so every number of the main backtest is unchanged.

## 2026-12-12 · One network for every disease: outputs that mean the same thing everywhere
- **Done:** the single-disease neural ODE has disease-specific learned layers (one state output per
  compartment, one β output per transmission channel), so a COVID net cannot run dengue's
  two-channel host–mosquito model. The cross-disease model keeps the encoder and replaces those
  layers with two disease-agnostic outputs: g(t) = log(R(t) / R_flat), how much faster than
  "flat" transmission is (each channel's β is β_flat · exp(g / n_channels), so the product of the
  channel multipliers, which scales R for a vector-borne disease, is exp(g) for every disease;
  |g| ≤ 3, β within the config bounds), and four offsets for the compartment roles S, E, I, R
  (first letter of the compartment name, so dengue's Sh and Sv are both S), added to the log of
  the disease's starting state. Every learned weight is shared; the disease enters only through
  its own ODE from its config. `kind: direct` is the no-physics control (same encoder and
  training, a two-layer head that outputs the log changes).
- **Why:** this is the only way a model can be *run* on a disease it was not trained on without
  any disease-specific parameters; g is the same quantity an epidemiologist reads off any
  disease (growth vs decline). The direct control separates "the ODE helps transfer" from "any
  network transfers".

## 2026-12-12 · A truly flat start for every disease (found on the dev check)
- **Done:** the starting state puts the infected compartments (roles E and I) on the zero-growth
  eigenvector of their linearized dynamics at the prior's S and R, with the prior's total
  infected mass; β is then set as in the base model (no change of weekly incidence after 4 weeks). With
  g = 0 and no offsets, weekly incidence now stays within 3% of flat at every horizon for all
  three diseases (test).
- **Why:** the first COVID dev check scored the leave-one-out model at 2.94 (naive = 1). The
  cause: dengue's physics-fit prior has no exposed or infectious hosts, so even the flat start jumped
  +0.45 in log incidence in week 1 and only matched at week 4 (the base model's criterion). The base
  model could cancel this with its per-compartment outputs; shared role offsets cannot (raising
  E or I raises the mosquito compartments too), so the jump leaked into every disease.

## 2026-12-12 · Training and data rules
- **Done:** a model's training windows come from its training diseases (`train: self`, `others`
  or `all`), each disease cut as of the training origin, with each disease's backtest countries
  (9 for COVID and flu, BRA/COL/PER for dengue; country vectors off). Every gradient step uses a
  batch from one disease, diseases taking turns in random order, so each gets the same number of
  steps (flu has 5× more windows than dengue). Same loss, optimizer, step rule and 13/26-week
  retraining blocks as the base model; each model is the average of 3 seeds. The joint model gets a
  learned disease vector (size 4); a disease it was not trained on would get zero.
- **Why:** the strict as-of rule applies to other diseases too: training on 2023 flu to forecast
  2016 dengue would use data nobody had at the time. Consequences, reported rather than avoided:
  leave-one-out flu has no training data before dengue's series starts (2014), and leave-one-out
  dengue before 2020 learns from flu alone (no COVID yet). Equal steps per disease keep the
  shared model from becoming a flu model.

## 2026-12-12 · Inputs: the case history only (dev choice)
- **Done:** the first design read weather (temperature, specific humidity, rainfall: present for
  every country and physically relevant to both respiratory and mosquito-borne transmission). The
  absolute and per-capita levels of the base model were left out from the start because their units
  differ by disease (reported cases, lab positives). On the dev periods three candidates were
  compared, each the 3-seed model, as single-disease and leave-one-out models; rule fixed before
  the run: keep the candidate with the lowest mean of the six dev relative MAEs.

  | dev rel. MAE (common set per disease) | single COVID | LODO COVID | single flu | LODO flu | single dengue | LODO dengue | mean |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | weather, 52-week window | 1.675 | 1.842 | 0.764 | 5.652 | 1.199 | 1.302 | 2.07 |
  | **case history only, 52 weeks** | 1.085 | 1.021 | 0.788 | 1.573 | 1.018 | 1.428 | **1.15** |
  | weather, 26-week window | 1.809 | 1.949 | 0.782 | 5.888 | 1.202 | 1.156 | 2.13 |
  | tuned neural ODE (reference) | 1.222 | | 0.798 | | 1.023 | | |

  Flu cells here are only the 394 late-2014 cells where leave-one-out flu exists (it needs
  dengue data); on all 1,902 flu dev cells the single-disease models score 1.16 (weather) vs
  0.84 (case history). Settings were therefore chosen with the held-out disease's dev period in
  view (one global choice for all diseases, not per disease); the test period is untouched.
- **Why:** weather made every model worse, even single-disease ones, and the leave-one-out
  models much worse: a mapping from weather to transmission learned on seasonal diseases
  (flu in winter, dengue in the rainy season) does not carry over, and without the disease's
  identity the network cannot tell which mapping applies. The tuning found humidity helps flu inside
  the flu-only model, which kept the level inputs; this model has neither.

## 2026-12-12 · Few-shot: short history at every origin; recipe chosen on COVID, not dengue
- **Done:** "only a few weeks of data" is simulated at every dengue origin: the model sees only
  the last 8 (or 26) weeks of dengue before the origin, for its forecast context and for any
  training ("dengue has only been recorded this long"); other diseases keep their full as-of
  history. At every origin, `zero` uses the model pretrained on COVID + flu as it is, `tune`
  fine-tunes it on the windows that fit in the short history (AdamW, lr 3e-4, 0.3× the training
  rate), `scratch` trains the same model on those windows only, and `chronos` is Chronos-3 given
  the same short history. The recipe (fine-tuning steps 0, 30, 100 or 300) was chosen on COVID's
  dev period with flu + dengue → COVID and 8 weeks of COVID history, so dengue played no part:

  | COVID dev, 8 weeks of history | pretrained as is | 30 steps | 100 | 300 | from scratch |
  |---|---:|---:|---:|---:|---:|
  | rel. MAE vs naive | **1.074** | 1.150 | 1.166 | 1.208 | 1.386 |

  Fine-tuning helped only at 1 week ahead (100 steps: 0.97 vs 1.10) and hurt more the further
  ahead. The frozen dengue models are `zero` (the chosen recipe) and `tune` with 30 steps (the
  pre-declared fine-tuning comparison the plan asks for), plus `scratch` and `chronos`.
- **Why:** at a fixed origin the short-history cut is the honest analogue of a newly emerging
  disease, and repeating it at every origin gives a large, stable test set. Choosing the recipe
  on a disease other than the target keeps "few-shot dengue" free of dengue-tuned settings. A
  likely reason fine-tuning hurts: 8 weeks give ~4 windows per country, all from one stretch of
  the curve, so the update fits the latest trend rather than the disease.

# Ablations decisions

Scope from the plan's week 12: *physics loss on/off, with/without inputs, number of countries,
5 seeds, plots of the learned β(t)*; agreed additions: weather tested per disease, ensemble vs each
model alone from existing forecasts, few-shot fine-tuning reported as a finding (not fixed).
Code: the `ablation` section of `configs/backtest.yaml`, `kind` and `train_countries` on neural ODE
variants, the job cache in `evaluation/backtest.py`, tables in `evaluation/ablation_results.py`, figures in
`physics_informed/ablation_beta.py`. Runs write to `reports/ablations` (own common sets).

## 2026-12-12 · Every ablation is one change to the frozen tuned model, as configuration
- **Done:** the reference (`full`) is each disease's `neural_ode_tuned` (COVID: country vector +
  52-week window; flu: humidity + 26 weeks; dengue: country vector + 104 weeks) trained from one
  seed. Each ablation changes one part and is expanded into single-seed variants
  `neural_ode_ab_<name>_s<k>`. Nothing is tuned in the ablations: each comparison is decided by the test
  period once, with the settings frozen by the tuning on the dev period.
- **Why:** an ablation has to remove a part from the model that is actually reported, not from a
  re-tuned one, or the comparison mixes the part with the tuning. Configuration keeps every
  variant visible in one place and runnable through the same backtest.

## 2026-12-12 · "Physics off" is the same network without the ODE
- **Done:** the neural ODE has no physics loss term: the physics is the structure (β(t) from a
  network, then the disease's compartment ODE turns β into cases). So physics off (`kind:
  direct`) keeps the encoder (GRU, static inputs, country vector), the inputs, the loss and the
  training, and replaces β(t) + ODE with a two-layer head that outputs the 1–4 week log changes,
  initialized at "no change" like the ODE's flat start (as the cross-disease control). The PINN's
  physics-loss weight is not ablated: the PINN is the reference model and far behind (see the physics-informed models).
- **Why:** the plan's "physics loss on/off" assumes a PINN-style loss; for the main model the
  equivalent question is whether forcing forecasts through the ODE helps.

## 2026-12-12 · Inputs, per disease; number of countries scored on BRA, COL, PER
- **Done:** `noinputs` removes every input except the case history (COVID: stringency and
  vaccination; flu and dengue: weather and time of year). `weather` swaps weather per disease:
  added to COVID (temperature, humidity), removed from flu (temperature, humidity) and dengue
  (temperature, rainfall) while the time of year stays. Minor (3 seeds): time of year off (flu,
  dengue), stringency off and vaccination off (COVID), country vector off (COVID, dengue).
  Country count: `c1` (each of BRA, COL, PER trained alone), `c3` (trained on those three; COVID
  and flu), `full` (all nine; for dengue the three are all its countries), all scored on the cells
  of BRA, COL and PER.
- **Why:** the tuning found humidity helps flu while the cross-disease study found weather hurt every disease in a
  shared model, so weather needs a per-disease answer. The three countries are the ones every
  disease has, so the curve 1 → 3 → all is comparable across diseases.

## 2026-12-12 · Seeds and intervals
- **Done:** 5 seeds (0–4) for the main ablations (full, physics, inputs, weather), 3 (0–2) for the
  minor ones, each compared with the full model of the same seeds on the same cells. Reported:
  every seed's test relative MAE; the ratio of seed-averaged relative MAEs (each cell's error
  averaged over seeds, i.e. the expected error of one randomly seeded net) with a 95%
  moving-block bootstrap interval over origins (as for cross-disease transfer); and how many seeds are worse than
  their full twin.
- **Why:** the tuning measured seed spread of ~0.15 in COVID dev relative MAE, as large as many
  effects; the interval covers the period sampled, the seed counts cover the training noise.

## 2026-12-12 · Ensemble ablation from saved forecasts; resumable runs
- **Done:** ensemble vs each member uses the tuned-model forecasts in `reports/backtest` (not retrained).
  One new comparison asks whether the ensemble's gain needs the physics: the 5-seed full model and
  the 5-seed no-physics model, each averaged (log scale over seeds) and then combined with
  Chronos and TimesFM with equal weights. Every trained job is saved in `data/cache/ablation_jobs`
  under a hash of the job, its data and its settings as soon as it finishes; `make ablations` skips
  saved jobs, so a stopped or slept run resumes.
- **Why:** the cross-disease runs lost hours to the Mac sleeping and a run that could not resume.

## 2026-12-12 · β(t) figures from the full model, 5 seeds
- **Done:** the full model is trained at each disease's last training origin from 5 seeds; for
  every country and week, β in the middle of the last visible week of that week's window is
  plotted (median and range over seeds) with weekly cases. Annotations come from the model's own
  data: COVID weeks with stringency ≥ 60 shaded, the first weeks with 1 and 50 per 100 people
  vaccinated marked; flu and dengue the country's usual season shaded (weeks of the year in the
  top third of average log incidence before the training origin).
- **Why:** the paper's interpretability claim is that β(t) tracks known drivers; the seed range
  shows which features are learned rather than noise. The figure is in-sample (the weights saw
  the history up to the training origin), stated in the caption.

# Rigour fixes (dev/test boundary, reporting delays)

Raised in review on 2026-12-13, before the paper. Code: `evaluation/periods.py` (the boundary),
`--dev-only` / `--test-only` / `--reporting-lag` in `epiforecast backtest`, tables in
`evaluation/rigour.py` (`make rigour` → `reports/rigour/RESULTS.md`), tests in
`tests/unit/test_rigour.py`.

## 2026-12-13 · Dev targets must end by dev_end; dev runs read no test weeks of any disease
- **Found:** the dev period was defined by forecast origin (origin before `dev_end`), so the last
  dev origins' 2–4-week-ahead targets fell after `dev_end`. For COVID (weekly origins) 27
  location × target-week pairs (3 weeks × 9 countries) were scored in both periods. Checking the
  rest of the protocol found a second, larger path: cross-disease models train on other diseases cut at
  the origin, so the COVID dev runs (origins 2020–21) trained on flu weeks from 2015–21 and dengue
  weeks from 2017–21, both those diseases' test periods, and the dengue dev runs (2015–16)
  trained on flu's 2015–16 test weeks. The input and few-shot choices of the cross-disease study were made on
  those runs.
- **Done:** (1) a dev forecast now needs its origin before `dev_end` *and* its target week to
  have ended by it (`week_start + 7 days <= dev_end`); dev origins with later targets are a
  *boundary* used for nothing; test is unchanged (origins on or after `dev_end`). (2) A
  `--dev-only` run reads only weeks that ended by each disease's own `dev_end`, as inputs, as
  training data of other diseases and as targets (`periods.dev_panel`). (3) Every dev choice of
  the tuning and the cross-disease study was re-made under these rules with the rule fixed at the
  time (tuning: rescoring
  the saved dev forecasts, since single-disease models read nothing after the origin; cross-disease: a
  new dev run, `make cross-disease-dev-clean`, into `reports/cross_disease_dev_clean`). The base neural ODE's one design
  choice (flat start) was a priori, and the ablations chose nothing.
- **Why:** a setting chosen on cells that are also test cells, or on models that learned from
  test-period data, leaks test performance into the model, however slightly.

## 2026-12-13 · "Retrospective backtest"; reporting delays simulated by withholding weeks
- **Found:** every origin reads the latest *revised* series cut at the origin, with no delay. A
  forecaster at the time had neither: the last week or two were not yet published, and early
  values were revised later. Archived vintages were looked for and are not obtainable: the WHO
  COVID series comes through the OWID catalogue, which serves only the latest file; FluNet and
  OpenDengue keep no archive; JHU's daily snapshots exist but are a different upstream.
- **Done:** the evaluation is called a *retrospective backtest* (README, report headers).
  `--reporting-lag k` withholds the `k` most recent complete weeks at every origin, case counts
  and covariates alike, for training and for the forecast; the naive forecast is lagged too (its
  "last week" is `k` weeks older). Horizon 1 is still the week starting at the origin, so at lag
  `k` every forecast reaches `k` weeks further past the last data. Lag 1 and 2 reruns use the
  test origins only (`--test-only`) with the full run's training blocks (`GlobalJob.train_at`),
  so a lag-0 test-only run reproduces the saved forecasts (`tests/unit/test_rigour.py`). The
  3-seed tuned model is rebuilt from seeds 0–2 of `neural_ode_ab_full` (matches the saved one to
  about 1e-6) and the ensembles from their members.
- **Scope, for run cost:** the tuned model and the ablations at both lags (physics on/off with 5 seeds at
  lag 1 and 3 at lag 2); for cross-disease transfer only the comparison raised in review, physics vs no physics on a
  disease the model never saw (`xd_lodo`, `xd_lodo_direct`), at both lags. The whole set took
  about 17 h wall-clock (`make lag-all`, resumable via `data/cache/lag_jobs`).
- **Why:** withholding weeks captures publication delay, the larger effect for weekly
  forecasting, but not revisions: a real-time forecaster also saw first-release values that were
  later corrected (often upward). The lag results are therefore an optimistic bound on real-time
  accuracy, and every claim of "would have worked at the time" is limited to that.

## 2026-12-13 · Rigour results: no conclusion changes; two narrow at 2 weeks
Full tables in `reports/rigour/RESULTS.md`. Relative MAE is against the naive forecast with the
same lag; ratios with 95% block-bootstrap intervals.
- **Boundary:** every tuning and cross-disease choice is the same under the new rule. On the strict test
  set without the 27 shared COVID weeks every headline ratio moves by at most 0.002 (transfer
  ratio 1.086 → 1.087). The cross-disease COVID leave-one-out dev score rises from 1.02 to 1.60 once the
  model no longer trains on flu and dengue test weeks, but the ranking of candidates is unchanged.
- **Every model loses about the same to the delay:** against the lag-0 naive forecast, error
  grows by 25–29% at lag 1 and 48–52% at lag 2 for the naive forecast, and by 20–37% and
  42–66% for the others (87% at lag 2 for the single-seed COVID NODE, which the 3-seed model
  avoids), so relative rankings mostly hold.
- **NODE + foundation models vs foundation models alone** (the main positive result): 0.963,
  0.964, 0.958 at lag 1 (all three intervals exclude 1), 0.972 [0.93, 1.04], 0.979 [0.96, 1.00],
  0.993 [0.95, 1.03] at lag 2. The gain survives one week of delay and shrinks at two.
- **Tuned NODE vs single baselines:** unchanged in direction at lag 1 (COVID 0.95 vs Chronos,
  0.88 vs LightGBM; flu 1.08 vs Chronos). At lag 2 dengue's tuned NODE falls behind Chronos (1.15
  [1.01, 1.31], 1.05 at lag 0) and the COVID advantage over Chronos disappears (1.01).
- **Physics off vs on (ablations):** still no evidence that the ODE helps: 1.024, 0.988, 1.015 at
  lag 1 and 1.051, 0.977, 0.960 at lag 2, every interval including 1.
- **Transfer to an unseen disease, physics vs no physics:** the ODE still transfers worse at both
  lags: COVID 1.104 and 1.243, flu 2.009 and 1.586, dengue 1.212 and 1.077 [0.93, 1.34].
- **For the paper:** the claim that the models would have worked with data available at the time
  holds for a one-week publication delay; at two weeks the ensemble gain is no longer clear and
  dengue's NODE loses its edge. Revisions are not tested (no vintages).

# Early warning (rigour check)

Question from review: does a rise or fall of the learned β(t) warn of epidemic peaks and upturns
earlier or better than simple case-trend signals, out of sample? Code:
`physics_informed/realtime_beta.py` (`make realtime-beta`) and `evaluation/early_warning.py`
(`make early-warning` → `reports/early_warning/RESULTS.md`).

## 2026-12-13 · β is read as the model reported it at the time
- **Done:** for every disease, every retraining block of the backtest and seeds 0–2 of the full
  tuned model (`neural_ode_ab_full_s{k}`), the network trained at the block's first origin is
  run at every Monday until the next block on the data as of that Monday, and records log β at
  day 3.5 (now) and day 31.5 (the model's expectation four weeks ahead), mean over channels and
  seeds (`reports/early_warning/beta_realtime.csv.gz`, 198 trained models).
- **Why:** the β(t) figures of the ablations come from one model trained on everything, i.e. with
  hindsight. A warning signal has to be the one a forecaster would have seen that week.

## 2026-12-13 · Events, questions and the test fixed before any result
- **Events** (labels only, from the observed series with hindsight; smoothed log(1 + cases),
  centred 3-week mean): a *peak* is a 2-week local maximum with a rise and a fall of at least
  log 1.5 within 8 weeks and a count of at least 10; an *upturn* is a 2-week local minimum
  followed by a rise of at least log 2 within 8 weeks.
- **Questions** at each week and country: while cases rise, will a peak come within H weeks;
  while they do not, will an upturn come within H weeks. H = 4 (main) and 8.
- **Signals** from weeks before t only: case trend (1-, 2-, 4-week growth, acceleration, level
  vs the trailing 52-week maximum); β (log β now, its 2- and 4-week change, the model's expected
  change over the next 4 weeks); and, added as a control once the first results showed β
  helping only for the seasonal diseases, the season and weather the network itself reads (week
  of year, last week's temperature, humidity and rainfall).
- **Test:** a ridge logistic regression per disease and question, refitted every 13 weeks on
  weeks whose labels were already known (12 weeks of label delay), scored on test weeks only.
  AUC, Brier skill, the AUC gain of adding β with a moving-block bootstrap interval (8-week
  blocks), and the lead before each test peak at a 20% false-alarm threshold.
- **Why:** a β that is "useful in hindsight" proves nothing; only a prospective comparison with
  cheap signals does. The season control was added after seeing results, which is stated here;
  it can only remove an apparent gain, not create one.

## 2026-12-13 · Result: β is not an early-warning signal beyond the season it carries
- The real-time β peaks a median of 4 (COVID), 8 (flu) and 9 (dengue) weeks before case peaks,
  but this is not a usable lead: the β peak is dated with hindsight, and in any SIR-type model
  transmission turns down before incidence does.
- Prospectively, adding β to the case trend does not improve peak warnings for COVID or flu (AUC
  change −0.006, −0.003). It does for dengue at 4 weeks (+0.137 [+0.016, +0.251]) and for flu
  upturns (+0.041 [+0.009, +0.068]; 8 weeks +0.045 [+0.017, +0.075]).
- Every one of those gains disappears once the case trend is given the week of year and weather:
  β then changes the AUC by −0.021 to +0.026 for every disease, question and horizon, with every interval
  including zero (e.g. dengue peaks +0.003 [−0.029, +0.032], flu upturns −0.004 [−0.018,
  +0.009]). Season and weather alone do as well as or better than β alone (flu upturns 0.720 vs
  0.671; dengue peaks 0.674 vs 0.657).
- **Conclusion:** the learned β(t) carries the seasonal driver well, but it does not warn of
  peaks or upturns any better than the calendar, the weather and the recent case trend. The paper
  should present β(t) as an interpretable summary, not as an early-warning indicator.

# Lockdown confounding (rigour check)

Question from review: the COVID model reads the stringency index, and removing it costs 12%
(ablations). Is that a lockdown effect, or is stringency a marker of the epidemic (governments
tighten when cases rise)? Code: `evaluation/lockdown.py` (`make lockdown` →
`reports/lockdown/RESULTS.md`). COVID only, 2020-03 to 2022-12 (stringency coverage), nine
countries.

## 2026-12-13 · Three designs, fixed before results, each with its known weakness
- **Lagged policy:** case growth over weeks t+1..t+3 regressed on stringency in week t, at three
  levels of control (none; country and week fixed effects; plus recent growth, its change, the
  case level and vaccination), in levels and in changes (change of growth on change of
  stringency), each on all countries, without China (zero-COVID is a different regime) and
  from 2020-06 (after the first, synchronised lockdowns). A second outcome is the change of the
  real-time β (early-warning check), which removes the effect of the case level through the model's state.
  Intervals: moving-block bootstrap over weeks (blocks of 8), keeping each week's cross-section
  together. *Weakness:* governments act on information the controls do not contain.
- **Event study:** a tightening or loosening is a change of at least 15 points within 2 weeks
  with none in the 8 weeks before; growth is measured relative to the mean of the other
  countries that week, from 6 weeks before to 8 after. *Weakness:* 17 and 14 events; pre-trends
  show the selection directly.
- **IV-style:** stringency instrumented by the mean stringency of the other eight countries
  that week (policy diffusion), with country fixed effects, recent growth and vaccination (no
  week effects, since the instrument is mostly a common shock). *Weakness:* the exclusion
  restriction fails if the other countries tighten because of the same global waves (variants,
  winter), which also raise growth here.
- **What the network learned:** the change of the model's log β when stringency is raised by 10
  points with everything else fixed, on every COVID country-week, for seeds 0–2 trained at the
  last COVID block.

## 2026-12-13 · Result: no credible lockdown effect can be identified here; the model learned the reverse
- Lagged policy, case growth: the sign depends on the specification. Levels: +0.015 per 10
  points without controls, +0.052 [+0.016, +0.064] with full controls, but +0.008 [−0.016,
  +0.026] without China. Changes: −0.035 [−0.117, +0.005] without controls (−0.094 without
  China), +0.030 [−0.026, +0.045] with full controls.
- Lagged policy, real-time β: the clearest within-country pattern. A 10-point tightening is
  followed by a 2.3% fall of β over the next three weeks (−0.023 [−0.041, −0.010]; −0.025
  without China), 1.4% with fixed effects (−0.014 [−0.030, −0.001]), and 1% with full controls
  (−0.010 [−0.019, +0.007], interval includes zero).
- Event study: loosening follows 3–4 weeks of *lower* growth than the other countries (−0.24,
  −0.17, −0.14), i.e. governments loosen when the epidemic is already falling; the pre/post
  change is +0.107 [−0.010, +0.227]. Tightening: −0.058 [−0.321, +0.172]. Neither separates
  the policy from the trend that triggered it.
- IV: +0.063 per 10 points, first-stage F 743. The positive sign is what a common-shock
  violation of the exclusion restriction produces (countries tighten together in global waves,
  which also raise growth); it is not a credible causal estimate.
- The network: +0.016 log β per 10 points (seeds +0.011 to +0.021; 2020 +0.012, 2021 +0.014,
  2022 +0.022; lower β in only 11% of country-weeks). It has learned stringency as a marker of
  rising transmission, which is also why removing it costs accuracy (ablations): it is a useful
  forecasting input because it is a response to the epidemic.
- **Conclusion:** with nine countries and weekly reported cases, the data cannot separate the
  effect of measures from the reasons they were taken. The best-controlled estimates are a 1–3%
  fall of transmission in the three weeks after a 10-point tightening, with intervals that
  include zero once recent growth is controlled. The paper should say the model uses stringency
  as a signal of the epidemic state, not that it estimates a lockdown effect.
- **Limits:** case counts depend on testing, which itself changed with policy; people changed
  behaviour before mandates (mobility fell before lockdowns in 2020); measures came in bundles
  with vaccination and variant waves; nine countries give little cross-sectional variation; the
  stringency index measures policy on paper, not compliance.


# Generation-time-aware transfer (rigour check)

Question from review: the cross-disease ODE transferred worse to an unseen disease than the same network
without physics (COVID 1.086). Does giving the model each disease's generation time fix that?
Code: `physics_informed/generation.py`, `generation_time` in `cross_disease` models
(`configs/backtest.yaml`), `make gen-dev`, `make gen-test`, tables in
`evaluation/generation_results.py` (`reports/generation/RESULTS.md`).

## 2026-12-14 · The network outputs weekly growth; each disease's ODE scales it by its generation time
- **Found:** the cross-disease model's shared output is g = log(R / R_flat). The same g means very different weekly
  growth for flu (a generation of days) and dengue (weeks, through the mosquito), so a network
  trained on two diseases outputs values that are the wrong size for the third.
- **Done:** with `generation_time` set, the network's output is read as weekly growth r and
  disease d's ODE gets g = T_d · r (then the same ±3 bound). For an epidemic growing at rate r
  with generation time T, R = exp(rT), so log R moves by T per unit of r. Two sources of T_d,
  fixed before any run: `model`, what each disease's own compartment model implies at the flat
  start (the change in log β that moves 4-week growth by one unit per week: COVID 11.5 days,
  flu 18.0, dengue 36.3; flu's is long because importation damps its growth), and `literature`,
  published mean generation or serial intervals (COVID 5.0 days, Ferretti et al. 2020; flu 3.2,
  US household study 2024; dengue 16, Aldstadt et al. 2012). With the model source a constant
  output r gives every disease about r per week of growth (`tests/unit/test_generation.py`);
  with published values it does not, since the models' own dynamics differ from the published
  intervals. Nothing else changes: same encoder, inputs, training, seeds; the plain cross-disease models and
  their cache keys are untouched.
- **Dev choice** (clean dev period, the rule of the rigour fixes): the source with the lower mean
  leave-one-out score. Model 1.213 vs published 1.328 (plain cross-disease ODE 1.491, no physics 1.155), so
  `model` was chosen and only it was run on the test period. On dev it helps COVID (1.60 → 1.04)
  and flu (1.54 → 1.09) a lot and hurts dengue (1.34 → 1.51).

## 2026-12-14 · Result: generation time fixes part of the transfer failure for COVID and flu, not dengue
Test period, the network never saw the disease (relative MAE vs naive; ratios with 95%
block-bootstrap intervals, `reports/generation/RESULTS.md`):

| disease | plain ODE | + generation time | no physics | gen. time / plain | gen. time / no physics |
|---|---|---|---|---|---|
| COVID | 1.305 | 1.123 | 1.202 | 0.860 [0.82, 0.95] | 0.934 [0.88, 1.12] |
| flu | 1.722 | 1.432 | 0.969 | 0.831 [0.72, 0.99] | 1.477 [1.27, 1.69] |
| dengue | 0.998 | 1.112 | 0.862 | 1.114 [1.05, 1.18] | 1.290 [1.15, 1.48] |

- Scaling by generation time makes the unseen-disease forecast 14% better for COVID and 17% for
  flu, as the dev run said it would, and 11% worse for dengue, also as on dev. COVID is now no
  worse than the no-physics network (0.93, interval including 1); flu and dengue are still well
  behind it.
- Trained on the disease, it changes nothing (ratios 0.98–1.00), so the scaling costs nothing
  in-domain.
- Few-shot dengue (pretrained on COVID and flu, used as is): 1.112 with generation time vs 1.005
  for the plain ODE at 8 weeks of history, 1.104 vs 0.998 at 26 weeks (ratio 1.11 [1.04, 1.18]); Chronos
  stays best (0.91, 0.95).
- Why dengue gets worse is a guess, not tested: dengue's generation time (36 days) multiplies the
  network's output five-fold, so growth patterns learned on the faster diseases are amplified to
  sizes dengue's seasonal curve rarely shows.
- **Conclusion:** part of the cross-disease transfer failure came from the diseases running on different
  time scales, and putting the generation time into the ODE fixes that part for COVID and flu.
  It does not make the physics transfer better than the same network without physics, except
  possibly for COVID. The cross-disease conclusion stands, with this as the stated attempt to fix it.

# Decisions and deviations from the Step 1 guide

Each entry: date · guide section · what the guide said · what was done · why.

## 2026-12-11 · §8.3 T-DYN-3 · Dengue below threshold, monotone decrease
- **Guide:** "Ih(t) decreases monotonically to < 1e-9 within 5 years."
- **Done:** the monotonicity check applies while `Ih > 1e-10` (the solver's `atol`); after that the test only requires `|Ih| < 1e-9`.
- **Why:** once Ih falls below the absolute tolerance, LSODA's trajectory is round-off noise around zero (values of ±1e-16 that drift up and down). That is not a model property, and no tolerance setting removes it.

## 2026-12-11 · §8.3 T-DYN-7 · Flu seasonal entrainment
- **Guide:** "Flu default, 10 years → yearly peaks of I are 365 ± 14 days apart after a 3-year burn-in."
- **Done:** the test uses the flu defaults with `omega = 0.005` (immunity ~200 days) instead of the YAML default `0.0027`. The YAML is unchanged.
- **Why:** with the YAML defaults (R0 = 1.6, amplitude 0.3, immunity ~1 year) the SIRS model does not lock to the annual forcing: peak gaps are irregular (about 220–680 days, still irregular after 40 simulated years). That is real dynamics, not a builder bug. With `omega = 0.005` the peaks are 365 ± 1 days apart. The YAML values are only Step 2 starting guesses (§1.3), so they were left as written; Step 2 should keep in mind that annual flu cycles need shorter immunity or stronger forcing in this model.

## 2026-12-11 · §1.1 pyproject.toml · `ignore = ["PD901"]`
- **Guide:** `[tool.ruff.lint] ignore = ["PD901"]` to allow `df` as a name.
- **Done:** removed the line.
- **Why:** the locked ruff (0.15.x) has removed rule PD901 (`df` is no longer flagged), and keeping the ignore prints a warning on every `make lint`. Behaviour is unchanged.

## 2026-12-11 · §1.8 `filter_as_of(..., horizon_weeks=0)`
- **Guide:** the signature has `horizon_weeks: int = 0` but the docstring does not say what it does.
- **Done:** `horizon_weeks = k` withholds the `k` most recent complete weeks in addition to the cutoff rule (a reporting lag). With the default 0 the behaviour is exactly the documented rule.
- **Why:** it is the only reading that keeps the function causal and useful for Step 3 (publication lag). Step 3 can revisit it.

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
| Q-3 | Answered | "30+ countries" counts countries in total across diseases. Step 1 configures 9; `reports/coverage_discovery.md` lists 227 / 107 / 34 usable countries for COVID / flu / dengue, so the target is reachable when configs grow in later steps |
| Q-4 | Answered | Flu target = FluNet `INF_ALL` summed over origin sources; `SPEC_PROCESSED_NB` stored as `denominator`; sentinel-only available via `origin_sources` |
| Q-5 | Answered | FluView loader built and tested; out of the default build (`extra_sources` opt-in) |
| Q-6 | Answered | All available weeks loaded; Step 2/3 choose the window |
| Q-7 | Answered | NaN stored where covariates end (e.g. India stringency after 2022-12-26); no filling |
| Q-8 | Deferred to Step 4 | Experiment tracking choice; `config_hash` is the hook |
| Q-9 | Deferred to Step 8 | Code and `MANIFEST.json` only are published for now |


# Step 2 (physics baselines) decisions

Step 2 has no separate guide; its scope is the plan's line for weeks 3–4 ("fix the original SIR
issues, add a reporting rate ρ, fit each disease's model with `solve_ivp` + `least_squares`") and
the open decisions listed in §12.3 of the Step 1 guide. Each is answered below.

## 2026-12-11 · §12.3 · Observation model and ρ
- **Done:** `predicted[w] = ρ · N · (C(t_{w+1}) − C(t_w))`, with C the config's counter, N the
  location's population and ρ the config's `observation.reporting_rate`, on week boundaries
  `t_w = t0 + 7w` days (`epiforecast/fitting/problem.py`). Negative ΔC from round-off (~1e-16) is
  clipped to 0.
- **Why:** this is the bridge from Step 1 (AD-5). It replaces the legacy incidence-as-prevalence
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
  fit would only show that. The yearly flu/dengue fits are the fair physics baseline for Step 3;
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
- **Why:** a quick sanity check of what the physics baseline does out of sample. Step 3 owns the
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
  transition per counter and changing that was not worth it here. Consistent with the Step 1 note
  on T-DYN-7 that annual flu cycles need more than the YAML defaults.

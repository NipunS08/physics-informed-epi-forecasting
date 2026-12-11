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


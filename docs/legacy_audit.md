# Legacy audit: `Covid-Spread-SIR-Modeling`

Reference: [NipunS08/Covid-Spread-SIR-Modeling @ `b617b50e066a988ce1031af643703571844e1adf`](https://github.com/NipunS08/Covid-Spread-SIR-Modeling/tree/b617b50e066a988ce1031af643703571844e1adf)
(last commit 2025-03-20). The original repository is read-only for this project and was not modified.

Cell numbers are 0-indexed positions in `Covid_Spread_Modelling.ipynb`. "Owner" is the project stage
that fixes the item; "Verified by" is the test that proves the fix (setup items) or the stage that will.

| ID | Problem | Minimal reproducer (notebook) | Severity | Owner | Fix in this repo | Verified by |
|---|---|---|---|---|---|---|
| L1 | Data URL points to the archived `owid/covid-19-data` `master` branch (frozen since 19 Aug 2024, unpinned). | cell 2: `pd.read_csv('https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/cases_deaths/total_cases.csv')` | High | Setup | New source `catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv`, snapshotted with SHA-256 in `data/raw/MANIFEST.json` (`data/cache.py`, `data/sources/owid_covid.py`) | T-CACHE-1…8, T-LOAD-OWID-1, T-REPRO-1 |
| L2 | Daily index but weekly step values: differencing gives 6 zeros + 1 spike per week. | cells 2, 9 (`df.World.iloc[200:230]`) | High | Setup | Read `new_cases` and aggregate to ISO weeks (`data/weekly.py::daily_to_weekly`) | T-WEEK-6, T-LOAD-OWID-3 |
| L3 | `get_daily_cases_from_cumulative` drops weeks with zero growth, so the index is irregular. | cell 9: `cumulative_cases[cumulative_cases.diff() > 0].diff()` | High | Setup | Gap-free weekly index with explicit `missing` rows (`finalize_observations`, schema invariant 9) | T-SCH-9, T-LOAD-OWID-1 |
| L4 | Hard-coded, inconsistent populations (Brazil `200*10**5`; India 1.429e9 vs 1.411e9; China uses India's value). | cells 27, 41–47 | High | Setup | Population per country from OWID → `populations.parquet` and `population` column | T-LOAD-OWID-1 (population column), T-SCH-6 |
| L5 | Units mixed: `recovery_days=2` used as weeks, docstring says days. | cells 23, 27, 41+ | High | Setup (+ physics baselines) | Explicit `time_unit: day` in every config; weekly observations are sums of a daily counter (AD-5) | T-CFG-13, T-DYN-1, T-DYN-5 |
| L6 | `calculate_sir` treats incidence as prevalence; `S = N − new_cases − recovered` → negative S. | cell 23 | High | Physics baselines | Replaced by an ODE fit: weekly cases = ρ · N · Δ(cumulative-incidence counter) (`fitting/problem.py`); states are fractions that stay in [0, 1] | T-FIT-1, T-FIT-2 (no negative compartments, group sums to 1), T-DYN-1 |
| L7 | `estimate_sir_parameters` divides index-aligned series (ΔS[t]/(S[t]·I[t]) instead of t−1) and mutates its input. | cell 29 | Medium | Physics baselines | Replaced by `solve_ivp` + `least_squares` on whole trajectories (`fitting/fit.py`); no finite differences, inputs never modified | T-FIT-6, T-FIT-7, T-FIT-8 (known parameters recovered) |
| L8 | β on the absolute-count scale (~4e-8), not comparable across countries. | cells 29–34 | Medium | Setup | States are population fractions per group (AD-3, AD-5) | T-BLD-1, T-BLD-2 |
| L9 | `separate_waves` pops from the list it iterates over, skipping elements. | cell 22 | Medium | Backtest | Wave segmentation re-implemented for "results by wave phase" | Backtest |
| L10 | `filter_local_min_max`: `if prev_max_index:` false for 0; positional `Series.__getitem__` (FutureWarning); docstring default ≠ code; computed max list never returned. | cell 20 | Low | Backtest | `filterwarnings = error::FutureWarning` in pytest already turns this class of bug into failures | Backtest |
| L11 | Forward-Euler with Δt = 1 week; unused `t`; docstring/initial-condition mismatch. | cell 34 | Medium | Physics baselines | `solve_ivp` (LSODA, rtol 1e-6) on the builder's `rhs_numpy`; initial state fitted per window | T-FIT-3 (matches a 1e-11 Radau reference to 1e-4; a 1-week Euler step is off by > 5%) |
| L12 | Wave thresholds hand-tuned per country (0.3, 0.8, 0.5, 0.25). | cells 42–47 | Low | Backtest | One config-driven rule for all countries | Backtest |
| L13 | No dependency list, tests, seeds or version pins; Python version unknown. | repo | High | Setup | `pyproject.toml` + `uv.lock`, pytest suite, CI matrix (py3.11/3.12 × ubuntu/macos) | CI; `make test` |
| L14 | ~400 lines of copy-pasted per-country blocks. | cells 41–47 | Medium | Setup | Config-driven loops over `data.countries` (`data/panel.py::build_panel`) | T-E2E-1 |

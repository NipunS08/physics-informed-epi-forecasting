# Standard data format (schema version 1)

The binding definition is `src/epiforecast/data/schema.py`. This page is the human-readable
version; `tests/unit/test_schema.py::test_docs_cover_every_column` fails if a column is added
to the code without being documented here.

All tables are weekly, aligned to **ISO weeks starting Monday** (`week_start` = Monday 00:00,
timezone-naive). Sunday-start weeks (OpenDengue, MMWR/FluView) are mapped by the mid-week rule:
a period belongs to the ISO week containing its start date + 3 days.

## `panel.parquet` (observations, long format)

One row per (`disease`, `location`, `week_start`).

| Column | Type | Nullable | Description |
|---|---|---|---|
| `disease` | category | no | `covid`, `flu`, `dengue` (and `flu_ili` if FluView is enabled) |
| `location` | category | no | ISO 3166-1 alpha-3 country code |
| `week_start` | datetime64[ns] | no | Monday of the ISO week |
| `iso_year` | int16 | no | ISO year of `week_start` |
| `iso_week` | int8 | no | ISO week number, 1–53 |
| `target` | float64 | yes | Weekly count. NaN ⇔ `quality_flag != "ok"` |
| `target_name` | category | no | `cases` (OWID), `lab_positives` (FluNet), `dengue_cases` (OpenDengue), `ili` (FluView) |
| `denominator` | float64 | yes | Specimens tested (FluNet) or patients seen (FluView); NaN otherwise |
| `population` | float64 | no | N for the location, constant over time (assumption A-4), from OWID |
| `quality_flag` | category | no | `ok`, `missing` (week absent in source), `negative_revision` (negative weekly value, set to NaN), `partial_week`, `source_gap` (source explicitly reports no value) |
| `source` | category | no | Loader name: `owid_covid`, `flunet`, `opendengue`, `fluview` |
| `source_version` | string | no | Release tag (OpenDengue `V1.4`), snapshot date (FluNet, FluView) or content hash (OWID, first 12 hex chars of SHA-256) |

**Invariants** (checked by `validate_observations`, which reports all violations at once):

1. Exact column set and order as above; dtypes match.
2. Key (`disease`, `location`, `week_start`) is unique and has no NaN.
3. `week_start` is a Monday.
4. (`iso_year`, `iso_week`) agree with `week_start`.
5. `target >= 0` where present; `target` is NaN exactly when `quality_flag != "ok"`.
6. `population > 0` and constant within each location.
7. `denominator >= target` where both are present.
8. Rows sorted by the key.
9. Within each (`disease`, `location`) the weekly range has no gaps: missing weeks are explicit rows with `quality_flag = "missing"`.

## `covariates.parquet` (wide format)

One row per (`location`, `week_start`). A covariate that does not apply to a location-week is NaN.

| Column | Type | Nullable | Source | Weekly aggregation |
|---|---|---|---|---|
| `location` | category | no | — | — |
| `week_start` | datetime64[ns] | no | — | — |
| `stringency_index` | float64 | yes | OWID (OxCGRT) | mean of daily values |
| `people_vaccinated_per_100` | float64 | yes | OWID | last non-NaN value within the week |
| `woy_sin` | float64 | no | calendar | sin(2π·(w−1)/52.1775), w = ISO week |
| `woy_cos` | float64 | no | calendar | cos(2π·(w−1)/52.1775) |
| `temperature_c` | float64 | yes | Open-Meteo (ERA5) | mean of daily means per point, then weighted across the country's points |
| `rainfall_mm` | float64 | yes | Open-Meteo (ERA5) | sum of daily sums per point, then weighted across points |

Invariants (`validate_covariates`): fixed columns present; key unique; Mondays; every expected
covariate column present and float64; sorted by key; no inf (NaN allowed).

## `populations.parquet`

| Column | Type | Description |
|---|---|---|
| `location` | category | ISO3 |
| `population` | float64 | Most frequent non-null OWID `population` value |
| `source` | category | `owid_covid` |
| `source_version` | string | OWID snapshot hash |

## Cleaning rules (AD-10)

The data layer only selects/filters, aggregates within a week, relabels Sunday-start weeks,
drops partial weeks, sets negative weekly values to NaN with a flag, inserts explicit NaN rows
for missing weeks, resolves duplicate records by a fixed metadata priority, and averages weather
points within the same week. No smoothing, interpolation, forward/back-fill or whole-series
normalization is ever stored in these files. `tests/unit/test_leakage_static.py` enforces this.

## `filter_as_of`

`filter_as_of(df, cutoff)` keeps only weeks that ended before `cutoff` (a Monday):
`week_start + 7 days <= cutoff`. `horizon_weeks=k` additionally withholds the `k` most recent
complete weeks (a reporting lag). Step 3's rolling backtest uses this, so the "what was known at
time t" rule lives in one place.

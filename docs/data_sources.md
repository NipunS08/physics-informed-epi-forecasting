# Data sources

All sources are anonymous (no API keys or accounts). Every raw download is cached under
`data/raw/<source>/<snapshot>/` and recorded with its SHA-256 in `data/raw/MANIFEST.json`
(committed). Processed files are regenerated from those bytes, never redistributed.

| Source | What we use | Endpoint | Cadence | Version handling | License / terms |
|---|---|---|---|---|---|
| Our World in Data, COVID compact | `new_cases` (target), `stringency_index`, `people_vaccinated_per_hundred`, `population` | `https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv` (~197 MB, 61 columns) | Daily rows; many countries report weekly (one non-zero day per week) | No release tags: snapshot + SHA-256; `source_version` = first 12 hex chars of the file hash | CC BY 4.0; underlying WHO / OxCGRT terms apply |
| WHO FluNet | `INF_ALL` (target, lab-confirmed influenza positives), `SPEC_PROCESSED_NB` (denominator) | OData CSV `https://xmart-api-public.who.int/FLUMART/VIW_FNT`, one request per country | ISO week (Monday), split by `ORIGIN_SOURCE` | Snapshot date | WHO terms of use; cite FluNet |
| OpenDengue **V1.4** (pinned) | `dengue_total`, national weekly records only | `https://raw.githubusercontent.com/OpenDengue/master-repo/main/data/releases/V1.4/National_extract_V1_4.zip` | Mixed (Week/Month/Year); weeks run Sunday–Saturday | Release tag | CC BY 4.0; cite Clarke et al., *Scientific Data* (OpenDengue) |
| CDC FluView via Delphi Epidata (optional) | `num_ili` (target), `num_patients` (denominator), US national | `https://api.delphi.cmu.edu/epidata/fluview/?regions=nat&epiweeks=…` | MMWR week (Sunday start) | Snapshot date | Public; cite Delphi Epidata and CDC |
| Open-Meteo historical archive (ERA5) | `temperature_2m_mean`, `precipitation_sum` at 3–7 metro points per country | `https://archive-api.open-meteo.com/v1/archive` | Daily | Snapshot date | CC BY 4.0, free non-commercial tier; cite Open-Meteo and ERA5 |
| NASA POWER (fallback, not implemented) | Same variables (`T2M`, `PRECTOTCORR`) | `https://power.larc.nasa.gov/api/temporal/daily/point` | Daily | — | Public; cite NASA POWER |

Re-verify licenses before the paper and before publishing any processed data.

## Caveats by source

- **OWID.** The original notebook used the GitHub `owid/covid-19-data` repo, which is archived
  (last updated 19 Aug 2024). The catalog URL is "latest", so only the SHA-256 pins a version.
  India's `stringency_index` ends 2022-12-31; later weeks are NaN (never filled). USA weekly cases
  are about 52% missing in the 2026-12-11 snapshot because reporting stopped.
- **FluNet.** Counts depend on testing volume, which rose sharply after 2020 (risk R-5). The
  `denominator` column keeps specimens tested so the physics fits can model positivity. A few country-weeks
  report more positives than tests; their denominator is set to NaN and counted
  (`denominator_below_target`, see `docs/decisions.md`). Default target: all origin sources
  summed (Q-4); `loader_options.origin_sources: [SENTINEL]` gives a sentinel-only series.
- **OpenDengue.** Monthly and yearly records are never split into weeks (AD-10). India has no
  national weekly records in V1.4. Mexico's weekly series has long gaps (2014–2024, 46% of weeks
  missing). V1.4 is still the newest release on 2026-12-11.
- **FluView.** Excluded from the default build (Q-5). Enable it with
  `loader_options.extra_sources: [fluview]` in `flu.yaml`; rows go under `disease = flu_ili` to
  avoid key collisions with FluNet USA. Delphi also serves historical vintages via the `issues=`
  and `lag=` parameters, which a future backtest could use for truly real-time backtests.
- **Open-Meteo.** Requests are weighted by size: one 2010–present daily request for two variables
  counts as roughly 85 calls against a 600-per-minute limit. The cache honours `Retry-After`, so a
  first full fetch (45 points) takes about 5 minutes. The archive lags real time by several days;
  weeks past its end are NaN.

## Known publication lags (for the backtest)

Covariates are stored by the week they describe, not the week they were published. The backtest must
add lag rules before using them in a backtest:
- Weather (ERA5 archive): about 5 days behind real time.
- OWID vaccination and stringency: reported with variable delays; stringency stopped at the end of 2022 for several countries.
- All disease targets are latest-revised values, not real-time vintages (A-6).

## Country selection (Q-2)

The coverage scan of 2026-12-11 (`reports/coverage_discovery.md`) found that India has no weekly
dengue data and Mexico's dengue series is 46% missing, so neither qualifies for the
all-three-diseases set at the default thresholds (≥104 usable weeks, ≤20% missing).
19 countries qualify, all in Latin America. The final choice is recorded in the configs and below.

**Decision (Nipun, 2026-12-11):** the all-three-diseases set is **Brazil, Colombia and Peru**.
- COVID and flu: BRA, COL, PER, IND, MEX, USA, CAN, RUS, CHN (India and Mexico kept, as Q-2 says).
- Dengue: BRA, COL, PER, plus MEX as an extra series that will need care with its gaps.
- India is dropped from the dengue config because OpenDengue V1.4 has no weekly national records for it.
- `reports/coverage.md` confirms BRA, COL and PER qualify; Mexico fails on dengue missingness only.

## Network smoke tests

`make test-network` (5 tests: OWID, FluNet, OpenDengue, FluView, Open-Meteo; one country each)
passed on **2026-12-11**.

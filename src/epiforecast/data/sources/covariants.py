"""CoVariants.org (Hodcroft et al.) SARS-CoV-2 clade counts -> weekly variant-emergence covariate.

CoVariants publishes, per country and two-week period of sample collection, the number of
sequences shared through GISAID and how many belong to each Nextstrain clade (Alpha, Delta,
21K/BA.1, 22B/BA.5, 23A/XBB.1.5, ...). The same counts feed Our World in Data's variant charts;
OWID's grapher downloads refuse scripted requests, so the CoVariants file on GitHub is used.

Covariate ``novel_share``: the share of a period's sequences that belong to clades which made up
less than ``NOVEL_BELOW`` of sequences ``REFERENCE_PERIODS`` periods (12 weeks) earlier, i.e.
how much of the circulating virus is a recently emerged variant. Sequences not assigned to a
listed clade count as one "other" clade. Periods with fewer than ``MIN_SEQUENCES`` sequences
(or whose reference period has too few) have no value. Like every source, nothing is filled
here (T-LEAK-3): the model's covariate windows carry the last earlier value forward.

Leakage: sequences are uploaded weeks after collection, and the cached file is today's vintage
(late uploads included). A period's value is therefore placed on the week starting
``PUBLICATION_LAG_WEEKS`` weeks after the period ended, so the backtest's as-of cut only lets
an origin see it from then on (docs/decisions.md, "Neural ODE tuning").
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.config.loader import ConfigError
from epiforecast.data.cache import RawCache, sha256_file
from epiforecast.data.reports import DropReport
from epiforecast.data.schema import SchemaError
from epiforecast.data.sources import register_source, window_end
from epiforecast.data.weekly import iso_week_start

URL = "https://raw.githubusercontent.com/hodcroftlab/covariants/master/cluster_tables/EUClusters_data.json"
KEY = "covariants/clusters"
FILENAME = "EUClusters_data.json"
FIELDS = ("novel_share",)
PERIOD_WEEKS = 2
PUBLICATION_LAG_WEEKS = 6  # collection -> upload lag (median for middle-income countries)
REFERENCE_PERIODS = 6  # 12 weeks
NOVEL_BELOW = 0.05
MIN_SEQUENCES = 20
# ISO3 -> CoVariants country name
COUNTRY_NAMES: dict[str, str] = {
    "BRA": "Brazil",
    "CAN": "Canada",
    "CHN": "China",
    "COL": "Colombia",
    "IND": "India",
    "MEX": "Mexico",
    "PER": "Peru",
    "RUS": "Russia",
    "USA": "USA",
}


def clade_shares(counts: Mapping[str, Sequence[Any]]) -> pd.DataFrame:
    """Shares of every clade (plus "other") per period start, NaN where a period has fewer
    than MIN_SEQUENCES sequences. Index: period start (Monday)."""
    weeks = pd.to_datetime(pd.Series(counts["week"]))
    total = pd.to_numeric(pd.Series(counts["total_sequences"]), errors="coerce").astype(float)
    clades = {
        k: pd.to_numeric(pd.Series(v), errors="coerce").astype(float).fillna(0.0)
        for k, v in counts.items()
        if k not in ("week", "total_sequences")
    }
    df = pd.DataFrame(clades)
    df["other"] = (total - df.sum(axis=1)).clip(lower=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = df.div(total.where(total >= MIN_SEQUENCES), axis=0)
    shares.index = pd.DatetimeIndex(weeks, name="period_start")
    return shares.sort_index()


def novel_share(shares: pd.DataFrame) -> pd.Series:
    """Per period: summed share of clades whose share REFERENCE_PERIODS periods earlier was
    below NOVEL_BELOW. Uses only that period and the reference one; NaN if either has too few
    sequences (or no reference period exists yet)."""
    full = pd.date_range(shares.index.min(), shares.index.max(), freq=f"{7 * PERIOD_WEEKS}D")
    s = shares.reindex(full)
    ref = s.shift(REFERENCE_PERIODS)
    novel = (s * (ref < NOVEL_BELOW)).sum(axis=1, min_count=1)
    novel[ref.isna().all(axis=1) | s.isna().all(axis=1)] = np.nan
    return novel.rename("novel_share")


def place_by_availability(values: pd.Series, lag_weeks: int = PUBLICATION_LAG_WEEKS) -> pd.Series:
    """Re-index period values to the first week whose row the as-of cut lets an origin see
    once the data were public: a period starting on W ends on W + 2 weeks and is public
    `lag_weeks` later; a row with week_start X is visible from cutoff X + 1 week, so
    X = W + (PERIOD_WEEKS + lag_weeks - 1) weeks."""
    out = values.copy()
    out.index = values.index + pd.Timedelta(weeks=PERIOD_WEEKS + lag_weeks - 1)
    out.index.name = "week_start"
    return out


class CoVariantsLoader:
    name = "covariants"

    def fetch(
        self, cache: RawCache, countries: Sequence[str], options: Mapping[str, Any]
    ) -> list[Path]:
        return [cache.get(KEY, URL, filename=FILENAME, refresh=bool(options.get("refresh")))]

    @staticmethod
    def version(path: Path) -> str:
        return sha256_file(path)[:12]

    def load_covariates(
        self,
        paths: Sequence[Path],
        *,
        countries: Sequence[str],
        start: date,
        end: date | None,
        fields: Sequence[str],
        options: Mapping[str, Any],
    ) -> tuple[pd.DataFrame, DropReport]:
        (path,) = paths
        report = DropReport(self.name)
        unknown = [f for f in fields if f not in FIELDS]
        if unknown:
            raise ConfigError(f"covariants: unsupported fields {unknown}; known {list(FIELDS)}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "countries" not in payload:
            raise SchemaError(f"{path}: CoVariants file has no 'countries' block")
        first = iso_week_start(pd.Series([pd.Timestamp(start)])).iloc[0]
        last = window_end(end, pd.Timestamp(options["as_of"]))
        frames = []
        for c in sorted(set(countries)):
            name = COUNTRY_NAMES.get(c)
            if name is None:
                raise ConfigError(f"covariants: no CoVariants country name for '{c}'")
            counts = payload["countries"].get(name)
            if counts is None:
                report.add("country_missing", 1)
                continue
            shares = clade_shares(counts)
            report.add("period_too_few_sequences", int(shares.isna().all(axis=1).sum()))
            placed = place_by_availability(novel_share(shares))
            # one row per period, on the first week it is public (the other week stays empty)
            df = placed.dropna().rename_axis("week_start").reset_index()
            df["location"] = c
            frames.append(df)
        if not frames:
            out = pd.DataFrame(columns=["location", "week_start", *FIELDS])
        else:
            out = pd.concat(frames, ignore_index=True)
        out = out[(out["week_start"] >= first) & (out["week_start"] <= last)]
        return out[["location", "week_start", *FIELDS]].reset_index(drop=True), report


LOADER = register_source(CoVariantsLoader())

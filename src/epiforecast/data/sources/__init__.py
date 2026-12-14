"""Source loaders: one module per external source (subtask 1.10), plus shared post-processing.

Every loader turns raw cached files into rows of the standard schema. The shared
`finalize_observations` puts the observation invariants in one place.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from epiforecast.data.cache import RawCache
from epiforecast.data.reports import DropReport
from epiforecast.data.schema import SchemaError, coerce_observations, validate_observations
from epiforecast.data.weekly import complete_weekly_index, iso_week_start, iso_year_week
from epiforecast.logging import get_logger

log = get_logger(__name__)


@runtime_checkable
class SourceLoader(Protocol):
    name: str  # registry key, e.g. "flunet"

    def fetch(
        self, cache: RawCache, countries: Sequence[str], options: Mapping[str, Any]
    ) -> list[Path]:
        """Ensure raw files are cached; return their paths. No parsing."""
        ...

    def load_observations(
        self,
        paths: Sequence[Path],
        *,
        disease: str,
        countries: Sequence[str],
        start: date,
        end: date | None,
        populations: Mapping[str, float],
        options: Mapping[str, Any],
    ) -> tuple[pd.DataFrame, DropReport]:
        """Return (observations in the standard schema, drop report)."""
        ...


SOURCE_REGISTRY: dict[str, Any] = {}


def register_source(loader: Any) -> Any:
    """Register a loader instance under its `name`; raises if the name is taken."""
    if loader.name in SOURCE_REGISTRY:
        raise ValueError(f"source '{loader.name}' already registered")
    SOURCE_REGISTRY[loader.name] = loader
    return loader


def window_end(end: date | None, as_of: pd.Timestamp) -> pd.Timestamp:
    """Last week_start allowed: the latest complete week, or the week containing `end`."""
    if end is None:
        return as_of
    end_week = pd.Timestamp(iso_week_start(pd.Series([pd.Timestamp(end)])).iloc[0])
    return end_week if end_week < as_of else as_of


def finalize_observations(
    df: pd.DataFrame,
    *,
    disease: str,
    countries: Sequence[str],
    start: date,
    end: date | None,
    as_of: pd.Timestamp,
    populations: Mapping[str, float],
    source: str,
    source_version: str,
    target_name: str,
    report: DropReport,
) -> pd.DataFrame:
    """Shared post-processing for observation loaders (§1.10 of the setup guide).

    `df` has columns location, week_start, target and optionally denominator and quality_flag
    (only 'ok' or 'source_gap'), one row per (location, week_start)."""
    work = df.copy()
    if "denominator" not in work.columns:
        work["denominator"] = np.nan
    if "quality_flag" not in work.columns:
        work["quality_flag"] = "ok"
    work["location"] = work["location"].astype(str)
    work["week_start"] = pd.to_datetime(work["week_start"]).astype("datetime64[ns]")
    if work.duplicated(["location", "week_start"]).any():
        raise SchemaError(f"{source}: duplicate (location, week_start) rows before finalize")
    # 1. countries and window
    first = iso_week_start(pd.Series([pd.Timestamp(start)])).iloc[0]
    last = window_end(end, as_of)
    work = work[
        work["location"].isin(countries)
        & (work["week_start"] >= first)
        & (work["week_start"] <= last)
    ]
    # source rows with no value: explicit source gap
    no_value = work["target"].isna() & (work["quality_flag"] == "ok")
    work.loc[no_value, "quality_flag"] = "source_gap"
    # 3. negative weekly values -> NaN + flag
    neg = work["target"] < 0
    report.add("negative_revision", int(neg.sum()))
    work.loc[neg, "quality_flag"] = "negative_revision"
    work.loc[neg, "target"] = np.nan
    pieces = []
    for loc in sorted(set(countries)):
        rows = work[work["location"] == loc]
        if rows.empty or rows["target"].notna().sum() == 0:
            msg = f"{disease}/{loc}: no usable rows from {source}"
            log.warning(msg)
            report.add("no_usable_rows", 1)
            report.warnings.append(msg)
            continue
        if loc not in populations:
            raise SchemaError(f"{source}: no population for location '{loc}'")
        # 2. explicit rows for missing weeks
        idx = complete_weekly_index(rows["week_start"].min(), rows["week_start"].max())
        full = rows.set_index("week_start").reindex(idx)
        inserted = full["location"].isna()
        full.loc[inserted, "quality_flag"] = "missing"
        full["location"] = loc
        full = full.reset_index()
        # 4. attach constant columns
        full["population"] = float(populations[loc])
        pieces.append(full)
    if pieces:
        out = pd.concat(pieces, ignore_index=True)
    else:
        out = pd.DataFrame(columns=["location", "week_start", "target", "denominator"])
        out["quality_flag"] = pd.Series(dtype=object)
        out["population"] = pd.Series(dtype=float)
    out["target"] = out["target"].astype("float64")
    out["denominator"] = out["denominator"].astype("float64")
    out["week_start"] = pd.to_datetime(out["week_start"]).astype("datetime64[ns]")
    out["disease"] = disease
    out["target_name"] = target_name
    out["source"] = source
    out["source_version"] = source_version
    out["iso_year"], out["iso_week"] = iso_year_week(out["week_start"])
    # 5. coerce + validate
    out = coerce_observations(out)
    validate_observations(out)
    return out


# Import loader modules for their registration side effects.
from epiforecast.data.sources import (  # noqa: E402
    calendar,
    covariants,
    flunet,
    fluview,
    opendengue,
    owid_covid,
    weather,
)

__all__ = [
    "SOURCE_REGISTRY",
    "SourceLoader",
    "calendar",
    "covariants",
    "finalize_observations",
    "flunet",
    "fluview",
    "opendengue",
    "owid_covid",
    "register_source",
    "weather",
    "window_end",
]

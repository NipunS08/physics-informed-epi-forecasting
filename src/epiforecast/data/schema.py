"""The standard data format as code (subtask 1.8, AD-6, AD-10)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.data.reports import DropReport

__all__ = [
    "COVARIATE_FIXED_COLUMNS",
    "COVARIATE_KEY",
    "OBSERVATION_COLUMNS",
    "OBSERVATION_KEY",
    "QUALITY_FLAGS",
    "SCHEMA_VERSION",
    "DropReport",
    "SchemaError",
    "coerce_covariates",
    "coerce_observations",
    "empty_observations",
    "filter_as_of",
    "validate_covariates",
    "validate_observations",
]

SCHEMA_VERSION = 1

OBSERVATION_COLUMNS: dict[str, str] = {  # name -> pandas dtype (fixed order = on-disk order)
    "disease": "category",
    "location": "category",  # ISO3
    "week_start": "datetime64[ns]",  # Monday, tz-naive
    "iso_year": "int16",
    "iso_week": "int8",
    "target": "float64",  # weekly count; NaN = missing or flagged
    "target_name": "category",  # cases | lab_positives | dengue_cases | ili
    "denominator": "float64",  # e.g. FluNet specimens tested; NaN if not applicable
    "population": "float64",  # N for the location (constant per location, A-4)
    "quality_flag": "category",  # ok | missing | negative_revision | partial_week | source_gap
    "source": "category",  # owid_covid | flunet | opendengue | fluview
    "source_version": "string",  # e.g. OpenDengue "V1.4" or OWID snapshot sha256[:12]
}
OBSERVATION_KEY = ("disease", "location", "week_start")
QUALITY_FLAGS = ("ok", "missing", "negative_revision", "partial_week", "source_gap")

COVARIATE_FIXED_COLUMNS = {"location": "category", "week_start": "datetime64[ns]"}
COVARIATE_KEY = ("location", "week_start")
# All other covariate columns: float64, named per CovariateConfig.name.

_WEEK = pd.Timedelta(days=7)


class SchemaError(ValueError):
    """A table violates the standard data format. The message lists every violation."""


def empty_observations() -> pd.DataFrame:
    """Zero-row frame with correct columns and dtypes."""
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in OBSERVATION_COLUMNS.items()})


def coerce_observations(df: pd.DataFrame) -> pd.DataFrame:
    """Cast to schema dtypes, order columns, sort rows. Loaders call this last, then validate."""
    missing = [c for c in OBSERVATION_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"missing observation columns {missing}")
    out = df.loc[:, list(OBSERVATION_COLUMNS)].copy()
    for col, dtype in OBSERVATION_COLUMNS.items():
        if dtype == "category":
            out[col] = out[col].astype(str).astype("category")
        else:
            target_dtype: Any = dtype
            out[col] = out[col].astype(target_dtype)
    return out.sort_values(list(OBSERVATION_KEY), kind="mergesort").reset_index(drop=True)


def coerce_covariates(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Fixed columns first, then `columns` in the given order as float64; sorted by key."""
    out = df.loc[:, [*COVARIATE_FIXED_COLUMNS, *columns]].copy()
    out["location"] = out["location"].astype(str).astype("category")
    out["week_start"] = out["week_start"].astype("datetime64[ns]")
    for c in columns:
        out[c] = out[c].astype("float64")
    return out.sort_values(list(COVARIATE_KEY), kind="mergesort").reset_index(drop=True)


def _check_dtypes(df: pd.DataFrame, expected: dict[str, str], errors: list[str]) -> None:
    for col, dtype in expected.items():
        if col in df.columns and str(df[col].dtype) != dtype:
            errors.append(f"column '{col}' has dtype {df[col].dtype}, expected {dtype}")


def _check_key(df: pd.DataFrame, key: Sequence[str], errors: list[str]) -> None:
    if not all(k in df.columns for k in key):
        return
    if df[list(key)].isna().any().any():
        errors.append(f"NaN in key columns {list(key)}")
    dup = int(df.duplicated(list(key)).sum())
    if dup:
        errors.append(f"key {list(key)} not unique ({dup} duplicate rows)")
    if "week_start" in df.columns:
        ws = pd.to_datetime(df["week_start"])
        not_monday = int((ws.dt.day_of_week != 0).sum())
        if not_monday:
            errors.append(f"week_start is not a Monday in {not_monday} rows")
    ordered = df[list(key)].astype({k: str for k in key if k != "week_start"})
    if not ordered.reset_index(drop=True).equals(
        ordered.sort_values(list(key), kind="mergesort").reset_index(drop=True)
    ):
        errors.append(f"rows not sorted by {list(key)}")


def validate_observations(df: pd.DataFrame) -> None:
    """Raise SchemaError listing ALL violations of invariants 1-9 (see docs/standard_format.md)."""
    errors: list[str] = []
    # 1. columns, order and dtypes
    if list(df.columns) != list(OBSERVATION_COLUMNS):
        errors.append(
            f"columns {list(df.columns)} != expected {list(OBSERVATION_COLUMNS)} (set and order)"
        )
    _check_dtypes(df, OBSERVATION_COLUMNS, errors)
    cols = set(df.columns)
    # 2, 3, 8. key unique, no NaN, Mondays, sorted
    _check_key(df, OBSERVATION_KEY, errors)
    # 4. iso_year / iso_week consistent with week_start
    if {"week_start", "iso_year", "iso_week"} <= cols and len(df):
        cal = pd.to_datetime(df["week_start"]).dt.isocalendar()
        bad = (cal["year"].to_numpy() != df["iso_year"].to_numpy()) | (
            cal["week"].to_numpy() != df["iso_week"].to_numpy()
        )
        if bad.any():
            errors.append(
                f"iso_year/iso_week inconsistent with week_start in {int(bad.sum())} rows"
            )
    # 5. target >= 0; target NaN <=> quality_flag != 'ok'; known flags
    if {"target", "quality_flag"} <= cols:
        target = df["target"].astype("float64")
        flag = df["quality_flag"].astype(str)
        if (target < 0).any():
            errors.append(f"negative target in {int((target < 0).sum())} rows")
        if not np.isfinite(target.dropna()).all():
            errors.append("target contains inf")
        mismatch = target.isna() != (flag != "ok")
        if mismatch.any():
            errors.append(
                f"target NaN must coincide with quality_flag != 'ok' ({int(mismatch.sum())} rows)"
            )
        unknown = sorted(set(flag) - set(QUALITY_FLAGS))
        if unknown:
            errors.append(f"unknown quality_flag values {unknown}")
    # 6. population > 0 and constant per location
    if {"population", "location"} <= cols and len(df):
        pop = df["population"].astype("float64")
        if not (pop > 0).all():
            errors.append("population must be > 0 (and not NaN)")
        n_unique = pop.groupby(df["location"].astype(str)).nunique()
        varying = sorted(n_unique[n_unique > 1].index)
        if varying:
            errors.append(f"population not constant within location for {varying}")
    # 7. denominator >= target where both present
    if {"denominator", "target"} <= cols:
        both = df["denominator"].notna() & df["target"].notna()
        over = both & (df["target"] > df["denominator"])
        if over.any():
            errors.append(f"target exceeds denominator in {int(over.sum())} rows")
    # 9. gap-free weekly range within each (disease, location)
    if {"disease", "location", "week_start"} <= cols and len(df):
        g = df.assign(_ws=pd.to_datetime(df["week_start"])).groupby(
            [df["disease"].astype(str), df["location"].astype(str)], sort=False
        )["_ws"]
        span = (g.max() - g.min()).dt.days // 7 + 1
        complete = span == g.count()
        gappy = sorted("/".join(map(str, k)) for k in complete.index[~complete.to_numpy()])
        if gappy:
            errors.append(f"weekly range has gaps (missing rows) for {gappy}")
    if errors:
        raise SchemaError("observations invalid:\n- " + "\n- ".join(errors))


def validate_covariates(df: pd.DataFrame, expected: Sequence[str]) -> None:
    """Fixed columns present; key unique; Mondays; expected covariate columns present and
    float64; sorted by key; no inf values (NaN allowed)."""
    errors: list[str] = []
    missing_fixed = [c for c in COVARIATE_FIXED_COLUMNS if c not in df.columns]
    if missing_fixed:
        errors.append(f"missing fixed covariate columns {missing_fixed}")
    _check_dtypes(df, COVARIATE_FIXED_COLUMNS, errors)
    _check_key(df, COVARIATE_KEY, errors)
    missing = [c for c in expected if c not in df.columns]
    if missing:
        errors.append(f"missing covariate columns {missing}")
    for c in expected:
        if c in df.columns:
            if str(df[c].dtype) != "float64":
                errors.append(f"covariate '{c}' has dtype {df[c].dtype}, expected float64")
            elif np.isinf(df[c].to_numpy()).any():
                errors.append(f"covariate '{c}' contains inf")
    if errors:
        raise SchemaError("covariates invalid:\n- " + "\n- ".join(errors))


def filter_as_of(df: pd.DataFrame, cutoff: pd.Timestamp, *, horizon_weeks: int = 0) -> pd.DataFrame:
    """Rows usable to forecast from `cutoff` (a Monday): week_start + 7 days <= cutoff, i.e.
    only weeks that have fully ENDED before the cutoff. `horizon_weeks` > 0 additionally
    withholds that many most-recent complete weeks (a reporting lag). Raises ValueError if
    cutoff is not a Monday."""
    cutoff = pd.Timestamp(cutoff)
    if cutoff.weekday() != 0 or cutoff != cutoff.normalize():
        raise ValueError(f"cutoff must be a Monday at 00:00 (got {cutoff})")
    if horizon_weeks < 0:
        raise ValueError("horizon_weeks must be >= 0")
    limit = cutoff - _WEEK * horizon_weeks
    mask = pd.to_datetime(df["week_start"]) + _WEEK <= limit
    return df.loc[mask].copy()

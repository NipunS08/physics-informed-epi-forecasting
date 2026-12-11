"""ISO-week calendar utilities (subtask 1.7, AD-7). The only place that does calendar math.

Every operation here is within-week (AD-10): no value ever depends on a day outside its week.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

import pandas as pd

_WEEK = pd.Timedelta(days=7)


def _as_naive_series(dates: pd.Series | pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(dates) if isinstance(dates, pd.DatetimeIndex) else dates
    s = pd.to_datetime(s)
    if getattr(s.dt, "tz", None) is not None:
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    out: pd.Series = s.astype("datetime64[ns]")
    return out


def iso_week_start(dates: pd.Series | pd.DatetimeIndex) -> pd.Series:
    """Monday 00:00 of the ISO week containing each date (timezone-naive datetime64[ns])."""
    d = _as_naive_series(dates)
    out: pd.Series = d.dt.normalize() - pd.to_timedelta(d.dt.day_of_week, unit="D")
    return out


def period_to_iso_week(
    start: pd.Series, end: pd.Series, *, expected_days: int = 7, tolerance_days: int = 1
) -> tuple[pd.Series, pd.Series]:
    """Mid-week rule (AD-7): week_start = iso_week_start(start + 3 days).
    Returns (week_start, valid_mask); valid_mask is False when (end - start + 1 day)
    differs from expected_days by more than tolerance_days."""
    s = _as_naive_series(start).dt.normalize()
    e = _as_naive_series(end).dt.normalize()
    week = iso_week_start(s + pd.Timedelta(days=3))
    length = (e - s).dt.days + 1
    valid = (length - expected_days).abs() <= tolerance_days
    return week, valid.fillna(False).astype(bool)


def daily_to_weekly(
    df: pd.DataFrame,
    *,
    date_col: str,
    value_cols: list[str],
    by: list[str],
    how: Literal["sum", "mean", "last"],
    min_days: int = 7,
) -> pd.DataFrame:
    """Aggregate daily rows to ISO weeks.

    Output columns: by + ['week_start'] + value_cols + ['n_days']. Weeks with fewer than
    `min_days` distinct source days are dropped (partial weeks); the number dropped is stored in
    ``result.attrs['n_partial_weeks']``. NaN handling: 'sum' uses min_count=1 (all-NaN week ->
    NaN), 'mean' skips NaN, 'last' takes the last non-NaN value within the week only."""
    work = df[[*by, date_col, *value_cols]].copy()
    work[date_col] = _as_naive_series(work[date_col]).dt.normalize()
    work = work.sort_values([*by, date_col], kind="mergesort")
    work["week_start"] = iso_week_start(work[date_col])
    keys = [*by, "week_start"]
    grouped = work.groupby(keys, sort=True, observed=True)
    if how == "sum":
        values = grouped[value_cols].sum(min_count=1)
    elif how == "mean":
        values = grouped[value_cols].mean()
    elif how == "last":
        values = grouped[value_cols].last()  # last non-NaN within the group
    else:  # pragma: no cover - guarded by Literal
        raise ValueError(f"unknown how '{how}'")
    n_days = grouped[date_col].nunique().rename("n_days")
    out = values.join(n_days).reset_index()
    keep = out["n_days"] >= min_days
    n_dropped = int((~keep).sum())
    out = out.loc[keep, [*keys, *value_cols, "n_days"]].reset_index(drop=True)
    out["n_days"] = out["n_days"].astype("int64")
    out.attrs["n_partial_weeks"] = n_dropped
    return out


def iso_year_week(week_start: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(iso_year, iso_week) via week_start.dt.isocalendar()."""
    cal = pd.to_datetime(week_start).dt.isocalendar()
    return cal["year"].astype("int16"), cal["week"].astype("int8")


def latest_complete_week(today: date) -> pd.Timestamp:
    """Monday of the last ISO week that ended strictly before `today`."""
    t = pd.Timestamp(today).normalize()
    this_monday = t - pd.Timedelta(days=t.weekday())
    return this_monday - _WEEK


def complete_weekly_index(
    week_start_min: pd.Timestamp, week_start_max: pd.Timestamp
) -> pd.DatetimeIndex:
    """pd.date_range(min, max, freq='W-MON'): makes gaps explicit (missing weeks -> NaN rows)."""
    return pd.date_range(week_start_min, week_start_max, freq="W-MON", name="week_start")

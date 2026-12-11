"""T-WEEK-1..7 and T-LEAK-1: ISO-week calendar utilities."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from epiforecast.data.weekly import (
    complete_weekly_index,
    daily_to_weekly,
    iso_week_start,
    iso_year_week,
    latest_complete_week,
    period_to_iso_week,
)


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def test_week1_iso_week_53() -> None:
    ws = iso_week_start(pd.Series([ts("2020-12-31")]))
    assert ws.iloc[0] == ts("2020-12-28")
    y, w = iso_year_week(ws)
    assert (int(y.iloc[0]), int(w.iloc[0])) == (2020, 53)
    assert y.dtype == "int16" and w.dtype == "int8"


def test_week2_year_boundary() -> None:
    assert iso_week_start(pd.Series([ts("2021-01-03")])).iloc[0] == ts("2020-12-28")
    assert iso_week_start(pd.DatetimeIndex([ts("2021-01-04")])).iloc[0] == ts("2021-01-04")


def test_week3_sunday_start_mapping() -> None:
    week, valid = period_to_iso_week(pd.Series([ts("2013-12-29")]), pd.Series([ts("2014-01-04")]))
    assert week.iloc[0] == ts("2013-12-30")
    assert bool(valid.iloc[0])


def test_week4_mmwr_mapping() -> None:
    start = pd.Series([ts("2023-12-31")])  # MMWR 202401 (Sunday)
    week, valid = period_to_iso_week(start, start + pd.Timedelta(days=6))
    assert week.iloc[0] == ts("2024-01-01") and bool(valid.iloc[0])


def test_period_bad_length() -> None:
    s = pd.Series([ts("2014-01-05"), ts("2014-01-05"), ts("2014-01-05")])
    e = pd.Series([ts("2014-01-11"), ts("2014-01-31"), ts("2014-01-12")])
    _, valid = period_to_iso_week(s, e)
    assert valid.tolist() == [True, False, True]  # 7 days, 27 days, 8 days (within tolerance)


def _daily(start: str, n: int, values=None, loc: str = "BRA") -> pd.DataFrame:
    d = pd.date_range(start, periods=n, freq="D")
    v = np.arange(n, dtype=float) if values is None else np.asarray(values, dtype=float)
    return pd.DataFrame({"loc": loc, "date": d, "x": v})


def test_week5_partial_weeks_dropped() -> None:
    df = _daily("2022-01-05", 20)  # Wed .. Mon: partial at both ends
    out = daily_to_weekly(df, date_col="date", value_cols=["x"], by=["loc"], how="sum")
    assert out["week_start"].tolist() == [ts("2022-01-10"), ts("2022-01-17")]
    assert out.attrs["n_partial_weeks"] == 2
    assert out.columns.tolist() == ["loc", "week_start", "x", "n_days"]
    assert out["x"].tolist() == [sum(range(5, 12)), sum(range(12, 19))]


def test_week6_weekly_reporting_sum() -> None:
    vals = [0, 0, 0, 0, 0, 0, 4210]  # Mon..Sat zeros, Sunday value
    out = daily_to_weekly(
        _daily("2023-06-05", 7, vals), date_col="date", value_cols=["x"], by=["loc"], how="sum"
    )
    assert out["x"].tolist() == [4210.0]


def test_nan_rules_sum_mean_last() -> None:
    vals = [np.nan] * 7 + [1, np.nan, 3, np.nan, np.nan, np.nan, np.nan]
    df = _daily("2023-06-05", 14, vals)
    kw = {"date_col": "date", "value_cols": ["x"], "by": ["loc"]}
    s = daily_to_weekly(df, how="sum", **kw)["x"]
    assert np.isnan(s.iloc[0]) and s.iloc[1] == 4.0
    m = daily_to_weekly(df, how="mean", **kw)["x"]
    assert np.isnan(m.iloc[0]) and m.iloc[1] == 2.0
    last = daily_to_weekly(df, how="last", **kw)["x"]
    # the first week is all NaN; 'last' must NOT carry week 2's value backward or week 1 forward
    assert np.isnan(last.iloc[0]) and last.iloc[1] == 3.0


def test_multiple_groups_and_tz() -> None:
    a = _daily("2023-06-05", 7, [1] * 7, loc="A")
    b = _daily("2023-06-05", 7, [2] * 7, loc="B")
    b["date"] = b["date"].dt.tz_localize("UTC")
    out = daily_to_weekly(
        pd.concat([a, b.assign(date=b["date"].dt.tz_localize(None))]),
        date_col="date",
        value_cols=["x"],
        by=["loc"],
        how="sum",
    )
    assert out["x"].tolist() == [7.0, 14.0]
    tz = iso_week_start(pd.Series(pd.to_datetime(["2023-06-11 23:30"]).tz_localize("UTC")))
    assert tz.iloc[0] == ts("2023-06-05")


def test_latest_complete_week_and_index() -> None:
    assert latest_complete_week(date(2026, 12, 11)) == ts("2026-11-30")  # Friday
    assert latest_complete_week(date(2026, 12, 7)) == ts("2026-11-30")  # Monday
    assert latest_complete_week(date(2026, 12, 6)) == ts("2026-11-23")  # Sunday: week not ended
    idx = complete_weekly_index(ts("2020-12-21"), ts("2021-01-11"))
    assert len(idx) == 4 and all(d.weekday() == 0 for d in idx)


@settings(max_examples=200, deadline=None)
@given(st.dates(min_value=date(1990, 1, 1), max_value=date(2040, 12, 31)))
def test_week7_property_monday_contains_date(d: date) -> None:
    ws = iso_week_start(pd.Series([pd.Timestamp(d)])).iloc[0]
    assert ws.weekday() == 0
    assert ws <= pd.Timestamp(d) < ws + pd.Timedelta(days=7)


@settings(max_examples=60, deadline=None)
@given(
    start=st.dates(min_value=date(2019, 1, 1), max_value=date(2024, 1, 1)),
    n=st.integers(min_value=14, max_value=60),
    how=st.sampled_from(["sum", "mean", "last"]),
    data=st.data(),
)
def test_leak1_future_values_do_not_change_past_weeks(start, n, how, data) -> None:
    vals = data.draw(
        st.lists(
            st.one_of(st.none(), st.floats(min_value=0, max_value=1e6)), min_size=n, max_size=n
        )
    )
    vals = [np.nan if v is None else v for v in vals]
    df = _daily(str(start), n, vals)
    kw = {"date_col": "date", "value_cols": ["x"], "by": ["loc"], "how": how}
    base = daily_to_weekly(df, **kw)
    if len(base) < 2:
        return
    w = base["week_start"].iloc[-2]
    later = df["date"] >= w + pd.Timedelta(days=7)
    changed = df.copy()
    changed.loc[later, "x"] = data.draw(st.floats(min_value=0, max_value=1e6))
    after = daily_to_weekly(changed, **kw)
    keep_b = base["week_start"] <= w
    keep_a = after["week_start"] <= w
    pd.testing.assert_frame_equal(
        base.loc[keep_b].reset_index(drop=True), after.loc[keep_a].reset_index(drop=True)
    )


def test_timedelta_helper_sanity() -> None:
    assert date(2026, 12, 11) - timedelta(days=11) == date(2026, 11, 30)

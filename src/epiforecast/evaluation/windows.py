"""Input windows for the Step 4 baselines trained here (LightGBM, LSTM, PatchTST).

Every series is put on the log1p scale and a window is expressed relative to its *anchor*, the
last observed value in it, so one global model can learn from countries whose counts differ by
orders of magnitude. A model predicts ``log1p(y[e + k]) - anchor`` for the forecast offsets k
(weeks after the window's last week e); the forecast is ``expm1(anchor + prediction)``.

Everything here works on the as-of slice it is given: training windows end at weeks the slice
contains, and their targets are weeks the slice contains, so nothing after the cutoff is read.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from epiforecast.evaluation.forecasters import ok_series

FloatArray = NDArray[np.float64]
_WEEK = pd.Timedelta(days=7)


def last_complete_week(cutoff: pd.Timestamp, lag_weeks: int = 0) -> pd.Timestamp:
    """week_start of the last week a forecaster at `cutoff` may see."""
    return pd.Timestamp(cutoff) - _WEEK * (1 + lag_weeks)


def log_series(history: pd.DataFrame, last_week: pd.Timestamp) -> pd.Series:
    """log1p of the ``ok`` target on a regular weekly index from the first observation to
    `last_week` (NaN where a week is missing). Empty if there is no observation."""
    s = ok_series(history).dropna()
    s = s[s.index <= last_week]
    if s.empty:
        return pd.Series(dtype=np.float64)
    idx = pd.date_range(s.index[0], last_week, freq="7D")
    return pd.Series(np.log1p(s.clip(lower=0.0)), dtype=np.float64).reindex(idx)


def calendar(weeks: pd.DatetimeIndex | pd.Series) -> FloatArray:
    """(n, 2) sine and cosine of the time of year of each week_start."""
    w = pd.DatetimeIndex(weeks)
    angle = 2 * np.pi * (w.day_of_year.to_numpy(dtype=np.float64) - 1) / 365.25
    return np.stack([np.sin(angle), np.cos(angle)], axis=-1)


def _window(v: FloatArray, end: int, length: int) -> tuple[FloatArray, float, int]:
    """Window of `length` values ending at index `end` (inclusive), forward-filled, padded on
    the left with its first value, minus the anchor. Returns (window, anchor, observed count)."""
    raw = v[max(0, end - length + 1) : end + 1]
    observed = int(np.isfinite(raw).sum())
    if observed == 0:
        return np.full(length, np.nan), np.nan, 0
    w: FloatArray = np.asarray(pd.Series(raw).ffill().bfill(), dtype=np.float64)
    if len(w) < length:
        w = np.concatenate([np.full(length - len(w), w[0]), w]).astype(np.float64)
    anchor = float(w[-1])
    return w - anchor, anchor, observed


@dataclass(frozen=True)
class Windows:
    """N windows of length L with targets at H offsets (NaN where not observed)."""

    x: FloatArray  # (N, L) log1p values minus the anchor
    anchor: FloatArray  # (N,)
    y: FloatArray  # (N, H) log1p target minus the anchor
    end_week: pd.DatetimeIndex  # (N,) week_start of each window's last week
    offsets: tuple[int, ...]  # weeks after end_week of each target column

    def __len__(self) -> int:
        return len(self.anchor)

    def context_calendar(self) -> FloatArray:
        """(N, L, 2) time of year of every week in every window."""
        n, length = self.x.shape
        rel = np.arange(-length + 1, 1)
        weeks = self.end_week.to_numpy()[:, None] + rel[None, :] * np.timedelta64(7, "D")
        return calendar(pd.DatetimeIndex(weeks.ravel())).reshape(n, length, 2)

    def target_calendar(self) -> FloatArray:
        """(N, H, 2) time of year of every target week."""
        n = len(self)
        off = np.asarray(self.offsets)
        weeks = self.end_week.to_numpy()[:, None] + off[None, :] * np.timedelta64(7, "D")
        return calendar(pd.DatetimeIndex(weeks.ravel())).reshape(n, len(off), 2)


def _stack(
    xs: list[FloatArray],
    anchors: list[float],
    ys: list[FloatArray],
    weeks: list[pd.Timestamp],
    length: int,
    offsets: Sequence[int],
) -> Windows:
    h = len(offsets)
    return Windows(
        x=np.array(xs, dtype=np.float64).reshape(-1, length),
        anchor=np.array(anchors, dtype=np.float64),
        y=np.array(ys, dtype=np.float64).reshape(-1, h),
        end_week=pd.DatetimeIndex(weeks),
        offsets=tuple(int(k) for k in offsets),
    )


def training_windows(
    asof: pd.DataFrame,
    last_week: pd.Timestamp,
    length: int,
    offsets: Sequence[int],
    *,
    min_obs: int = 4,
) -> Windows:
    """Every window of every location in the as-of slice that ends on an observed week, has at
    least `min_obs` observed weeks and at least one observed target. Targets beyond
    `last_week` do not exist in the slice, so they are NaN and never used."""
    xs: list[FloatArray] = []
    anchors: list[float] = []
    ys: list[FloatArray] = []
    weeks: list[pd.Timestamp] = []
    off = np.asarray(offsets)
    for _, g in asof.groupby("location", observed=True, sort=True):
        s = log_series(g, last_week)
        if s.empty:
            continue
        v = s.to_numpy(dtype=np.float64)
        n = len(v)
        for e in range(n):
            if not np.isfinite(v[e]):
                continue
            w, a, obs = _window(v, e, length)
            if obs < min_obs:
                continue
            idx = e + off
            y = np.where(idx < n, v[np.minimum(idx, n - 1)], np.nan) - a
            if not np.isfinite(y).any():
                continue
            xs.append(w)
            anchors.append(a)
            ys.append(y)
            weeks.append(s.index[e])
    return _stack(xs, anchors, ys, weeks, length, offsets)


@dataclass(frozen=True)
class Context:
    """The window a trained model forecasts from, or the reason there is none."""

    x: FloatArray  # (L,)
    anchor: float
    end_week: pd.Timestamp
    offsets: tuple[int, ...]
    note: str = ""


def forecast_context(
    history: pd.DataFrame,
    cutoff: pd.Timestamp,
    targets: pd.DatetimeIndex,
    length: int,
    *,
    lag_weeks: int = 0,
    max_staleness_weeks: int = 4,
    min_obs: int = 4,
) -> Context:
    """Window ending at the last week visible at `cutoff`; offsets of the target weeks from
    it. Same staleness rule as ``Naive``: no forecast if the last observation is older."""
    last_week = last_complete_week(cutoff, lag_weeks)
    offsets = tuple(int(k) for k in ((targets - last_week) / _WEEK).astype(int))
    empty = np.full(length, np.nan)
    s = log_series(history, last_week)
    if s.empty:
        return Context(empty, np.nan, last_week, offsets, "no observations")
    last_obs = s.dropna().index[-1]
    if last_obs < last_week - _WEEK * (max_staleness_weeks - 1):
        return Context(
            empty, np.nan, last_week, offsets, f"last observation {last_obs.date()} is stale"
        )
    w, a, obs = _window(s.to_numpy(dtype=np.float64), len(s) - 1, length)
    if obs < min_obs:
        return Context(
            empty, np.nan, last_week, offsets, f"only {obs} observed weeks in the window"
        )
    return Context(w, a, last_week, offsets)


def stack_contexts(contexts: Sequence[Context], length: int) -> Windows:
    """Usable contexts as a Windows batch (targets NaN)."""
    h = len(contexts[0].offsets) if contexts else 0
    return _stack(
        [c.x for c in contexts],
        [c.anchor for c in contexts],
        [np.full(h, np.nan) for _ in contexts],
        [c.end_week for c in contexts],
        length,
        contexts[0].offsets if contexts else (),
    )


def raw_context(
    history: pd.DataFrame, cutoff: pd.Timestamp, *, lag_weeks: int, max_weeks: int
) -> tuple[FloatArray, pd.Timestamp]:
    """Counts (not logged) on a regular weekly grid up to the last OBSERVED week visible at
    `cutoff`, at most `max_weeks` long, NaN for missing weeks; and that last week. Used by
    the zero-shot models, which scale their inputs themselves."""
    last_week = last_complete_week(cutoff, lag_weeks)
    s = ok_series(history).dropna()
    s = s[s.index <= last_week]
    if s.empty:
        return np.array([], dtype=np.float64), last_week
    idx = pd.date_range(s.index[0], s.index[-1], freq="7D")
    v = s.clip(lower=0.0).reindex(idx).to_numpy(dtype=np.float64)
    return v[-max_weeks:], s.index[-1]

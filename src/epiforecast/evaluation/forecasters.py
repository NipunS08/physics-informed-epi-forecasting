"""Point forecasters scored by the backtest.

Each forecaster is called with the as-of history of ONE (disease, location) — the rows that
``data.schema.filter_as_of`` returns for the origin — and the target weeks, and returns one
point forecast per target week (NaN where it cannot forecast) plus an optional note. It never
sees the full panel, so it cannot read a week after the cutoff.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from epiforecast.fitting.config import FitDefaults
from epiforecast.fitting.fit import fit_window, forecast, window_data
from epiforecast.fitting.problem import FitProblem

FloatArray = NDArray[np.float64]
_WEEK = pd.Timedelta(days=7)


@dataclass(frozen=True)
class Forecast:
    point: FloatArray  # one value per target week
    note: str = ""  # why there is no forecast, or fit diagnostics
    fit_r2: float = float("nan")


Forecaster = Callable[[pd.DataFrame, pd.Timestamp, pd.DatetimeIndex], Forecast]


def ok_series(history: pd.DataFrame) -> pd.Series:
    """Observed target by week_start, ``ok`` rows only, sorted."""
    ok = history[history["quality_flag"] == "ok"]
    return ok.set_index("week_start")["target"].astype(float).sort_index()


def _nan(n: int, note: str) -> Forecast:
    return Forecast(np.full(n, np.nan), note)


@dataclass(frozen=True)
class Naive:
    """Last observed value, if it is at most `max_staleness_weeks` before the last complete
    week the forecaster may see (``last_week``)."""

    max_staleness_weeks: int = 4
    lag_weeks: int = 0

    def __call__(
        self, history: pd.DataFrame, cutoff: pd.Timestamp, targets: pd.DatetimeIndex
    ) -> Forecast:
        s = ok_series(history).dropna()
        if s.empty:
            return _nan(len(targets), "no observations")
        last_week = cutoff - _WEEK * (1 + self.lag_weeks)
        if s.index[-1] < last_week - _WEEK * (self.max_staleness_weeks - 1):
            return _nan(len(targets), f"last observation {s.index[-1].date()} is stale")
        return Forecast(np.full(len(targets), float(s.iloc[-1])))


@dataclass(frozen=True)
class SeasonalNaive:
    """Value observed 52 weeks before each target week (same season last year)."""

    def __call__(
        self, history: pd.DataFrame, cutoff: pd.Timestamp, targets: pd.DatetimeIndex
    ) -> Forecast:
        s = ok_series(history)
        back = targets - 52 * _WEEK
        point = s.reindex(back).to_numpy(dtype=np.float64)
        note = "" if np.isfinite(point).all() else "no observation 52 weeks before"
        return Forecast(point, note)


@dataclass(frozen=True)
class Physics:
    """Step 2 physics-only model refitted at every origin on the last `fit_weeks` complete
    weeks it may see, then run forward to the target weeks (``fitting.fit.forecast``)."""

    problem: FitProblem
    settings: FitDefaults
    fit_weeks: int
    loss: str | None = None
    n_starts: int | None = None
    start_grid: tuple[tuple[str, int], ...] = ()
    lag_weeks: int = 0

    def __call__(
        self, history: pd.DataFrame, cutoff: pd.Timestamp, targets: pd.DatetimeIndex
    ) -> Forecast:
        if history.empty:
            return _nan(len(targets), "no observations")
        end = cutoff - _WEEK * (1 + self.lag_weeks)
        start = end - _WEEK * (self.fit_weeks - 1)
        origin = pd.Timestamp(self.problem.disease.data.start)
        if start < origin:
            return _nan(len(targets), f"fit window starts before data.start ({start.date()})")
        try:
            data = window_data(history, self.problem, str(history["location"].iloc[0]), start, end)
            result = fit_window(
                self.problem,
                data,
                self.settings,
                loss=self.loss,
                n_starts=self.n_starts,
                start_grid=dict(self.start_grid),
            )
        except ValueError as exc:
            return _nan(len(targets), str(exc))
        steps = int((targets[-1] - end) / _WEEK)
        fc = forecast(self.problem, result, steps).set_index("week_start")["predicted"]
        point = fc.reindex(targets).to_numpy(dtype=np.float64)
        return Forecast(point, "", float(result.metrics.get("r2_log", np.nan)))

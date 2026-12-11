"""Prediction intervals from past forecast errors (causal, distribution-free).

For a forecast made at origin t by model m for disease d at horizon h, the calibration set is
every earlier forecast (m, d, h, any location of d) whose target week had ENDED before t
(``target_week + 7 days <= t - lag``) and fell in the `calibration_weeks` before t. Errors are
taken on the log1p scale, ``e = log1p(observed) - log1p(point)``, and the central interval at
level L is ``expm1(log1p(point) + quantile(e, (1 ± L) / 2))``, clipped at 0. Points with fewer
than `min_errors` past errors get no interval.

This is split-conformal prediction on a sliding window: nothing about a week is used before
the week has been observed, so intervals obey the same leakage rule as the point forecasts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from epiforecast.evaluation.config import IntervalConfig

_WEEK = pd.Timedelta(days=7)


def level_name(level: float) -> str:
    return f"{round(level * 100):d}"


def interval_columns(levels: list[float]) -> list[str]:
    cols = []
    for lv in levels:
        cols += [f"lo_{level_name(lv)}", f"hi_{level_name(lv)}"]
    return cols


def log_errors(observed: pd.Series, point: pd.Series) -> pd.Series:
    out: pd.Series = np.log1p(observed.clip(lower=0)) - np.log1p(point.clip(lower=0))
    return out


def add_intervals(
    forecasts: pd.DataFrame, cfg: IntervalConfig, *, lag_weeks: int = 0
) -> pd.DataFrame:
    """Return a copy of `forecasts` (needs disease, model, horizon, origin, target_week,
    point, observed) with lo_/hi_ columns per level and ``n_cal`` (calibration errors)."""
    out = forecasts.copy()
    for col in [*interval_columns(cfg.levels), "n_cal"]:
        out[col] = np.nan
    err = log_errors(out["observed"], out["point"])
    for _, g in out.groupby(["disease", "model", "horizon"], sort=False):
        e = err.loc[g.index]
        ok = np.isfinite(e.to_numpy())
        cal_weeks = g["target_week"].to_numpy()[ok]
        cal_err = e.to_numpy()[ok]
        order = np.argsort(cal_weeks, kind="stable")
        cal_weeks, cal_err = cal_weeks[order], cal_err[order]
        for origin, rows in g.groupby("origin", sort=False).groups.items():
            o = pd.Timestamp(origin)  # type: ignore[call-overload]
            upper = (o - _WEEK * (1 + lag_weeks)).to_datetime64()
            lower = (o - _WEEK * cfg.calibration_weeks).to_datetime64()
            i0 = np.searchsorted(cal_weeks, lower, side="left")
            i1 = np.searchsorted(cal_weeks, upper, side="right")
            sample = cal_err[i0:i1]
            out.loc[rows, "n_cal"] = len(sample)
            if len(sample) < cfg.min_errors:
                continue
            base = np.log1p(out.loc[rows, "point"].clip(lower=0).to_numpy())
            for lv in cfg.levels:
                q_lo, q_hi = np.quantile(sample, [(1 - lv) / 2, (1 + lv) / 2])
                name = level_name(lv)
                out.loc[rows, f"lo_{name}"] = np.clip(np.expm1(base + q_lo), 0, None)
                out.loc[rows, f"hi_{name}"] = np.clip(np.expm1(base + q_hi), 0, None)
    return out

"""Step 6c: ensembles of saved point forecasts.

An ensemble forecast for (disease, location, origin, horizon) combines the point forecasts its
members made for that cell; it exists only where every member has a finite point. ``equal``
takes the arithmetic mean. ``inverse_error`` weights each member by 1 / its mean absolute log
error over earlier forecasts of the same disease and horizon (all locations) whose target week
had ended before the origin and fell in the last `calibration_weeks` weeks, the same causal
window as the prediction intervals (``intervals.py``); until every member has `min_errors`
such errors the weights are equal. So no ensemble ever uses a week it could not have seen.

Ensemble rows then go through the same intervals, scores and common set as every other model:
their intervals are split-conformal from the ensemble's own past errors.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from epiforecast.evaluation.config import EnsembleConfig
from epiforecast.evaluation.intervals import log_errors

_WEEK = pd.Timedelta(days=7)
_KEYS = ["disease", "location", "origin", "horizon"]


def _past_mean_abs_error(
    g: pd.DataFrame, origins: np.ndarray, calibration_weeks: int, lag_weeks: int
) -> tuple[np.ndarray, np.ndarray]:
    """(mean |log error|, count) of the rows of `g` (one model, disease, horizon) whose target
    week ended before each origin and lies in its calibration window."""
    err = np.abs(log_errors(g["observed"], g["point"]).to_numpy())
    ok = np.isfinite(err)
    weeks = g["target_week"].to_numpy()[ok].astype("datetime64[ns]")
    e = err[ok]
    order = np.argsort(weeks, kind="stable")
    weeks, e = weeks[order], e[order]
    csum = np.concatenate([[0.0], np.cumsum(e)])
    o = pd.to_datetime(origins)
    upper = (o - _WEEK * (1 + lag_weeks)).to_numpy(dtype="datetime64[ns]")
    lower = (o - _WEEK * calibration_weeks).to_numpy(dtype="datetime64[ns]")
    i0 = np.searchsorted(weeks, lower, side="left")
    i1 = np.searchsorted(weeks, upper, side="right")
    n = i1 - i0
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, (csum[i1] - csum[i0]) / np.maximum(n, 1), np.nan)
    return mean, n


def ensemble_rows(
    forecasts: pd.DataFrame, name: str, ens: EnsembleConfig, *, lag_weeks: int = 0
) -> pd.DataFrame:
    """Rows of ensemble `name` for every disease whose forecasts contain all members.
    `forecasts` needs the backtest forecast columns and ``observed``."""
    out = []
    for disease, fd in forecasts.groupby("disease", sort=False):
        if not set(ens.members) <= set(fd["model"]):
            continue
        wide = fd[fd["model"].isin(ens.members)].pivot_table(
            index=[*_KEYS, "target_week"], columns="model", values="point", aggfunc="first"
        )
        wide = wide.dropna(subset=ens.members)  # a cell needs every member's point
        if wide.empty:
            continue
        pts = wide[ens.members].to_numpy(dtype=np.float64)
        if ens.weights == "equal":
            point = pts.mean(axis=1)
        else:
            cells = wide.reset_index()
            weights = np.ones_like(pts)
            for h, idx in cells.groupby("horizon").groups.items():
                rows = np.asarray(cells.index.get_indexer(idx))
                origins = cells.loc[idx, "origin"].to_numpy()
                inv = np.ones((len(rows), len(ens.members)))
                enough = np.ones(len(rows), dtype=bool)
                for j, m in enumerate(ens.members):
                    g = fd[(fd["model"] == m) & (fd["horizon"] == h)]
                    mean, n = _past_mean_abs_error(g, origins, ens.calibration_weeks, lag_weeks)
                    inv[:, j] = 1.0 / np.maximum(mean, 1e-6)
                    enough &= n >= ens.min_errors
                inv[~enough] = 1.0
                weights[rows] = inv
            point = (pts * weights).sum(axis=1) / weights.sum(axis=1)
        cells = wide.reset_index()[[*_KEYS, "target_week"]]
        cells["disease"] = str(disease)
        cells["model"] = name
        cells["point"] = point
        cells["fit_r2"] = np.nan
        cells["note"] = ""
        obs = fd.drop_duplicates(["location", "origin", "horizon"])[
            ["location", "origin", "horizon", "observed"]
        ]
        out.append(cells.merge(obs, on=["location", "origin", "horizon"], how="left"))
    if not out:
        return forecasts.iloc[0:0]
    return pd.concat(out, ignore_index=True)[list(forecasts.columns)]


def with_ensembles(
    forecasts: pd.DataFrame, ensembles: Mapping[str, EnsembleConfig], *, lag_weeks: int = 0
) -> pd.DataFrame:
    """`forecasts` without any saved ensemble rows, plus freshly computed ones."""
    base = forecasts[~forecasts["model"].isin(list(ensembles))]
    parts = [base] + [
        ensemble_rows(base, name, ens, lag_weeks=lag_weeks) for name, ens in ensembles.items()
    ]
    parts = [p for p in parts if len(p)]
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["disease", "location", "model", "origin", "horizon"]).reset_index(
        drop=True
    )

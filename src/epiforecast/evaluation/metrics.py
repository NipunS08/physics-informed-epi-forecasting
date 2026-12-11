"""Scores for backtest forecasts: absolute error, MASE, interval coverage and width.

MASE (Hyndman & Koehler 2006): absolute error divided by the in-sample MAE of the one-week
naive forecast. The scale for a forecast made at origin t uses only the location's history
that had ended before t (weeks w with ``w + 7 days <= t - lag``, consecutive pairs only), so
the denominator obeys the same leakage rule as the forecast.

Models are compared on a common set: for each disease, the (location, origin, horizon) rows
where every model of that disease has a point forecast and the target week was observed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from epiforecast.evaluation.intervals import level_name

_WEEK = pd.Timedelta(days=7)


def mase_scales(history: pd.DataFrame, origins: pd.DataFrame, *, lag_weeks: int = 0) -> pd.Series:
    """`history`: disease, location, week_start, target (ok rows). `origins`: disease,
    location, origin. Returns the MASE scale for each `origins` row (same index)."""
    out = pd.Series(np.nan, index=origins.index, dtype=np.float64)
    hist = {k: g for k, g in history.groupby(["disease", "location"], sort=False)}
    for key, o in origins.groupby(["disease", "location"], sort=False):
        g = hist.get(key)
        if g is None:
            continue
        s = g.set_index("week_start")["target"].sort_index().dropna()
        weeks = s.index
        consecutive = (weeks[1:] - weeks[:-1]) == _WEEK
        diffs = np.abs(np.diff(s.to_numpy()))[consecutive]
        later = weeks[1:][consecutive].to_numpy()  # pair is usable once this week has ended
        csum = np.concatenate([[0.0], np.cumsum(diffs)])
        limit = (pd.to_datetime(o["origin"]) - _WEEK * (1 + lag_weeks)).to_numpy(
            dtype="datetime64[ns]"
        )
        n = np.searchsorted(later.astype("datetime64[ns]"), limit, side="right")
        with np.errstate(invalid="ignore", divide="ignore"):
            scale = np.where(n > 0, csum[n] / np.maximum(n, 1), np.nan)
        out.loc[o.index] = scale
    return out


def score(
    forecasts: pd.DataFrame,
    history: pd.DataFrame,
    levels: Sequence[float],
    *,
    lag_weeks: int = 0,
) -> pd.DataFrame:
    """Add abs_err, scale, scaled_err, and covered_/width_ per interval level."""
    out = forecasts.copy()
    out["abs_err"] = (out["point"] - out["observed"]).abs()
    out["scale"] = mase_scales(history, out[["disease", "location", "origin"]], lag_weeks=lag_weeks)
    out["scaled_err"] = out["abs_err"] / out["scale"].where(out["scale"] > 0)
    for lv in levels:
        n = level_name(lv)
        lo, hi = out[f"lo_{n}"], out[f"hi_{n}"]
        has = lo.notna() & hi.notna() & out["observed"].notna()
        out[f"covered_{n}"] = np.where(
            has, ((out["observed"] >= lo) & (out["observed"] <= hi)).astype(float), np.nan
        )
        # width relative to the observed level, so it can be averaged across locations
        out[f"relwidth_{n}"] = np.where(has, (hi - lo) / (out["observed"] + 1.0), np.nan)
    return out


def common_set(scored: pd.DataFrame) -> pd.DataFrame:
    """Rows of the (location, origin, horizon) cells where every model of the disease has a
    finite point, scaled error and observed value."""
    keys = ["disease", "location", "origin", "horizon"]
    usable = scored["point"].notna() & scored["observed"].notna() & scored["scaled_err"].notna()
    n_models = scored.groupby("disease")["model"].nunique()
    counts = scored[usable].groupby(keys)["model"].nunique().rename("n_ok").reset_index()
    counts = counts[counts["n_ok"] == counts["disease"].map(n_models)]
    return scored[usable].merge(counts[keys], on=keys, how="inner")


def _gmean(x: pd.Series) -> float:
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.exp(np.mean(np.log(x)))) if len(x) else np.nan


def summarize(common: pd.DataFrame, by: Sequence[str], levels: Sequence[float]) -> pd.DataFrame:
    """One row per `by` + model: n, MASE, relative MAE (geometric mean over locations of
    MAE / naive MAE), share of forecasts beating naive, coverage and width per level."""
    keys = ["disease", "location", "origin", "horizon"]
    naive = common[common["model"] == "naive"][[*keys, "abs_err"]].rename(
        columns={"abs_err": "naive_err"}
    )
    c = common.merge(naive, on=keys, how="left")
    c["beats"] = (c["abs_err"] < c["naive_err"]).astype(float)
    c.loc[c["model"] == "naive", "beats"] = np.nan
    group = [*by, "model"]
    loc_mae = c.groupby([*group, "location"], observed=True)[["abs_err", "naive_err"]].mean()
    loc_rel = (loc_mae["abs_err"] / loc_mae["naive_err"]).rename("rel")
    rel = loc_rel.groupby(level=list(range(len(group)))).apply(_gmean).rename("rel_mae")
    agg: dict[str, tuple[str, str]] = {
        "n": ("abs_err", "size"),
        "mase": ("scaled_err", "mean"),
        "beats_naive": ("beats", "mean"),
    }
    for lv in levels:
        n = level_name(lv)
        agg[f"cov_{n}"] = (f"covered_{n}", "mean")
        agg[f"relwidth_{n}"] = (f"relwidth_{n}", "median")
    table = c.groupby(group, observed=True).agg(**agg)
    return table.join(rel).reset_index()


def location_mae(common: pd.DataFrame) -> pd.DataFrame:
    """MAE in counts per disease, location, model and horizon (wide by model)."""
    t = common.groupby(["disease", "location", "horizon", "model"])["abs_err"].mean()
    return t.unstack("model").reset_index()  # noqa: PD010

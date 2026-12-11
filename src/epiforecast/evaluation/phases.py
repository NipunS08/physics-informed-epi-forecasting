"""Wave-phase labels for slicing backtest scores: growth, peak, decline, low.

Labels describe the observed epidemic around each target week and are computed from the
WHOLE observed series (centred windows look ahead). They are evaluation labels only: no
forecaster ever sees them, so they cannot leak into a forecast.

Per (disease, location), on the gap-free weekly grid of ``ok`` observations:
1. ``s`` = centred moving average (``smooth_weeks``) of log1p counts;
2. ``ref`` = centred rolling maximum of ``s`` over ``reference_weeks`` (the local wave
   height), ``level = expm1(s) / expm1(ref)``;
3. **peak**: within ``peak_halfwidth`` weeks of a local maximum of ``s`` (largest within
   ±2 weeks) whose level is at least ``peak_level``;
4. otherwise **low** if ``level < low_level``;
5. otherwise **growth** if ``s`` rises over the surrounding two weeks, else **decline**.
Weeks with no smoothed value get no label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from epiforecast.evaluation.config import PhaseConfig

PHASES = ("growth", "peak", "decline", "low")


def label_series(weekly: pd.Series, cfg: PhaseConfig) -> pd.Series:
    """`weekly`: counts indexed by week_start (NaN allowed). Returns phase per week."""
    if weekly.empty:
        return pd.Series(dtype=object)
    idx = pd.date_range(weekly.index.min(), weekly.index.max(), freq="7D")
    y = np.log1p(weekly.reindex(idx).clip(lower=0))
    half = cfg.smooth_weeks // 2 + 1
    s = y.rolling(cfg.smooth_weeks, center=True, min_periods=half).mean()
    ref = s.rolling(cfg.reference_weeks, center=True, min_periods=1).max()
    level = np.expm1(s) / np.expm1(ref).where(lambda r: r > 0)
    slope = s.shift(-1) - s.shift(1)
    local_max = s.eq(s.rolling(5, center=True, min_periods=1).max()) & (level >= cfg.peak_level)
    w = cfg.peak_halfwidth
    near_peak = local_max.astype(float).rolling(2 * w + 1, center=True, min_periods=1).max() > 0
    out = pd.Series(np.where(slope > 0, "growth", "decline"), index=idx, dtype=object)
    out[level < cfg.low_level] = "low"
    out[near_peak] = "peak"
    out[s.isna() | ref.isna()] = None
    # a flat zero series (level NaN) is low
    out[(ref == 0) & s.notna()] = "low"
    return out


def label_panel(history: pd.DataFrame, cfg: PhaseConfig) -> pd.DataFrame:
    """`history`: disease, location, week_start, target (ok rows). Returns disease,
    location, target_week, phase."""
    parts = []
    for (d, loc), g in history.groupby(["disease", "location"], sort=False):
        lab = label_series(g.set_index("week_start")["target"].sort_index(), cfg)
        parts.append(
            pd.DataFrame(
                {"disease": d, "location": loc, "target_week": lab.index, "phase": lab.to_numpy()}
            )
        )
    if not parts:
        return pd.DataFrame(columns=["disease", "location", "target_week", "phase"])
    return pd.concat(parts, ignore_index=True)

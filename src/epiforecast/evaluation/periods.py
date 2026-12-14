"""Development / test boundary (rigour fix 1, docs/decisions.md "Rigour fixes").

Each disease's ``dev_end`` splits the backtest in two:

- **dev**: forecasts whose origin is before ``dev_end`` *and* whose target week ended on or
  before ``dev_end`` (week_start + 7 days <= dev_end). Settings are chosen on these only.
- **test**: forecasts whose origin is on or after ``dev_end`` (scored once).
- **boundary**: dev origins whose target week ends after ``dev_end``. Until December 2026 these
  were counted as dev, so a few target weeks (COVID: 3 weeks x 9 countries) were scored in both
  periods. They are now used for nothing.

A dev-only run also never reads any disease's data after its own ``dev_end`` (``dev_panel``):
Cross-disease models train on other diseases, and their test-period weeks used to reach the COVID
and dengue dev runs as training data.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from epiforecast.evaluation.config import BacktestConfig

_WEEK = pd.Timedelta(days=7)


def period_labels(
    origin: pd.Series, target_week: pd.Series, dev_end: date | pd.Timestamp | None
) -> np.ndarray:
    """'dev', 'test' or 'boundary' for each forecast row (all 'test' without a dev_end)."""
    if dev_end is None:
        return np.full(len(origin), "test", dtype=object)
    end = pd.Timestamp(dev_end)
    o = pd.to_datetime(origin).to_numpy()
    t = (pd.to_datetime(target_week) + _WEEK).to_numpy()
    return np.where(
        o >= end.to_datetime64(), "test", np.where(t <= end.to_datetime64(), "dev", "boundary")
    ).astype(object)


def with_period(fc: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """`fc` (with disease, origin, target_week) plus a ``period`` column."""
    out = fc.copy()
    out["period"] = "test"
    for d, g in out.groupby("disease", observed=True):
        dc = cfg.diseases.get(str(d))
        end = dc.dev_end if dc is not None else None
        out.loc[g.index, "period"] = period_labels(g["origin"], g["target_week"], end)
    return out


def first_test_origin(cfg: BacktestConfig, disease: str) -> pd.Timestamp | None:
    """The first configured origin on or after the disease's dev_end."""
    dc = cfg.diseases[disease]
    if dc.dev_end is None:
        return None
    later = [c for c in dc.origins.cutoffs() if c >= pd.Timestamp(dc.dev_end)]
    return later[0] if later else None


def dev_panel(panel: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """The rows a dev-only run may read: for each disease with a dev_end, weeks that ended on
    or before it (others dropped). Observed values of boundary targets are then missing, so
    they drop out of every dev score, and no model reads another disease's test weeks."""
    ends = {d: pd.Timestamp(dc.dev_end) for d, dc in cfg.diseases.items() if dc.dev_end}
    disease = panel["disease"].astype(str)
    end = disease.map(ends)
    keep = end.notna() & (pd.to_datetime(panel["week_start"]) + _WEEK <= end)
    return panel.loc[keep]

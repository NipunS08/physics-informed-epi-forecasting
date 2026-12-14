"""Data for the Streamlit demo (``app/streamlit_app.py``), read from the committed reports only.

The demo trains nothing. It shows what the retrospective backtest already saved:

- the 1-4 week forecasts each model made at every origin, with the split-conformal 50% and 95%
  intervals (``reports/backtest/forecasts.csv.gz``), next to what was then observed;
- the learned transmission rate beta(t) per country, either *in hindsight* (the full model trained
  at the last training origin, 5 seeds; ``reports/ablations/beta_weekly.csv.gz``) or *in real
  time* (the net of each retraining block run on the data as of each Monday, 3 seeds;
  ``reports/early_warning/beta_realtime.csv.gz``).

Everything here is plain pandas so it can be tested without Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from epiforecast import paths

REPORTS = paths.REPO_ROOT / "reports"
FORECASTS = REPORTS / "backtest/forecasts.csv.gz"
BETA_HINDSIGHT = REPORTS / "ablations/beta_weekly.csv.gz"
BETA_REALTIME = REPORTS / "early_warning/beta_realtime.csv.gz"

# models offered in the demo, in menu order, with a readable label
MODELS: dict[str, str] = {
    "neural_ode_tuned": "Neural ODE (tuned, 3 seeds)",
    "ens_node_fm": "Ensemble: neural ODE + Chronos + TimesFM",
    "chronos": "Chronos-3 (zero-shot)",
    "timesfm": "TimesFM 2.5 (zero-shot)",
    "lightgbm": "LightGBM",
    "physics": "Physics only (refitted compartment model)",
    "naive": "Naive (last value)",
}
DISEASES: dict[str, str] = {"covid": "COVID-19", "flu": "Influenza", "dengue": "Dengue"}
COUNTRIES: dict[str, str] = {
    "BRA": "Brazil",
    "CAN": "Canada",
    "CHN": "China",
    "COL": "Colombia",
    "IND": "India",
    "MEX": "Mexico",
    "PER": "Peru",
    "RUS": "Russia",
    "USA": "United States",
}
UNITS: dict[str, str] = {
    "covid": "reported cases per week",
    "flu": "laboratory-confirmed influenza per week",
    "dengue": "reported cases per week",
}
FORECAST_COLUMNS = [
    "disease",
    "location",
    "model",
    "origin",
    "horizon",
    "target_week",
    "point",
    "observed",
    "lo_50",
    "hi_50",
    "lo_95",
    "hi_95",
]


def load_forecasts(path: Path = FORECASTS, models: list[str] | None = None) -> pd.DataFrame:
    """The saved backtest forecasts of the demo's models (all diseases, countries, origins)."""
    keep = list(MODELS) if models is None else models
    fc = pd.read_csv(path, usecols=FORECAST_COLUMNS, parse_dates=["origin", "target_week"])
    return fc[fc["model"].isin(keep)].reset_index(drop=True)


def observed_series(fc: pd.DataFrame, disease: str, location: str) -> pd.Series:
    """Weekly observed counts of one series, indexed by week start, from the targets the backtest
    scored (every model and horizon carries the same observation for a target week)."""
    rows = fc[(fc["disease"] == disease) & (fc["location"] == location)]
    s: pd.Series = rows.dropna(subset=["observed"]).groupby("target_week")["observed"].first()
    return s.sort_index().rename("observed")


def origins(fc: pd.DataFrame, disease: str, location: str, model: str) -> list[pd.Timestamp]:
    """Origins at which `model` forecast this series, oldest first."""
    s = fc[(fc["disease"] == disease) & (fc["location"] == location) & (fc["model"] == model)]
    return sorted(pd.to_datetime(s["origin"].unique()))


def forecast_at(
    fc: pd.DataFrame, disease: str, location: str, model: str, origin: pd.Timestamp
) -> pd.DataFrame:
    """The 1-4 week forecast `model` made at `origin`: point, intervals (NaN before 20 past
    errors existed) and what was observed."""
    s = fc[
        (fc["disease"] == disease)
        & (fc["location"] == location)
        & (fc["model"] == model)
        & (fc["origin"] == pd.Timestamp(origin))
    ]
    cols = ["horizon", "target_week", "point", "lo_50", "hi_50", "lo_95", "hi_95", "observed"]
    return s[cols].sort_values("horizon").reset_index(drop=True)


def track_record(
    fc: pd.DataFrame, disease: str, location: str, model: str, horizon: int
) -> pd.DataFrame:
    """Every forecast of `model` at one horizon for this series (one row per target week): the
    rolling view of how the model did over the whole backtest."""
    s = fc[
        (fc["disease"] == disease)
        & (fc["location"] == location)
        & (fc["model"] == model)
        & (fc["horizon"] == horizon)
    ]
    cols = ["origin", "target_week", "point", "lo_95", "hi_95", "observed"]
    return s[cols].sort_values("target_week").reset_index(drop=True)


def relative_mae(fc: pd.DataFrame, disease: str, location: str, model: str) -> float:
    """MAE of `model` / MAE of naive on the cells both forecast and that were observed (one
    country; the report's headline averages this ratio geometrically over countries)."""
    s = fc[(fc["disease"] == disease) & (fc["location"] == location)]
    s = s[s["model"].isin([model, "naive"])].dropna(subset=["point", "observed"])
    w = s.pivot_table(
        index=["origin", "horizon"], columns="model", values="point", aggfunc="first"
    ).dropna()
    if model not in w or "naive" not in w or w.empty:
        return float("nan")
    obs = s.groupby(["origin", "horizon"])["observed"].first().reindex(w.index)
    naive = (w["naive"] - obs).abs().mean()
    return float((w[model] - obs).abs().mean() / naive) if naive > 0 else float("nan")


@dataclass(frozen=True)
class BetaSeries:
    """beta(t) of one country: one row per week (and channel), median and range over seeds."""

    frame: pd.DataFrame  # week_start, channel, median, low, high, n_seeds
    kind: str  # "hindsight" or "realtime"


def load_beta_hindsight(path: Path = BETA_HINDSIGHT) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["week_start"])


def load_beta_realtime(path: Path = BETA_REALTIME) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["week_start", "train_at"])


def beta_hindsight(betas: pd.DataFrame, disease: str, location: str) -> BetaSeries:
    """In-sample beta(t) (1/day) per channel: median, min and max over the seeds."""
    b = betas[(betas["disease"] == disease) & (betas["location"] == location)]
    g = b.groupby(["week_start", "channel"])["beta"]
    out = pd.DataFrame(
        {"median": g.median(), "low": g.min(), "high": g.max(), "n_seeds": g.size()}
    ).reset_index()
    return BetaSeries(out, "hindsight")


def beta_realtime(betas: pd.DataFrame, disease: str, location: str) -> BetaSeries:
    """beta(t) as the model reported it each week (geometric mean over channels, from the
    stored log beta); median and range over seeds. One channel, ``all``."""
    b = betas[(betas["disease"] == disease) & (betas["location"] == location)]
    g = b.groupby("week_start")["log_beta_now"]
    out = pd.DataFrame(
        {
            "median": np.exp(g.median()),
            "low": np.exp(g.min()),
            "high": np.exp(g.max()),
            "n_seeds": g.size(),
        }
    ).reset_index()
    out.insert(1, "channel", "all")
    return BetaSeries(out, "realtime")


def available(fc: pd.DataFrame) -> dict[str, list[str]]:
    """Countries with forecasts, per disease, in the demo's disease order."""
    have = fc.groupby("disease")["location"].unique()
    return {d: sorted(have[d]) for d in DISEASES if d in have.index}

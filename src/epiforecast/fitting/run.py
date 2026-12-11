"""Fit every configured (disease, location, window) and check each fit out of window.

The out-of-window check forecasts ``forecast_weeks`` past each window and compares with the
observed weeks that follow, next to a naive forecast (the window's last observed value).
It is a quick sanity check, not the Step 3 backtest (no as-of vintages, no intervals).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from epiforecast.config.loader import load_disease_config
from epiforecast.fitting.config import FittingConfig, FixedWindow, load_fitting_config
from epiforecast.fitting.fit import (
    FitResult,
    basic_reproduction_number,
    expand_windows,
    fit_window,
    forecast,
    window_data,
)
from epiforecast.fitting.problem import FitProblem

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FitJob:
    disease: str
    location: str
    window: FixedWindow


@dataclass
class FitOutcome:
    job: FitJob
    result: FitResult | None
    forecast: pd.DataFrame | None  # week_start, horizon, predicted, observed, naive
    r0: float | None
    error: str | None = None


def plan_jobs(
    cfg: FittingConfig,
    diseases: Sequence[str],
    countries: Sequence[str] | None = None,
    windows: Sequence[str] | None = None,
) -> list[FitJob]:
    jobs = []
    for d in diseases:
        if d not in cfg.diseases:
            raise KeyError(f"no fitting settings for '{d}' in fitting.yaml")
        dc = cfg.diseases[d]
        for loc in dc.countries:
            if countries and loc not in countries:
                continue
            for w in expand_windows(dc.windows, dc.rolling):
                if windows and w.name not in windows:
                    continue
                jobs.append(FitJob(d, loc, w))
    return jobs


def run_job(job: FitJob, panel: pd.DataFrame, cfg: FittingConfig) -> FitOutcome:
    """Fit one window and forecast past it. Errors are captured, not raised."""
    disease = load_disease_config(job.disease)
    dc = cfg.diseases[job.disease]
    problem = FitProblem.from_configs(disease, dc, cfg.defaults.solver)
    try:
        data = window_data(
            panel, problem, job.location, job.window.start, job.window.end, name=job.window.name
        )
        result = fit_window(
            problem,
            data,
            cfg.defaults,
            loss=dc.loss,
            n_starts=job.window.n_starts or dc.n_starts,
            start_grid=dc.start_grid,
        )
    except ValueError as exc:
        return FitOutcome(job, None, None, None, error=str(exc))
    h = cfg.defaults.forecast_weeks
    fc = forecast(problem, result, h)
    rows = panel[
        (panel["disease"] == job.disease)
        & (panel["location"] == job.location)
        & (panel["quality_flag"] == "ok")
    ].set_index("week_start")["target"]
    fc["observed"] = rows.reindex(fc["week_start"]).to_numpy(dtype=np.float64)
    finite = result.fitted["observed"].dropna()
    fc["naive"] = float(finite.iloc[-1]) if len(finite) else math.nan
    return FitOutcome(job, result, fc, basic_reproduction_number(problem, result.params))


def _run_group(args: tuple[list[FitJob], pd.DataFrame, FittingConfig]) -> list[FitOutcome]:
    jobs, panel, cfg = args
    return [run_job(j, panel, cfg) for j in jobs]


def run_fits(
    panel: pd.DataFrame,
    jobs: Sequence[FitJob],
    cfg: FittingConfig | None = None,
    *,
    workers: int = 1,
) -> list[FitOutcome]:
    """Run `jobs` (in order). With workers > 1, jobs are spread over processes, each
    receiving only its own disease/location slice of the panel."""
    cfg = cfg or load_fitting_config()
    if workers <= 1:
        return [run_job(j, panel, cfg) for j in jobs]
    slices = {
        key: grp for key, grp in panel.groupby(["disease", "location"], observed=True, sort=False)
    }
    tasks = []
    for j in jobs:
        sub = slices.get((j.disease, j.location), panel.iloc[0:0])
        tasks.append(([j], sub, cfg))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        groups = list(pool.map(_run_group, tasks))
    return [o for g in groups for o in g]


def outcomes_table(outcomes: Sequence[FitOutcome]) -> pd.DataFrame:
    """One row per fit: identifiers, free parameters, R0, fit metrics, forecast errors."""
    rows = []
    for o in outcomes:
        base = {
            "disease": o.job.disease,
            "location": o.job.location,
            "window": o.job.window.name,
            "start": o.job.window.start,
            "end": o.job.window.end,
        }
        if o.result is None:
            rows.append({**base, "error": o.error})
            continue
        r = o.result
        row = {**base, "n_ok": r.n_ok, "cost": r.cost, "success": r.success, "r0": o.r0}
        row.update({f"p_{k}": r.params[k] for k in r.free})
        row.update(r.metrics)
        if o.forecast is not None:
            f = o.forecast.dropna(subset=["observed"])
            if len(f):
                row["fc_n"] = len(f)
                row["fc_mae"] = float(np.mean(np.abs(f["predicted"] - f["observed"])))
                row["naive_mae"] = float(np.mean(np.abs(f["naive"] - f["observed"])))
        rows.append(row)
    return pd.DataFrame(rows)


def series_table(outcomes: Sequence[FitOutcome]) -> pd.DataFrame:
    """Long table of fitted and forecast weeks for plotting."""
    parts = []
    for o in outcomes:
        if o.result is None:
            continue
        f = o.result.fitted.assign(kind="fit", horizon=0)
        if o.forecast is not None:
            f = pd.concat(
                [
                    f,
                    o.forecast[["week_start", "horizon", "predicted", "observed"]].assign(
                        kind="forecast"
                    ),
                ],
                ignore_index=True,
            )
        parts.append(
            f.assign(disease=o.job.disease, location=o.job.location, window=o.job.window.name)
        )
    if not parts:
        return pd.DataFrame()
    cols = [
        "disease",
        "location",
        "window",
        "kind",
        "horizon",
        "week_start",
        "observed",
        "predicted",
    ]
    return pd.concat(parts, ignore_index=True)[cols]


def write_outputs(outcomes: Sequence[FitOutcome], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = outcomes_table(outcomes)
    tpath = out_dir / "fits.csv"
    table.to_csv(tpath, index=False, float_format="%.6g")
    spath = out_dir / "series.csv"
    series_table(outcomes).to_csv(spath, index=False, float_format="%.6g")
    return tpath, spath

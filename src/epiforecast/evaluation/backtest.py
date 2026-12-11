"""Rolling-origin backtest: at every origin, cut the data as of that Monday, forecast the
next `horizons` weeks with every configured model, and keep the point forecasts.

Leakage rules (Step 3, see docs/decisions.md):
- a forecaster only receives ``filter_as_of(history, cutoff, horizon_weeks=lag)``; the
  runner checks that no row it passes ends after the cutoff;
- observed values for the target weeks are attached afterwards, from the full panel;
- intervals and MASE scales (``intervals.py``, ``metrics.py``) use only weeks that ended
  before the origin.
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import pandas as pd

from epiforecast.config.loader import load_disease_config
from epiforecast.data.schema import filter_as_of
from epiforecast.evaluation.config import BacktestConfig
from epiforecast.evaluation.forecasters import Forecaster, Naive, Physics, SeasonalNaive
from epiforecast.fitting.config import FittingConfig
from epiforecast.fitting.problem import FitProblem

log = logging.getLogger(__name__)
_WEEK = pd.Timedelta(days=7)

FORECAST_COLUMNS = [
    "disease",
    "location",
    "model",
    "origin",
    "horizon",
    "target_week",
    "point",
    "fit_r2",
    "note",
]


class LeakageError(AssertionError):
    """A forecaster was about to receive a week that had not ended before its origin."""


@dataclass(frozen=True)
class BacktestJob:
    disease: str
    location: str
    origins: tuple[pd.Timestamp, ...]


def plan_jobs(
    cfg: BacktestConfig,
    diseases: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
    chunk: int = 13,
) -> list[BacktestJob]:
    """One job per (disease, location, block of `chunk` consecutive origins)."""
    jobs = []
    for d, dc in cfg.diseases.items():
        if diseases and d not in diseases:
            continue
        cutoffs = dc.origins.cutoffs()
        for loc in dc.countries:
            if countries and loc not in countries:
                continue
            for i in range(0, len(cutoffs), chunk):
                jobs.append(BacktestJob(d, loc, tuple(cutoffs[i : i + chunk])))
    return jobs


def make_forecasters(
    disease: str, cfg: BacktestConfig, fit_cfg: FittingConfig
) -> dict[str, Forecaster]:
    dc = cfg.diseases[disease]
    out: dict[str, Forecaster] = {}
    for m in dc.models:
        if m == "naive":
            out[m] = Naive(cfg.max_staleness_weeks, cfg.reporting_lag_weeks)
        elif m == "seasonal_naive":
            out[m] = SeasonalNaive()
        elif m == "physics":
            if disease not in fit_cfg.diseases:
                raise KeyError(f"physics model: no fitting settings for '{disease}'")
            fc = fit_cfg.diseases[disease]
            problem = FitProblem.from_configs(
                load_disease_config(disease), fc, fit_cfg.defaults.solver
            )
            out[m] = Physics(
                problem=problem,
                settings=fit_cfg.defaults,
                fit_weeks=dc.fit_weeks,
                loss=fc.loss,
                n_starts=fc.n_starts,
                start_grid=tuple(fc.start_grid.items()),
                lag_weeks=cfg.reporting_lag_weeks,
            )
    return out


def forecast_origin(
    history: pd.DataFrame,
    cutoff: pd.Timestamp,
    forecasters: dict[str, Forecaster],
    *,
    horizons: int,
    lag_weeks: int = 0,
) -> list[dict[str, object]]:
    """Point forecasts of every model at one origin, from the as-of slice of `history`
    (one disease and location; may contain weeks after the cutoff, which are cut here)."""
    asof = filter_as_of(history, cutoff, horizon_weeks=lag_weeks)
    limit = cutoff - _WEEK * lag_weeks
    if len(asof) and (pd.to_datetime(asof["week_start"]).max() + _WEEK > limit):
        raise LeakageError(f"as-of slice for {cutoff.date()} contains a week ending after it")
    targets = pd.date_range(cutoff, periods=horizons, freq="7D")
    rows: list[dict[str, object]] = []
    disease = str(history["disease"].iloc[0]) if len(history) else ""
    location = str(history["location"].iloc[0]) if len(history) else ""
    for name, f in forecasters.items():
        fc = f(asof, cutoff, targets)
        for h, (tw, p) in enumerate(zip(targets, fc.point, strict=True), start=1):
            rows.append(
                {
                    "disease": disease,
                    "location": location,
                    "model": name,
                    "origin": cutoff,
                    "horizon": h,
                    "target_week": tw,
                    "point": float(p),
                    "fit_r2": fc.fit_r2,
                    "note": fc.note,
                }
            )
    return rows


def run_job(
    job: BacktestJob, history: pd.DataFrame, cfg: BacktestConfig, fit_cfg: FittingConfig
) -> pd.DataFrame:
    forecasters = make_forecasters(job.disease, cfg, fit_cfg)
    rows: list[dict[str, object]] = []
    if history.empty:
        return pd.DataFrame(columns=FORECAST_COLUMNS)
    for cutoff in job.origins:
        rows.extend(
            forecast_origin(
                history,
                cutoff,
                forecasters,
                horizons=cfg.horizons,
                lag_weeks=cfg.reporting_lag_weeks,
            )
        )
    return pd.DataFrame(rows, columns=FORECAST_COLUMNS)


def _run(args: tuple[BacktestJob, pd.DataFrame, BacktestConfig, FittingConfig]) -> pd.DataFrame:
    return run_job(*args)


def attach_observed(forecasts: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Add the observed value of each target week (``ok`` rows; NaN otherwise)."""
    ok = panel[panel["quality_flag"] == "ok"][["disease", "location", "week_start", "target"]]
    ok = ok.rename(columns={"week_start": "target_week", "target": "observed"})
    ok = ok.astype({"disease": str, "location": str})
    out = forecasts.astype({"disease": str, "location": str}).merge(
        ok, on=["disease", "location", "target_week"], how="left"
    )
    return out


def run_backtest(
    panel: pd.DataFrame,
    cfg: BacktestConfig,
    fit_cfg: FittingConfig,
    *,
    diseases: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """Point forecasts of every configured model at every origin, with observed values.
    `progress`, if given, receives one line per finished job (e.g. ``print``)."""
    jobs = plan_jobs(cfg, diseases, countries)
    slices = {
        (str(d), str(loc)): g
        for (d, loc), g in panel.groupby(["disease", "location"], observed=True, sort=False)
    }
    empty = panel.iloc[0:0]
    tasks = [(j, slices.get((j.disease, j.location), empty), cfg, fit_cfg) for j in jobs]
    t0 = time.monotonic()
    done = 0

    def _report(job: BacktestJob) -> None:
        nonlocal done
        done += 1
        if progress is not None:
            mins = (time.monotonic() - t0) / 60
            progress(
                f"[backtest] {done}/{len(jobs)} jobs done ({job.disease} {job.location}, "
                f"{len(job.origins)} origins from {job.origins[0].date()}), {mins:.1f} min"
            )

    parts: list[pd.DataFrame] = [pd.DataFrame()] * len(tasks)
    if workers <= 1:
        for i, t in enumerate(tasks):
            parts[i] = _run(t)
            _report(t[0])
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_run, t): i for i, t in enumerate(tasks)}
            for fut in as_completed(futures):
                i = futures[fut]
                parts[i] = fut.result()
                _report(tasks[i][0])
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=[*FORECAST_COLUMNS, "observed"])
    fc = pd.concat(parts, ignore_index=True)
    fc = attach_observed(fc, panel)
    return fc.sort_values(["disease", "location", "model", "origin", "horizon"]).reset_index(
        drop=True
    )


def print_progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def ok_history(panel: pd.DataFrame) -> pd.DataFrame:
    """disease, location, week_start, target for ``ok`` rows (used by MASE and phases)."""
    ok = panel[panel["quality_flag"] == "ok"][["disease", "location", "week_start", "target"]]
    return ok.astype({"disease": str, "location": str}).assign(
        target=lambda d: d["target"].astype(np.float64)
    )

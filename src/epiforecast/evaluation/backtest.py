"""Rolling-origin backtest: at every origin, cut the data as of that Monday, forecast the
next `horizons` weeks with every configured model, and keep the point forecasts.

Leakage rules (Step 3, see docs/decisions.md):
- a forecaster only receives ``filter_as_of(history, cutoff, horizon_weeks=lag)``; the
  runner checks that no row it passes ends after the cutoff;
- observed values for the target weeks are attached afterwards, from the full panel;
- intervals and MASE scales (``intervals.py``, ``metrics.py``) use only weeks that ended
  before the origin.
- models trained on every location (Step 4, ``learned.py``) are trained on the as-of panel of
  the first origin of their block, which is no later than any origin they then forecast.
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
from epiforecast.evaluation.config import (
    LOCAL_MODELS,
    TRAINED_MODELS,
    ZERO_SHOT_MODELS,
    BacktestConfig,
)
from epiforecast.evaluation.forecasters import (
    Forecast,
    Forecaster,
    Naive,
    Physics,
    SeasonalNaive,
)
from epiforecast.evaluation.learned import (
    GlobalModel,
    LightGBMModel,
    LSTMModel,
    PatchTSTModel,
    ZeroShot,
)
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
    """Local models (naive, seasonal naive, physics) for one location and block of origins."""

    disease: str
    location: str
    origins: tuple[pd.Timestamp, ...]
    models: tuple[str, ...] | None = None  # None = every local model of the disease

    @property
    def label(self) -> str:
        return self.location


@dataclass(frozen=True)
class GlobalJob:
    """One model that sees every location (Step 4): trained at ``origins[0]`` (if it is
    trained at all), then forecasts every location at every origin of the block."""

    disease: str
    model: str
    origins: tuple[pd.Timestamp, ...]
    countries: tuple[str, ...]

    @property
    def label(self) -> str:
        return self.model


Job = BacktestJob | GlobalJob


def _blocks(cutoffs: list[pd.Timestamp], weeks: int) -> list[tuple[pd.Timestamp, ...]]:
    """Consecutive origins grouped so that each block spans less than `weeks` weeks."""
    out: list[list[pd.Timestamp]] = []
    for c in cutoffs:
        if out and c < out[-1][0] + _WEEK * weeks:
            out[-1].append(c)
        else:
            out.append([c])
    return [tuple(b) for b in out]


def plan_jobs(
    cfg: BacktestConfig,
    diseases: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
    chunk: int = 13,
    models: Sequence[str] | None = None,
) -> list[Job]:
    """Local models: one job per (disease, location, block of `chunk` consecutive origins).
    Trained models: one job per (disease, model, block of `refit_weeks`). Zero-shot models:
    one job per (disease, model). `models` restricts which models run."""
    jobs: list[Job] = []
    for d, dc in cfg.diseases.items():
        if diseases and d not in diseases:
            continue
        cutoffs = dc.origins.cutoffs()
        chosen = [m for m in dc.models if not models or m in models]
        locs = tuple(c for c in dc.countries if not countries or c in countries)
        if not locs:
            continue
        for m in chosen:
            if m in ZERO_SHOT_MODELS:
                jobs.append(GlobalJob(d, m, tuple(cutoffs), locs))
            elif m in TRAINED_MODELS:
                jobs.extend(GlobalJob(d, m, b, locs) for b in _blocks(cutoffs, dc.refit_weeks))
        local = tuple(m for m in chosen if m in LOCAL_MODELS)
        if not local:
            continue
        for loc in locs:
            for i in range(0, len(cutoffs), chunk):
                jobs.append(
                    BacktestJob(
                        d,
                        loc,
                        tuple(cutoffs[i : i + chunk]),
                        None if not models else local,
                    )
                )
    return jobs


def make_global_model(disease: str, model: str, cfg: BacktestConfig) -> GlobalModel:
    dc = cfg.diseases[disease]
    lag, stale = cfg.reporting_lag_weeks, cfg.max_staleness_weeks
    if model in ZERO_SHOT_MODELS:
        return ZeroShot(model, cfg.zero_shot, lag, stale)
    kinds = {"lightgbm": LightGBMModel, "lstm": LSTMModel, "patchtst": PatchTSTModel}
    if model not in kinds:
        raise KeyError(f"'{model}' is not a global model")
    return kinds[model](dc.context_weeks, cfg.horizons, cfg.trained, lag, stale)


def make_forecasters(
    disease: str,
    cfg: BacktestConfig,
    fit_cfg: FittingConfig,
    models: Sequence[str] | None = None,
) -> dict[str, Forecaster]:
    """The local (one location at a time) forecasters of a disease."""
    dc = cfg.diseases[disease]
    out: dict[str, Forecaster] = {}
    for m in dc.models:
        if m not in LOCAL_MODELS or (models is not None and m not in models):
            continue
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
    asof = as_of(history, cutoff, lag_weeks)
    targets = pd.date_range(cutoff, periods=horizons, freq="7D")
    rows: list[dict[str, object]] = []
    disease = str(history["disease"].iloc[0]) if len(history) else ""
    location = str(history["location"].iloc[0]) if len(history) else ""
    for name, f in forecasters.items():
        rows.extend(_rows(disease, location, name, cutoff, targets, f(asof, cutoff, targets)))
    return rows


def as_of(history: pd.DataFrame, cutoff: pd.Timestamp, lag_weeks: int = 0) -> pd.DataFrame:
    """``filter_as_of`` plus the guard: raise if a week ending after the cutoff slipped in."""
    asof = filter_as_of(history, cutoff, horizon_weeks=lag_weeks)
    limit = cutoff - _WEEK * lag_weeks
    if len(asof) and (pd.to_datetime(asof["week_start"]).max() + _WEEK > limit):
        raise LeakageError(f"as-of slice for {cutoff.date()} contains a week ending after it")
    return asof


def _rows(
    disease: str,
    location: str,
    model: str,
    cutoff: pd.Timestamp,
    targets: pd.DatetimeIndex,
    fc: Forecast,
) -> list[dict[str, object]]:
    return [
        {
            "disease": disease,
            "location": location,
            "model": model,
            "origin": cutoff,
            "horizon": h,
            "target_week": tw,
            "point": float(p),
            "fit_r2": fc.fit_r2,
            "note": fc.note,
        }
        for h, (tw, p) in enumerate(zip(targets, fc.point, strict=True), start=1)
    ]


def run_global_job(
    job: GlobalJob,
    history: pd.DataFrame,
    cfg: BacktestConfig,
    model: GlobalModel | None = None,
) -> pd.DataFrame:
    """`history`: every location of the disease (may contain weeks after the origins; each
    use goes through ``as_of``). `model` overrides the configured one (tests)."""
    model = model or make_global_model(job.disease, job.model, cfg)
    lag = cfg.reporting_lag_weeks
    train_cutoff = job.origins[0]
    predictor = model.train(as_of(history, train_cutoff, lag), train_cutoff)
    by_loc = {str(k): g for k, g in history.groupby("location", observed=True, sort=False)}
    empty = history.iloc[0:0]
    requests = []
    keys = []
    for cutoff in job.origins:
        targets = pd.date_range(cutoff, periods=cfg.horizons, freq="7D")
        for loc in job.countries:
            requests.append((as_of(by_loc.get(loc, empty), cutoff, lag), cutoff, targets))
            keys.append((loc, cutoff, targets))
    forecasts = predictor.predict(requests)
    rows: list[dict[str, object]] = []
    for (loc, cutoff, targets), fc in zip(keys, forecasts, strict=True):
        rows.extend(_rows(job.disease, loc, job.model, cutoff, targets, fc))
    return pd.DataFrame(rows, columns=FORECAST_COLUMNS)


def run_job(
    job: BacktestJob, history: pd.DataFrame, cfg: BacktestConfig, fit_cfg: FittingConfig
) -> pd.DataFrame:
    forecasters = make_forecasters(job.disease, cfg, fit_cfg, job.models)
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


def _run(args: tuple[Job, pd.DataFrame, BacktestConfig, FittingConfig]) -> pd.DataFrame:
    job, history, cfg, fit_cfg = args
    if isinstance(job, GlobalJob):
        return run_global_job(job, history, cfg)
    return run_job(job, history, cfg, fit_cfg)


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
    models: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Point forecasts of every configured model (or only `models`) at every origin, with
    observed values. `progress`, if given, receives one line per finished job."""
    jobs = plan_jobs(cfg, diseases, countries, models=models)
    # global jobs first: they are the longest, so the pool stays busy at the end
    jobs.sort(key=lambda j: 0 if isinstance(j, GlobalJob) else 1)
    slices = {
        (str(d), str(loc)): g
        for (d, loc), g in panel.groupby(["disease", "location"], observed=True, sort=False)
    }
    by_disease = {str(d): g for d, g in panel.groupby("disease", observed=True, sort=False)}
    empty = panel.iloc[0:0]

    def _history(j: Job) -> pd.DataFrame:
        if isinstance(j, GlobalJob):
            g = by_disease.get(j.disease, empty)
            return g[g["location"].astype(str).isin(j.countries)]
        return slices.get((j.disease, j.location), empty)

    tasks = [(j, _history(j), cfg, fit_cfg) for j in jobs]
    t0 = time.monotonic()
    done = 0

    def _report(job: Job) -> None:
        nonlocal done
        done += 1
        if progress is not None:
            mins = (time.monotonic() - t0) / 60
            progress(
                f"[backtest] {done}/{len(jobs)} jobs done ({job.disease} {job.label}, "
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
            try:
                for fut in as_completed(futures):
                    i = futures[fut]
                    parts[i] = fut.result()
                    _report(tasks[i][0])
            except BaseException:
                # fail fast: without this the pool would finish every queued job first
                pool.shutdown(wait=False, cancel_futures=True)
                raise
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

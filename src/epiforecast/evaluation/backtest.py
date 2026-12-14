"""Rolling-origin backtest: at every origin, cut the data as of that Monday, forecast the
next `horizons` weeks with every configured model, and keep the point forecasts.

Leakage rules (see docs/decisions.md, "Backtest"):
- a forecaster only receives ``filter_as_of(history, cutoff, horizon_weeks=lag)``; the
  runner checks that no row it passes ends after the cutoff;
- observed values for the target weeks are attached afterwards, from the full panel;
- intervals and MASE scales (``intervals.py``, ``metrics.py``) use only weeks that ended
  before the origin.
- models trained on every location (``learned.py``) are trained on the as-of panel of
  the first origin of their block, which is no later than any origin they then forecast.
- covariates (neural ODE) are joined onto the panel rows by (location, week_start) before any
  slicing, so the same as-of cut removes every covariate week that had not ended.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    """One model that sees every location (learned models): trained at ``origins[0]`` (if it is
    trained at all), then forecasts every location at every origin of the block."""

    disease: str
    model: str
    origins: tuple[pd.Timestamp, ...]
    countries: tuple[str, ...]
    # cross-disease: other diseases whose (as-of) histories the model also reads:
    # (disease, countries)
    sources: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # test-only runs: the origin the model is trained at when the block's earlier (dev) origins
    # are skipped, so each forecast is the one the full backtest makes (None: origins[0])
    train_at: pd.Timestamp | None = None

    @property
    def train_cutoff(self) -> pd.Timestamp:
        return self.origins[0] if self.train_at is None else self.train_at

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


def _from(
    blocks: list[tuple[pd.Timestamp, ...]], start: pd.Timestamp | None
) -> list[tuple[tuple[pd.Timestamp, ...], pd.Timestamp | None]]:
    """Each block cut to its origins on or after `start` (empty blocks dropped), with the
    origin it is trained at when that differs from its first remaining origin."""
    if start is None:
        return [(b, None) for b in blocks]
    out = []
    for b in blocks:
        kept = tuple(c for c in b if c >= start)
        if kept:
            out.append((kept, b[0] if kept[0] != b[0] else None))
    return out


def plan_jobs(
    cfg: BacktestConfig,
    diseases: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
    chunk: int = 13,
    models: Sequence[str] | None = None,
    origins_from: Mapping[str, pd.Timestamp] | None = None,
) -> list[Job]:
    """Local models: one job per (disease, location, block of `chunk` consecutive origins).
    Trained models: one job per (disease, model, block of `refit_weeks`). Zero-shot models:
    one job per (disease, model). `models` restricts which models run. `origins_from`
    (test-only runs) skips each disease's origins before the given date; trained models keep
    the full run's retraining blocks and training origins, so every forecast made is the one
    the full backtest makes at that origin."""
    jobs: list[Job] = []
    for d, dc in cfg.diseases.items():
        if diseases and d not in diseases:
            continue
        all_cutoffs = dc.origins.cutoffs()
        start = (origins_from or {}).get(d)
        cutoffs = [c for c in all_cutoffs if start is None or c >= start]
        if not cutoffs:
            continue
        cross = cfg.cross_models(d)
        if models:  # an ode_variant may be run without being listed in the disease's models
            chosen = [m for m in models if m in dc.models or m in dc.ode_variants or m in cross]
        else:
            chosen = list(dc.models)
        locs = tuple(c for c in dc.countries if not countries or c in countries)
        if not locs:
            continue
        for m in chosen:
            if m in cross:
                jobs.extend(_cross_jobs(cfg, d, m, all_cutoffs, locs, start))
            elif m in ZERO_SHOT_MODELS:
                jobs.append(GlobalJob(d, m, tuple(cutoffs), locs))
            elif m in TRAINED_MODELS or m in dc.ode_variants:
                m_locs = locs
                v = dc.ode_variants.get(m)
                if v is not None and v.train_countries is not None:  # ablation country subsets
                    m_locs = tuple(c for c in locs if c in v.train_countries)
                    if not m_locs:
                        continue
                jobs.extend(
                    GlobalJob(d, m, b, m_locs, train_at=t)
                    for b, t in _from(_blocks(all_cutoffs, dc.refit_weeks), start)
                )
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


def train_diseases(cfg: BacktestConfig, disease: str, model: str) -> tuple[str, ...]:
    """Diseases whose windows train cross-disease `model` for target `disease` (config order)."""
    mc = cfg.cross_disease.models[model]
    if mc.kind in ("chronos", "timesfm"):
        return ()
    if mc.train == "self":
        return (disease,)
    return tuple(d for d in cfg.diseases if mc.train == "all" or d != disease)


def _cross_jobs(
    cfg: BacktestConfig,
    disease: str,
    model: str,
    cutoffs: list[pd.Timestamp],
    locs: tuple[str, ...],
    start: pd.Timestamp | None = None,
) -> list[GlobalJob]:
    mc = cfg.cross_disease.models[model]
    if mc.kind in ("chronos", "timesfm"):
        kept = tuple(c for c in cutoffs if start is None or c >= start)
        return [GlobalJob(disease, model, kept, locs)]
    sources = tuple(
        (d, tuple(cfg.diseases[d].countries))
        for d in train_diseases(cfg, disease, model)
        if d != disease
    )
    blocks = _from(_blocks(cutoffs, cfg.diseases[disease].refit_weeks), start)
    return [GlobalJob(disease, model, b, locs, sources, train_at=t) for b, t in blocks]


def make_cross_model(
    disease: str, model: str, cfg: BacktestConfig, fit_cfg: FittingConfig | None = None
) -> GlobalModel:
    """A cross-disease model (physics_informed/cross_disease.py) for target `disease`."""
    from epiforecast.physics_informed.cross_disease import CrossDiseaseODE, TruncatedZeroShot
    from epiforecast.physics_informed.spec import ode_spec

    xd = cfg.cross_disease
    mc = xd.models[model]
    lag, stale = cfg.reporting_lag_weeks, cfg.max_staleness_weeks
    if mc.kind in ("chronos", "timesfm"):
        assert mc.few_shot is not None
        inner = ZeroShot(mc.kind, cfg.zero_shot, lag, stale)
        return TruncatedZeroShot(inner, mc.few_shot.history_weeks, lag)
    specs = {}
    for d in cfg.diseases:
        fc = fit_cfg.diseases.get(d) if fit_cfg is not None else None
        specs[d] = ode_spec(load_disease_config(d), fc.initial_state if fc else None)
    trained = cfg.trained.model_copy(
        update={"seed": cfg.trained.seed if mc.seed is None else mc.seed}
    )
    gen = None
    if mc.generation_time is not None:
        from epiforecast.physics_informed.generation import generation_weeks

        gen = generation_weeks(mc.generation_time)
    return CrossDiseaseODE(
        mc.context_weeks or xd.context_weeks,
        cfg.horizons,
        trained,
        lag,
        stale,
        target=disease,
        train_on=train_diseases(cfg, disease, model),
        specs=specs,
        kind=mc.kind,
        inputs=tuple(xd.inputs if mc.inputs is None else mc.inputs),
        use_calendar=xd.calendar if mc.calendar is None else mc.calendar,
        location_embedding=mc.location_embedding,
        disease_embedding=mc.disease_embedding,
        n_seeds=mc.n_seeds or xd.n_seeds,
        max_log_multiplier=xd.max_log_multiplier,
        few_shot=mc.few_shot,
        cache_dir=xd.cache_dir,
        generation_weeks=gen,
    )


def ode_inputs_of(disease: str, cfg: BacktestConfig, variant: str | None = None) -> tuple[str, ...]:
    """Covariate columns the neural ODE (or its tuning `variant`) reads for `disease` (see
    DiseaseBacktest.ode_inputs and ODEVariant.inputs)."""
    dc = cfg.diseases[disease]
    if variant is not None and dc.ode_variants[variant].inputs is not None:
        return tuple(dc.ode_variants[variant].inputs or ())
    if dc.ode_inputs is not None:
        return tuple(dc.ode_inputs)
    covs = load_disease_config(disease).covariates
    return tuple(c.name for c in covs if c.source != "calendar")


def make_global_model(
    disease: str,
    model: str,
    cfg: BacktestConfig,
    fit_cfg: FittingConfig | None = None,
) -> GlobalModel:
    dc = cfg.diseases[disease]
    lag, stale = cfg.reporting_lag_weeks, cfg.max_staleness_weeks
    if model in cfg.cross_disease.models:
        return make_cross_model(disease, model, cfg, fit_cfg)
    if model in ZERO_SHOT_MODELS:
        return ZeroShot(model, cfg.zero_shot, lag, stale)
    if model == "neural_ode" or model in dc.ode_variants:
        from epiforecast.physics_informed.neural_ode import NeuralODEModel, PerLocationNeuralODE
        from epiforecast.physics_informed.spec import ode_spec

        fc = fit_cfg.diseases.get(disease) if fit_cfg is not None else None
        spec = ode_spec(load_disease_config(disease), fc.initial_state if fc else None)
        if model == "neural_ode":
            return NeuralODEModel(
                dc.context_weeks,
                cfg.horizons,
                cfg.trained,
                lag,
                stale,
                spec=spec,
                inputs=ode_inputs_of(disease, cfg),
                use_calendar=dc.ode_calendar,
            )
        v = dc.ode_variants[model]
        trained = cfg.trained.model_copy(
            update={
                "neural_ode": v.training(cfg.trained.neural_ode),
                "seed": cfg.trained.seed if v.seed is None else v.seed,
            }
        )
        kwargs: dict[str, Any] = {
            "spec": spec,
            "inputs": ode_inputs_of(disease, cfg, model),
            "use_calendar": dc.ode_calendar if v.calendar is None else v.calendar,
            "location_embedding": v.location_embedding,
            "n_seeds": v.n_seeds,
            "kind": v.kind,
        }
        ctx = v.context_weeks or dc.context_weeks
        if v.per_location:
            return PerLocationNeuralODE(
                ctx,
                cfg.horizons,
                trained,
                lag,
                stale,
                min_samples=v.per_location_min_samples,
                **kwargs,
            )
        return NeuralODEModel(ctx, cfg.horizons, trained, lag, stale, **kwargs)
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
        elif m in ("pinn", "pinn_extrap"):
            from epiforecast.physics_informed.pinn import PINNForecaster
            from epiforecast.physics_informed.spec import ode_spec

            disease_cfg = load_disease_config(disease)
            seeds = fit_cfg.diseases[disease].initial_state if disease in fit_cfg.diseases else None
            out[m] = PINNForecaster(
                spec=ode_spec(disease_cfg, seeds),
                settings=cfg.pinn,
                fit_weeks=dc.fit_weeks,
                data_start=pd.Timestamp(disease_cfg.data.start),
                extrapolate=m == "pinn_extrap",
                lag_weeks=cfg.reporting_lag_weeks,
                min_ok_weeks=fit_cfg.defaults.min_ok_weeks,
                min_nonzero_weeks=fit_cfg.defaults.min_nonzero_weeks,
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
    fit_cfg: FittingConfig | None = None,
) -> pd.DataFrame:
    """`history`: every location of the disease (may contain weeks after the origins; each
    use goes through ``as_of``). `model` overrides the configured one (tests)."""
    model = model or make_global_model(job.disease, job.model, cfg, fit_cfg)
    lag = cfg.reporting_lag_weeks
    train_cutoff = job.train_cutoff
    predictor = model.train(as_of(history, train_cutoff, lag), train_cutoff)
    target = history[history["disease"].astype(str) == job.disease]  # requests: target only
    by_loc = {str(k): g for k, g in target.groupby("location", observed=True, sort=False)}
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


def job_key(job: GlobalJob, history: pd.DataFrame, cfg: BacktestConfig) -> str:
    """Hash of everything a global job's forecasts depend on that is not code: the job, the
    data it reads (every row, covariates included), the settings shared by trained models and
    the model's own settings (ablation job cache; delete the cache after changing model code)."""
    dc = cfg.diseases[job.disease]
    own: Any = None
    if job.model in dc.ode_variants:
        own = dc.ode_variants[job.model].model_dump(mode="json")
    elif job.model in cfg.cross_disease.models:
        own = cfg.cross_disease.model_dump(mode="json", exclude={"models"})
        own["model"] = cfg.cross_disease.models[job.model].model_dump(mode="json")
        if own["model"]["generation_time"] is None:  # old cross-disease/lag keys kept
            del own["model"]["generation_time"]
    parts = {
        "job": [job.disease, job.model, [str(o.date()) for o in job.origins], job.countries]
        + ([str(job.train_at.date())] if job.train_at is not None else []),
        "sources": job.sources,
        "settings": [cfg.horizons, cfg.reporting_lag_weeks, cfg.max_staleness_weeks],
        "trained": cfg.trained.model_dump(mode="json"),
        "zero_shot": cfg.zero_shot.model_dump(mode="json"),
        "disease": dc.model_dump(
            mode="json", include={"context_weeks", "refit_weeks", "ode_inputs", "ode_calendar"}
        ),
        "own": own,
        "data": int(pd.util.hash_pandas_object(history, index=False).sum() % (1 << 62)),
    }
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:24]


Task = tuple[Job, pd.DataFrame, BacktestConfig, FittingConfig, Path | None]


def _run(args: Task) -> pd.DataFrame:
    job, history, cfg, fit_cfg, cached = args
    if not isinstance(job, GlobalJob):
        return run_job(job, history, cfg, fit_cfg)
    if cached is not None and cached.is_file():
        out: pd.DataFrame = pd.read_pickle(cached)  # our own cache
        return out
    out = run_global_job(job, history, cfg, fit_cfg=fit_cfg)
    if cached is not None:  # write then rename: a killed run never leaves half a file
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(f".{os.getpid()}.tmp")
        out.to_pickle(tmp)
        tmp.replace(cached)
    return out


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
    covariates: pd.DataFrame | None = None,
    job_cache: Path | None = None,
    origins_from: Mapping[str, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Point forecasts of every configured model (or only `models`) at every origin, with
    observed values. `progress`, if given, receives one line per finished job. `covariates`
    (``covariates.parquet``) is joined onto the panel for the models that read covariates.
    `job_cache`: a folder where each global job's forecasts are saved as soon as it
    finishes and read back on a later run with the same job, data and settings, so a long run
    that is stopped resumes where it was."""
    jobs = plan_jobs(cfg, diseases, countries, models=models, origins_from=origins_from)
    if covariates is not None:
        panel = with_covariates(panel, covariates)
    # global jobs first: they are the longest, so the pool stays busy at the end; then in the
    # order of `models`, so the first models asked for finish first
    order = {m: i for i, m in enumerate(models or [])}
    jobs.sort(key=lambda j: (0, order.get(j.model, 0)) if isinstance(j, GlobalJob) else (1, 0))
    slices = {
        (str(d), str(loc)): g
        for (d, loc), g in panel.groupby(["disease", "location"], observed=True, sort=False)
    }
    by_disease = {str(d): g for d, g in panel.groupby("disease", observed=True, sort=False)}
    empty = panel.iloc[0:0]

    def _history(j: Job) -> pd.DataFrame:
        if isinstance(j, GlobalJob):
            parts = [(j.disease, j.countries), *j.sources]
            frames = []
            for d, locs in parts:
                g = by_disease.get(d, empty)
                frames.append(g[g["location"].astype(str).isin(locs)])
            return frames[0] if len(frames) == 1 else pd.concat(frames)
        return slices.get((j.disease, j.location), empty)

    tasks: list[Task] = []
    n_cached = 0
    for j in jobs:
        h = _history(j)
        cached = None
        if job_cache is not None and isinstance(j, GlobalJob):
            cached = job_cache / f"{j.disease}_{j.model}_{job_key(j, h, cfg)}.pkl"
            n_cached += cached.is_file()
        tasks.append((j, h, cfg, fit_cfg, cached))
    if job_cache is not None and progress is not None:
        progress(f"[backtest] {n_cached} of {len(jobs)} jobs already in {job_cache}")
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


def with_covariates(panel: pd.DataFrame, covariates: pd.DataFrame) -> pd.DataFrame:
    """The panel with every covariate column joined on (location, week_start); NaN where a
    week has no covariate row. Row order and panel columns are unchanged."""
    cov = covariates.astype({"location": str})
    cols = [c for c in cov.columns if c not in ("location", "week_start")]
    clash = sorted(set(cols) & set(panel.columns))
    if clash:
        raise ValueError(f"covariate columns {clash} clash with panel columns")
    out = panel.astype({"location": str}).merge(
        cov, on=["location", "week_start"], how="left", validate="many_to_one"
    )
    out.index = panel.index
    return out.astype({"location": panel["location"].dtype})


def print_progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def ok_history(panel: pd.DataFrame) -> pd.DataFrame:
    """disease, location, week_start, target for ``ok`` rows (used by MASE and phases)."""
    ok = panel[panel["quality_flag"] == "ok"][["disease", "location", "week_start", "target"]]
    return ok.astype({"disease": str, "location": str}).assign(
        target=lambda d: d["target"].astype(np.float64)
    )

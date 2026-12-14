"""Real-time beta(t) for the early-warning test (early-warning check, docs/decisions.md
"Early warning").

The ablations' beta figures are in-sample: one net per seed trained at the last origin reads every
week of history. Here beta is what the backtest's own model would have reported *at the time*.
For each disease the tuned model's seeds (``neural_ode_ab_full_s<k>``) are trained
exactly as in the backtest, at the first origin of every retraining block, on the as-of panel.
Then for every week t from that origin until the next block's (weekly, even where forecast
origins are every 4 weeks), each country's forecast window as of t (the weeks that ended
before t) goes through the net, and beta is recorded

- ``now``: in the middle of the last visible week (the model's reading of current
  transmission), and
- ``ahead``: 4 weeks later (where the model expects beta to go; for flu this uses the time of
  year of that day).

So every value at week t uses only data available at t: the weights saw data up to the block's
training origin <= t, the window only weeks before t. Dengue has two transmission channels; the
signal is their mean log beta (log of the geometric mean, which is what R depends on). Per-seed
values are cached in ``data/cache/realtime_beta`` (one file per disease, block, seed).

Run: ``python -m epiforecast.physics_informed.realtime_beta`` (``make realtime-beta``); output
``reports/early_warning/beta_realtime.csv.gz`` (disease, location, week_start = t, seed,
log_beta_now, log_beta_ahead).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast import paths
from epiforecast.data.panel import read_covariates, read_observations
from epiforecast.evaluation.backtest import _blocks, as_of, make_global_model, with_covariates
from epiforecast.evaluation.config import BacktestConfig, load_backtest_config
from epiforecast.evaluation.windows import (
    forecast_context,
    last_complete_week,
    stack_contexts,
    training_windows,
)
from epiforecast.fitting.config import load_fitting_config

CACHE = Path("data/cache/realtime_beta")
WEEK = pd.Timedelta(days=7)
AHEAD_DAYS = 3.5 + 28.0


def block_weeks(cfg: BacktestConfig, disease: str) -> list[tuple[pd.Timestamp, list[pd.Timestamp]]]:
    """(training origin, weeks it covers) for every retraining block: every Monday from the
    block's first origin up to the next block's first origin (the last block: refit_weeks)."""
    dc = cfg.diseases[disease]
    blocks = _blocks(dc.origins.cutoffs(), dc.refit_weeks)
    out = []
    for i, b in enumerate(blocks):
        end = blocks[i + 1][0] if i + 1 < len(blocks) else b[0] + WEEK * dc.refit_weeks
        out.append((b[0], list(pd.date_range(b[0], end - WEEK, freq="7D"))))
    return out


def betas_for_block(
    disease: str,
    train_at: pd.Timestamp,
    weeks: Sequence[pd.Timestamp],
    seed: int,
    cfg: BacktestConfig,
    panel: pd.DataFrame,
) -> pd.DataFrame:
    import torch

    torch.set_num_threads(1)
    np.seterr(all="ignore")
    model: Any = make_global_model(
        disease, f"neural_ode_ab_full_s{seed}", cfg, load_fitting_config()
    )
    dc = cfg.diseases[disease]
    lag = cfg.reporting_lag_weeks
    hist = panel[(panel["disease"] == disease) & panel["location"].astype(str).isin(dc.countries)]
    asof = as_of(hist, train_at, lag)
    kw = {"min_obs": cfg.trained.min_context_obs, "covariates": model.input_covariates}
    w_train = training_windows(
        asof, last_complete_week(train_at, lag), model.context_weeks, model.offsets, **kw
    )
    if len(w_train) < cfg.trained.min_train_samples:
        return pd.DataFrame()
    net, inputs = model.fit_net(w_train)
    by_loc = {str(k): g for k, g in hist.groupby("location", observed=True)}
    rows = []
    for t in weeks:
        targets = pd.date_range(t, periods=cfg.horizons, freq="7D")
        ctxs = []
        for loc in dc.countries:
            g = by_loc.get(loc)
            if g is None:
                continue
            c = forecast_context(
                as_of(g, t, lag),
                t,
                targets,
                model.context_weeks,
                lag_weeks=lag,
                max_staleness_weeks=cfg.max_staleness_weeks,
                min_obs=cfg.trained.min_context_obs,
                covariates=model.input_covariates,
            )
            if np.isfinite(c.anchor):
                ctxs.append(c)
        if not ctxs:
            continue
        w = stack_contexts(ctxs, model.context_weeks)
        with torch.no_grad():
            x = torch.as_tensor(inputs(w), dtype=torch.float64)
            days = [torch.tensor(3.5, dtype=torch.float64), torch.tensor(AHEAD_DAYS)]
            beta = net.beta_path(x, [d.to(torch.float64) for d in days]).numpy()
        lb = np.log(np.clip(beta, 1e-12, None)).mean(axis=2)  # mean log over channels
        rows.append(
            pd.DataFrame(
                {
                    "location": [c.location for c in ctxs],
                    "week_start": t,
                    "log_beta_now": lb[:, 0],
                    "log_beta_ahead": lb[:, 1],
                }
            )
        )
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "disease", disease)
    out["seed"] = seed
    out["train_at"] = train_at
    return out


Task = tuple[str, pd.Timestamp, list[pd.Timestamp], int, BacktestConfig, pd.DataFrame, Path]


def _task(args: Task) -> Path:
    disease, train_at, weeks, seed, cfg, panel, path = args
    if not path.is_file():
        out = betas_for_block(disease, train_at, weeks, seed, cfg, panel)
        tmp = path.with_suffix(".tmp")
        out.to_pickle(tmp)
        tmp.replace(path)
    return path


def compute(
    cfg: BacktestConfig,
    panel: pd.DataFrame,
    seeds: int,
    workers: int,
    diseases: Sequence[str] | None = None,
    cache: Path = CACHE,
) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    tasks: list[Task] = []
    for d in diseases or list(cfg.diseases):
        sub = panel[panel["disease"] == d]
        for train_at, weeks in block_weeks(cfg, d):
            for k in range(seeds):
                name = f"{d}_{train_at.date()}_s{k}_lag{cfg.reporting_lag_weeks}.pkl"
                tasks.append((d, train_at, weeks, k, cfg, sub, cache / name))
    todo = [t for t in tasks if not t[-1].is_file()]
    print(f"[realtime-beta] {len(tasks) - len(todo)} of {len(tasks)} jobs cached", flush=True)
    if workers <= 1:
        for t in todo:
            _task(t)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_task, t) for t in todo]
            for i, f in enumerate(as_completed(futs), 1):
                f.result()
                print(f"[realtime-beta] {i}/{len(todo)} jobs done", flush=True)
    parts: list[pd.DataFrame] = [pd.read_pickle(t[-1]) for t in tasks]
    parts = [p for p in parts if len(p)]
    out = pd.concat(parts, ignore_index=True)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--diseases", nargs="+", default=None)
    p.add_argument("--out", type=Path, default=Path("reports/early_warning"))
    args = p.parse_args(argv)
    cfg = load_backtest_config()
    panel = read_observations(paths.DATA_PROCESSED / "panel.parquet")
    panel = with_covariates(panel, read_covariates(paths.DATA_PROCESSED / "covariates.parquet"))
    betas = compute(cfg, panel, args.seeds, args.workers, args.diseases)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "beta_realtime.csv.gz"
    betas.to_csv(path, index=False, float_format="%.6g")
    print(f"wrote {path} ({len(betas)} rows)")


if __name__ == "__main__":  # pragma: no cover
    main()

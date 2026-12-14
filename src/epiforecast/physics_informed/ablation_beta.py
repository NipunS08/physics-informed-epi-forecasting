"""Ablation figures: the transmission rate beta(t) the full neural ODE learned, per country.

For each disease, the full ablation model (``neural_ode_ab_full_s<k>``, the tuned settings
with one seed) is trained exactly as in the backtest at the first origin of the last refit
block, once per seed, on every country's as-of history. Then each country's windows (one per
week of its history) go through each net, and the beta the net uses in the middle of that
window's last week is recorded. The line is the median over seeds, the band the range: the
model's reading of how transmissible the disease was each week, given the weeks up to then
(the weights themselves were trained on the history up to the training origin).

Annotations come from the data the model reads, never from hindsight labels:
- COVID: weeks with a stringency index of 60 or more shaded (strict lockdown measures); the
  first week at least 1 and 50 people per 100 had a first vaccine dose;
- flu and dengue: the country's usual season shaded, i.e. the weeks of the year whose average
  log incidence (before the training origin) is in the country's top third.

Run: ``python -m epiforecast.physics_informed.ablation_beta`` (``make ablation-beta``). Per-seed
betas are cached in ``data/cache/ablation_beta``; outputs
``reports/ablations/beta_weekly.csv.gz`` and
``reports/ablations/figures/beta_<disease>.png`` and ``beta_key.png``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast import paths
from epiforecast.data.panel import read_covariates, read_observations
from epiforecast.evaluation.backtest import _blocks, as_of, make_global_model, with_covariates
from epiforecast.evaluation.config import BacktestConfig, load_backtest_config
from epiforecast.evaluation.windows import last_complete_week, training_windows
from epiforecast.fitting.config import load_fitting_config

KEY_PICKS = (("covid", "BRA"), ("flu", "USA"), ("dengue", "BRA"))
STRICT = 60.0  # stringency index shaded at or above this
CACHE = Path("data/cache/ablation_beta")


def training_cutoff(cfg: BacktestConfig, disease: str) -> pd.Timestamp:
    dc = cfg.diseases[disease]
    return _blocks(dc.origins.cutoffs(), dc.refit_weeks)[-1][0]


def betas_for_seed(
    disease: str, seed: int, cfg: BacktestConfig, panel: pd.DataFrame
) -> pd.DataFrame:
    """week_start, location, channel, beta, seed for every window of every country."""
    import torch

    torch.set_num_threads(1)
    model: Any = make_global_model(
        disease, f"neural_ode_ab_full_s{seed}", cfg, load_fitting_config()
    )
    dc = cfg.diseases[disease]
    cutoff = training_cutoff(cfg, disease)
    hist = panel[(panel["disease"] == disease) & panel["location"].astype(str).isin(dc.countries)]
    asof = as_of(hist, cutoff, cfg.reporting_lag_weeks)
    last = last_complete_week(cutoff, cfg.reporting_lag_weeks)
    kw = {"min_obs": cfg.trained.min_context_obs, "covariates": model.input_covariates}
    w_all = training_windows(asof, last, model.context_weeks, model.offsets, **kw)
    net, inputs = model.fit_net(w_all)
    rows = []
    for loc in dc.countries:
        loc_asof = asof[asof["location"].astype(str) == loc]
        w = training_windows(loc_asof, last, model.context_weeks, (1,), **kw)
        if len(w) == 0:
            continue
        with torch.no_grad():
            x = torch.as_tensor(inputs(w), dtype=torch.float64)
            beta = net.beta_path(x, [torch.tensor(3.5, dtype=torch.float64)])[:, 0, :].numpy()
        for k, ch in enumerate(model.spec.channels):
            rows.append(
                pd.DataFrame(
                    {"week_start": w.end_week, "location": loc, "channel": ch, "beta": beta[:, k]}
                )
            )
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "disease", disease)
    out["seed"] = seed
    return out


def _task(args: tuple[str, int, BacktestConfig, pd.DataFrame, Path]) -> Path:
    disease, seed, cfg, panel, path = args
    if not path.is_file():
        np.seterr(all="ignore")
        out = betas_for_seed(disease, seed, cfg, panel)
        tmp = path.with_suffix(".tmp")
        out.to_csv(tmp, index=False)
        tmp.replace(path)
    return path


def compute(
    cfg: BacktestConfig, panel: pd.DataFrame, seeds: int, workers: int, cache: Path = CACHE
) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    tasks = [
        (d, k, cfg, panel, cache / f"{d}_s{k}_{training_cutoff(cfg, d).date()}.csv")
        for d in cfg.diseases
        for k in range(seeds)
    ]
    if workers <= 1:
        files = [_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            files = list(pool.map(_task, tasks))
    return pd.concat([pd.read_csv(f, parse_dates=["week_start"]) for f in files], ignore_index=True)


def usual_season(obs: pd.DataFrame) -> set[int]:
    """ISO weeks whose average log1p incidence (5-week circular smoothing) is in the top third."""
    by_week = np.log1p(obs["target"]).groupby(obs["week_start"].dt.isocalendar().week).mean()
    by_week = by_week.reindex(range(1, 54)).interpolate(limit_direction="both")
    vals = by_week.to_numpy()
    smooth = np.convolve(np.concatenate([vals[-2:], vals, vals[:2]]), np.ones(5) / 5, "valid")
    s = pd.Series(smooth, index=by_week.index)
    return set(s[s >= s.quantile(2 / 3)].index.astype(int))


def _shade_weeks(ax: Any, weeks: pd.Series, mask: np.ndarray, color: str, label: str) -> None:
    """Shade runs of consecutive weeks where `mask` holds (one legend entry)."""
    first = True
    start = None
    wk = list(weeks)
    for i, on in enumerate([*list(mask), False]):
        if on and start is None:
            start = wk[i]
        if not on and start is not None:
            end = wk[i - 1] + pd.Timedelta(days=7)
            ax.axvspan(start, end, color=color, alpha=0.35, lw=0, label=label if first else None)
            first = False
            start = None


def annotate(ax: Any, disease: str, loc: str, obs: pd.DataFrame, cov: pd.DataFrame) -> None:
    if disease == "covid":
        c = cov[cov["location"].astype(str) == loc].sort_values("week_start")
        c = c[
            (c["week_start"] >= obs["week_start"].min())
            & (c["week_start"] <= obs["week_start"].max())
        ]
        if "stringency_index" in c:
            mask = (c["stringency_index"] >= STRICT).to_numpy()
            _shade_weeks(ax, c["week_start"], mask, "#fdd49e", f"stringency >= {STRICT:.0f}")
        if "people_vaccinated_per_100" in c:
            vac = c.dropna(subset=["people_vaccinated_per_100"])
            for level, ls in ((1, "--"), (50, ":")):
                hit = vac[vac["people_vaccinated_per_100"] >= level]
                if len(hit):
                    ax.axvline(
                        hit["week_start"].iloc[0],
                        color="#2b8cbe",
                        ls=ls,
                        lw=1.1,
                        label=f"{level} per 100 vaccinated",
                    )
        return
    season = usual_season(obs)
    weeks = pd.Series(pd.date_range(obs["week_start"].min(), obs["week_start"].max(), freq="7D"))
    mask = weeks.dt.isocalendar().week.astype(int).isin(season).to_numpy()
    _shade_weeks(ax, weeks, mask, "#c7e9c0", "usual season (top third of weeks)")


def panel_plot(
    ax: Any,
    disease: str,
    loc: str,
    betas: pd.DataFrame,
    panel: pd.DataFrame,
    cov: pd.DataFrame,
    cutoff: pd.Timestamp,
    legend: bool,
) -> None:
    obs = panel[
        (panel["disease"] == disease)
        & (panel["location"].astype(str) == loc)
        & (panel["quality_flag"] == "ok")
        & (panel["week_start"] < cutoff)
    ]
    b = betas[(betas["disease"] == disease) & (betas["location"] == loc)]
    if obs.empty or b.empty:
        ax.set_visible(False)
        return
    annotate(ax, disease, loc, obs, cov)
    ax2 = ax.twinx()
    ax2.plot(obs["week_start"], obs["target"].clip(lower=1), color="#b0b0b0", lw=0.7)
    ax2.set_yscale("log")
    ax2.tick_params(labelsize=6, colors="#999999")
    for j, (ch, g) in enumerate(b.groupby("channel", sort=False)):
        q = g.groupby("week_start")["beta"].agg(["median", "min", "max"])
        color = "#c51b7d" if j == 0 else "#4d9221"
        ax.fill_between(q.index, q["min"], q["max"], color=color, alpha=0.2, lw=0)
        ax.plot(
            q.index, q["median"], color=color, lw=1.2, label=f"{ch} (median and range over seeds)"
        )
    import matplotlib.dates as mdates

    locator = mdates.AutoDateLocator(maxticks=8)  # type: ignore[no-untyped-call]
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))  # type: ignore[no-untyped-call]
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_title(f"{disease}, {loc}", fontsize=8, loc="left")
    ax.tick_params(labelsize=6)
    ax.grid(axis="y", color="#eeeeee", lw=0.5)
    if legend:
        ax.legend(frameon=False, fontsize=6, loc="upper left")


def plot_disease(
    disease: str,
    cfg: BacktestConfig,
    betas: pd.DataFrame,
    panel: pd.DataFrame,
    cov: pd.DataFrame,
    out: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    locs = cfg.diseases[disease].countries
    ncol = 3
    nrow = int(np.ceil(len(locs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.5 * nrow + 0.6), squeeze=False)
    cutoff = training_cutoff(cfg, disease)
    for i, loc in enumerate(locs):
        panel_plot(axes.flat[i], disease, loc, betas, panel, cov, cutoff, legend=i == 0)
    for ax in axes.flat[len(locs) :]:
        ax.set_visible(False)
    fig.suptitle(
        f"{disease}: learned beta(t) in 1/day (left axis; grey: weekly cases, log, right axis);"
        f" {betas['seed'].nunique()} seeds trained at the {cutoff.date()} origin",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_key(
    cfg: BacktestConfig,
    betas: pd.DataFrame,
    panel: pd.DataFrame,
    cov: pd.DataFrame,
    out: Path,
    picks: Sequence[tuple[str, str]] = KEY_PICKS,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.7 * len(picks)), squeeze=False)
    for ax, (d, loc) in zip(axes[:, 0], picks, strict=True):
        panel_plot(ax, d, loc, betas, panel, cov, training_cutoff(cfg, d), legend=True)
        ax.set_ylabel("beta (1/day)", fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=None, help="default: the main ablation seeds")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("reports/ablations"))
    args = p.parse_args(argv)
    cfg = load_backtest_config()
    seeds = args.seeds or cfg.ablation.seeds["main"]
    panel = read_observations(paths.DATA_PROCESSED / "panel.parquet")
    cov = read_covariates(paths.DATA_PROCESSED / "covariates.parquet")
    panel = with_covariates(panel, cov)
    betas = compute(cfg, panel, seeds, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    betas.to_csv(args.out / "beta_weekly.csv.gz", index=False, float_format="%.6g")
    for d in cfg.diseases:
        fig = args.out / "figures" / f"beta_{d}.png"
        print(f"wrote {plot_disease(d, cfg, betas, panel, cov, fig)}")
    print(f"wrote {plot_key(cfg, betas, panel, cov, args.out / 'figures' / 'beta_key.png')}")


if __name__ == "__main__":  # pragma: no cover
    np.seterr(all="ignore")
    main()

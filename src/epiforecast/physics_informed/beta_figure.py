"""Figure of the transmission rate beta(t) that trained neural ODEs assign to each week.

For each disease, every compared model (e.g. the Step 5 ``neural_ode`` and the Step 6
``neural_ode_tuned``) is trained exactly as in the backtest at one training origin (the first
origin of the last refit block), on every location's as-of history. Then, for one location,
each of its windows (one per week of its history) goes through the model and the beta the model
uses in the middle of that window's last week is recorded. The line is therefore the model's
reading of how transmissible the disease was, week by week, given what it saw up to then.

Run: ``python -m epiforecast.physics_informed.beta_figure`` (writes
``reports/backtest/figures/beta_before_after.png``).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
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

COLORS = {"neural_ode": "#1b1b1b", "neural_ode_tuned": "#e7298a"}


def weekly_beta(
    disease: str,
    model_name: str,
    cfg: BacktestConfig,
    panel: pd.DataFrame,
    location: str,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """week_start, channel, beta for every window of `location` before `cutoff`."""
    import torch

    model: Any = make_global_model(disease, model_name, cfg, load_fitting_config())
    dc = cfg.diseases[disease]
    hist = panel[(panel["disease"] == disease) & panel["location"].astype(str).isin(dc.countries)]
    asof = as_of(hist, cutoff, cfg.reporting_lag_weeks)
    last = last_complete_week(cutoff, cfg.reporting_lag_weeks)
    train_on = asof
    if hasattr(model, "min_samples"):  # per-location model: trained on the location only
        train_on = asof[asof["location"].astype(str) == location]
    w_all = training_windows(
        train_on,
        last,
        model.context_weeks,
        model.offsets,
        min_obs=cfg.trained.min_context_obs,
        covariates=model.input_covariates,
    )
    net, inputs = model.fit_net(w_all)  # seed 0 (a seed-averaged model: its first net)
    loc_asof = asof[asof["location"].astype(str) == location]
    # every window of the location, targets allowed to be missing (the latest weeks)
    w = training_windows(
        loc_asof,
        last,
        model.context_weeks,
        (1,),
        min_obs=cfg.trained.min_context_obs,
        covariates=model.input_covariates,
    )
    with torch.no_grad():
        x = torch.as_tensor(inputs(w), dtype=torch.float64)
        beta = net.beta_path(x, [torch.tensor(3.5, dtype=torch.float64)])[:, 0, :].numpy()
    spec = model.spec
    rows = []
    for k, ch in enumerate(spec.channels):
        rows.append(pd.DataFrame({"week_start": w.end_week, "channel": ch, "beta": beta[:, k]}))
    return pd.concat(rows, ignore_index=True)


def plot(
    cfg: BacktestConfig,
    panel: pd.DataFrame,
    picks: Sequence[tuple[str, str]],
    models: Sequence[str],
    out: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.6 * len(picks) + 0.4), squeeze=False)
    for ax, (d, loc) in zip(axes[:, 0], picks, strict=True):
        dc = cfg.diseases[d]
        cutoff = _blocks(dc.origins.cutoffs(), dc.refit_weeks)[-1][0]
        obs = panel[
            (panel["disease"] == d)
            & (panel["location"].astype(str) == loc)
            & (panel["quality_flag"] == "ok")
            & (panel["week_start"] < cutoff)
        ]
        ax2 = ax.twinx()
        ax2.plot(obs["week_start"], obs["target"].clip(lower=1), color="#bbbbbb", lw=0.8)
        ax2.set_yscale("log")
        ax2.set_ylabel("weekly cases (grey)", fontsize=8, color="#888888")
        ax2.tick_params(labelsize=7, colors="#888888")
        for m in models:
            if m != "neural_ode" and m not in dc.ode_variants:
                continue
            b = weekly_beta(d, m, cfg, panel, loc, cutoff)
            for j, (ch, g) in enumerate(b.groupby("channel", sort=False)):
                ax.plot(
                    g["week_start"],
                    g["beta"],
                    lw=1.3,
                    ls="-" if j == 0 else ":",
                    color=COLORS.get(m, "#377eb8"),
                    label=f"{m} ({ch})",
                )
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.set_ylabel(f"{d} {loc}\nbeta (1/day)", fontsize=9)
        ax.set_title(
            f"{d}, {loc}: models trained at the {cutoff.date()} origin", fontsize=9, loc="left"
        )
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.tick_params(labelsize=8)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--location", default="BRA")
    p.add_argument("--models", nargs="+", default=["neural_ode", "neural_ode_tuned"])
    p.add_argument(
        "--out", type=Path, default=Path("reports/backtest/figures/beta_before_after.png")
    )
    args = p.parse_args(argv)
    cfg = load_backtest_config()
    panel = read_observations(paths.DATA_PROCESSED / "panel.parquet")
    panel = with_covariates(panel, read_covariates(paths.DATA_PROCESSED / "covariates.parquet"))
    picks = [(d, args.location) for d in cfg.diseases]
    print(f"wrote {plot(cfg, panel, picks, args.models, args.out)}")


if __name__ == "__main__":  # pragma: no cover
    np.seterr(all="ignore")
    main()

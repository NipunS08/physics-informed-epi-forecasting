"""Lockdown confounding (a rigour check, docs/decisions.md "Lockdown confounding").

The ablations found the learned COVID beta(t) *higher* in strict-lockdown weeks (correlation with
the stringency index positive in six of nine countries), most likely because governments tightened
measures when transmission was already rising (reverse causation). This module asks what the data
say about the effect of stringency on transmission once that feedback is allowed for, with three
designs, each with known limits:

1. **Lagged policy with controls**: future case growth (weeks t+1 to t+3, after the reporting
   delay) on the stringency index in week t, adding country and week fixed effects (global waves
   and variants) and the recent case growth the government could see (the main confounder).
2. **Event study**: tightenings (stringency up >= 15 points within 2 weeks, none in the 8 weeks
   before) and loosenings (down >= 15); weekly case growth from 6 weeks before to 8 after,
   relative to the same weeks in the other countries. Rising growth *before* tightening is the
   reverse causation itself; the change in growth after it, beyond that pre-trend, is the
   effect estimate.
3. **IV-style**: stringency instrumented by the mean stringency of the other eight countries in
   the same week (policies spread between countries). Weak: global waves drive both, so the
   exclusion restriction is doubtful; reported as a sensitivity only.

Outcome everywhere is the model-free weekly growth of log(1 + reported cases); the real-time
beta of the early-warning analysis (``reports/early_warning/beta_realtime.csv.gz``), if present,
is used as a second outcome for design 1. Intervals: moving-block bootstrap over weeks (blocks
of 8, all countries' rows of a week together, so serial correlation and common shocks are kept).
COVID only, 2020-03 to 2022-12 (stringency index coverage).

    uv run python -m epiforecast.evaluation.lockdown
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast import paths
from epiforecast.data.panel import read_covariates, read_observations
from epiforecast.evaluation.cross_disease_results import _fmt, _table

START, END = pd.Timestamp("2020-03-02"), pd.Timestamp("2022-12-26")
OUT = paths.REPO_ROOT / "reports/lockdown"
BLOCK = 8
EVENT_JUMP = 15.0
WINDOW = range(-6, 9)


def weekly_panel(
    panel: pd.DataFrame, cov: pd.DataFrame, betas: pd.DataFrame | None
) -> pd.DataFrame:
    """COVID country-weeks with log cases, stringency (S, per 10 points), vaccination and the
    growth variables; rows with any missing value in the main variables are dropped later."""
    ok = panel[(panel["disease"] == "covid") & (panel["quality_flag"] == "ok")]
    parts = []
    for loc, g in ok.groupby("location", observed=True):
        y = g.set_index("week_start")["target"].astype(float).sort_index()
        idx = pd.date_range(START - pd.Timedelta(weeks=8), END + pd.Timedelta(weeks=8), freq="7D")
        f = pd.DataFrame(index=idx)
        f["l"] = np.log1p(y.reindex(idx).clip(lower=0))
        c = cov[cov["location"].astype(str) == str(loc)].set_index("week_start")
        f["S"] = c["stringency_index"].reindex(idx) / 10.0
        f["V"] = c["people_vaccinated_per_100"].reindex(idx).fillna(0.0) / 10.0
        lw = f["l"]
        f["g"] = lw - lw.shift(1)  # growth of week t vs t-1
        f["g_fut"] = (lw.shift(-3) - lw.shift(-1)) / 2  # weeks t+1 .. t+3
        f["g_past"] = (lw.shift(1) - lw.shift(3)) / 2  # weeks t-3 .. t-1 (visible at t)
        f["g_past2"] = (lw.shift(3) - lw.shift(5)) / 2
        f["lvl"] = lw.shift(1) - lw.shift(1).rolling(26, min_periods=4).max()
        f["dS"] = f["S"] - f["S"].shift(2)
        if betas is not None:
            bl = betas[(betas["disease"] == "covid") & (betas["location"] == str(loc))]
            bs = bl.groupby("week_start")["log_beta_now"].mean().reindex(idx)
            f["b"] = bs
            f["b_fut"] = bs.shift(-3) - bs.shift(-1)
        f["location"] = str(loc)
        parts.append(f.rename_axis("week_start").reset_index())
    out = pd.concat(parts, ignore_index=True)
    return out[(out["week_start"] >= START) & (out["week_start"] <= END)].reset_index(drop=True)


def ols(df: pd.DataFrame, y: str, x: Sequence[str], fe: Sequence[str]) -> dict[str, float]:
    """OLS coefficients of `x` with fixed effects `fe` (dummies, one level dropped)."""
    cols = [df[list(x)].to_numpy(dtype=float)]
    for f in fe:
        d = pd.get_dummies(df[f].astype(str), drop_first=True).to_numpy(dtype=float)
        cols.append(d)
    xm = np.column_stack([np.ones(len(df)), *cols])
    beta, *_ = np.linalg.lstsq(xm, df[y].to_numpy(dtype=float), rcond=None)
    return dict(zip(x, beta[1 : 1 + len(x)], strict=True))


def tsls(
    df: pd.DataFrame, y: str, endog: str, z: str, x: Sequence[str], fe: Sequence[str]
) -> tuple[float, float]:
    """2SLS coefficient of `endog` instrumented by `z` (exogenous `x` and fixed effects), and the
    first-stage F statistic of the instrument."""
    first = ols(df, endog, [z, *x], fe)
    pred = df[endog] - _resid(df, endog, [z, *x], fe)
    d2 = df.assign(_hat=pred)
    second = ols(d2, y, ["_hat", *x], fe)
    # first-stage F for one instrument: t^2 from a simple residual regression
    r_full = _resid(df, endog, [z, *x], fe)
    r_rest = _resid(df, endog, list(x), fe)
    n, k = len(df), 2 + len(x) + sum(df[f].nunique() - 1 for f in fe)
    f_stat = ((r_rest**2).sum() - (r_full**2).sum()) / ((r_full**2).sum() / (n - k))
    del first
    return float(second["_hat"]), float(f_stat)


def _resid(df: pd.DataFrame, y: str, x: Sequence[str], fe: Sequence[str]) -> pd.Series:
    cols = [df[list(x)].to_numpy(dtype=float)] if x else []
    for f in fe:
        cols.append(pd.get_dummies(df[f].astype(str), drop_first=True).to_numpy(dtype=float))
    xm = np.column_stack([np.ones(len(df)), *cols])
    yy = df[y].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(xm, yy, rcond=None)
    return pd.Series(yy - xm @ beta, index=df.index)


def week_bootstrap(
    df: pd.DataFrame, stat: Callable[[pd.DataFrame], float], draws: int, seed: int = 0
) -> tuple[float, float]:
    weeks = np.sort(df["week_start"].unique())
    pos = {w: i for i, w in enumerate(weeks)}
    wi = df["week_start"].map(pos).to_numpy()
    nb = int(np.ceil(len(weeks) / BLOCK))
    rng = np.random.default_rng(seed)
    vals = []
    for b in range(draws):
        starts = rng.integers(0, len(weeks) - BLOCK + 1, nb)
        cnt = np.bincount((starts[:, None] + np.arange(BLOCK)).ravel(), minlength=len(weeks))
        idx = np.repeat(np.arange(len(df)), cnt[wi])
        boot = df.iloc[idx].copy()
        # resampled copies of a week are different "weeks" for the week fixed effect
        boot["week_start"] = (
            boot["week_start"].astype(str)
            + "_"
            + pd.Series(
                np.concatenate([np.arange(c) for c in cnt[wi]]) if len(idx) else [],
                index=boot.index,
            ).astype(str)
        )
        try:
            vals.append(stat(boot))
        except np.linalg.LinAlgError:
            continue
        del b
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


FE = ["location", "week_start"]
CONTROLS = ["g_past", "g_past2", "lvl", "V"]
# (label, treatment column, other regressors, fixed effects, outcome transform)
SPECS: tuple[tuple[str, str, list[str], list[str], str], ...] = (
    ("level 1: correlation only (no controls)", "S", [], [], "level"),
    ("level 2: + country and week fixed effects", "S", [], FE, "level"),
    ("level 3: + recent growth, level, vaccination", "S", CONTROLS, FE, "level"),
    ("change 1: growth change on stringency change", "dS", [], [], "change"),
    ("change 2: + country and week fixed effects", "dS", [], FE, "change"),
    ("change 3: + recent growth, level, vaccination", "dS", CONTROLS, FE, "change"),
)


def _coef(b: pd.DataFrame, *, y: str, reg: list[str], fe: list[str], treat: str) -> float:
    return ols(b, y, reg, fe)[treat]


def lagged_table(df: pd.DataFrame, outcome: str, draws: int) -> list[str]:
    """Each specification on the full sample and two sensitivities fixed in advance: without
    China (zero-COVID: tiny counts, policy and testing tied together) and from June 2020 (after
    the first-wave testing ramp-up). Outcome "level": `outcome`; "change": `outcome` minus the
    recent growth (g_past) when `outcome` is case growth, or the beta change itself."""
    need = [outcome, "S", "dS", *CONTROLS]
    base = df.dropna(subset=need).copy()
    base["_chg"] = base[outcome] - base["g_past"] if outcome == "g_fut" else base[outcome]
    samples = (
        ("all", base),
        ("without CHN", base[base["location"] != "CHN"]),
        ("from 2020-06", base[base["week_start"] >= pd.Timestamp("2020-06-01")]),
    )
    rows = []
    for label, treat, x, fe, kind in SPECS:
        y = outcome if kind == "level" else "_chg"
        reg = [treat, *x]
        r = [label]
        for _, d in samples:
            coef = ols(d, y, reg, fe)[treat]
            lo, hi = week_bootstrap(d, partial(_coef, y=y, reg=reg, fe=fe, treat=treat), draws)
            r.append(f"{coef:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rows.append(r)
    n = [str(len(d)) for _, d in samples]
    rows.append(["country-weeks", *n])
    return _table(rows, ["specification (effect of +10 points)", *[s for s, _ in samples]])


def events(df: pd.DataFrame, sign: int) -> pd.DataFrame:
    """Tightening (sign +1) or loosening (-1) events: (location, week)."""
    out = []
    for loc, g in df.sort_values("week_start").groupby("location"):
        ds = g["dS"].to_numpy(dtype=float)
        weeks = g["week_start"].to_numpy()
        last: int | None = None
        for i in range(len(g)):
            if np.isfinite(ds[i]) and sign * ds[i] * 10 >= EVENT_JUMP:
                if last is None or i - last > 8:
                    out.append((loc, pd.Timestamp(weeks[i])))
                last = i
    return pd.DataFrame(out, columns=["location", "week_start"])


def event_study(
    df: pd.DataFrame, sign: int, draws: int
) -> tuple[list[str], int, tuple[float, float, float]]:
    """Mean growth relative to the other countries' same week, by week relative to the event;
    and the post-minus-pre change (weeks +1..+4 minus weeks -4..-1) with a bootstrap over
    events."""
    ev = events(df, sign)
    wide = df.pivot_table(index="week_start", columns="location", values="g", dropna=False)
    rel = wide.sub(wide.mean(axis=1), axis=0)  # growth vs the 9-country mean that week
    paths_ = []
    for _, e in ev.iterrows():
        t = int(wide.index.searchsorted(e["week_start"]))
        p = [rel[e["location"]].iloc[t + k] if 0 <= t + k < len(rel) else np.nan for k in WINDOW]
        paths_.append(p)
    m = np.asarray(paths_, dtype=float)
    ks = list(WINDOW)
    pre = [ks.index(k) for k in range(-4, 0)]
    post = [ks.index(k) for k in range(1, 5)]
    diff = np.nanmean(m[:, post], axis=1) - np.nanmean(m[:, pre], axis=1)
    rng = np.random.default_rng(0)
    boots = [np.nanmean(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(draws)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    rows = [[f"{k:+d}", _fmt(float(np.nanmean(m[:, i])), 3)] for i, k in enumerate(ks)]
    return (
        _table(rows, ["weeks from event", "growth vs other countries"]),
        len(m),
        (float(np.nanmean(diff)), float(lo), float(hi)),
    )


def learned_effect_seed(seed: int, panel: pd.DataFrame) -> pd.DataFrame:
    """The network's own reading: the full ablation COVID model (seed `seed`, trained at the last
    retraining origin as for the beta figures), and for every country-week window the change in
    log beta (middle of the window's last week) when the stringency input of every week of the
    window is raised by 10 points, everything else fixed."""
    import torch

    from epiforecast.evaluation.backtest import as_of, make_global_model
    from epiforecast.evaluation.config import load_backtest_config
    from epiforecast.evaluation.windows import last_complete_week, training_windows
    from epiforecast.fitting.config import load_fitting_config
    from epiforecast.physics_informed.ablation_beta import training_cutoff

    torch.set_num_threads(1)
    cfg = load_backtest_config()
    model: Any = make_global_model(
        "covid", f"neural_ode_ab_full_s{seed}", cfg, load_fitting_config()
    )
    dc = cfg.diseases["covid"]
    cutoff = training_cutoff(cfg, "covid")
    hist = panel[(panel["disease"] == "covid") & panel["location"].astype(str).isin(dc.countries)]
    asof = as_of(hist, cutoff)
    last = last_complete_week(cutoff)
    kw = {"min_obs": cfg.trained.min_context_obs, "covariates": model.input_covariates}
    net, inputs = model.fit_net(
        training_windows(asof, last, model.context_weeks, model.offsets, **kw)
    )
    j = list(model.input_covariates).index("stringency_index")
    rows = []
    for loc in dc.countries:
        w = training_windows(
            asof[asof["location"].astype(str) == loc], last, model.context_weeks, (1,), **kw
        )
        if len(w) == 0 or w.z is None:
            continue
        betas = []
        for shift in (0.0, 10.0):
            z = w.z.copy()
            z[:, :, j] = z[:, :, j] + shift
            ww = replace(w, z=z)
            with torch.no_grad():
                x = torch.as_tensor(inputs(ww), dtype=torch.float64)
                b = net.beta_path(x, [torch.tensor(3.5, dtype=torch.float64)])[:, 0, 0].numpy()
            betas.append(np.log(b))
        rows.append(
            pd.DataFrame(
                {
                    "location": loc,
                    "week_start": w.end_week,
                    "dlogbeta": betas[1] - betas[0],
                    "seed": seed,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def learned_effect(panel: pd.DataFrame, seeds: int = 3) -> pd.DataFrame:
    cache = paths.REPO_ROOT / "data/cache/lockdown"
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for k in range(seeds):
        f = cache / f"learned_effect_s{k}.csv"
        if not f.is_file():
            learned_effect_seed(k, panel).to_csv(f, index=False)
        parts.append(pd.read_csv(f, parse_dates=["week_start"]))
    return pd.concat(parts, ignore_index=True)


def learned_table(eff: pd.DataFrame) -> list[str]:
    e = eff[(eff["week_start"] >= START) & (eff["week_start"] <= END)]
    rows = []
    for key, g in [("all", e), *((str(y), g) for y, g in e.groupby(e["week_start"].dt.year))]:
        per_seed = g.groupby("seed")["dlogbeta"].mean()
        rows.append(
            [
                key,
                f"{g['dlogbeta'].mean():+.4f}",
                f"{per_seed.min():+.4f} to {per_seed.max():+.4f}",
                f"{(g.groupby(['location', 'week_start'])['dlogbeta'].mean() < 0).mean():.2f}",
            ]
        )
    return _table(
        rows,
        [
            "period",
            "mean change in log beta per +10 points",
            "range over seeds",
            "share of country-weeks lower",
        ],
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--no-model", action="store_true", help="skip the network's learned effect")
    args = ap.parse_args(argv)
    panel = read_observations(paths.DATA_PROCESSED / "panel.parquet")
    cov = read_covariates(paths.DATA_PROCESSED / "covariates.parquet")
    bpath = paths.REPO_ROOT / "reports/early_warning/beta_realtime.csv.gz"
    betas = pd.read_csv(bpath, parse_dates=["week_start"]) if bpath.is_file() else None
    df = weekly_panel(panel, cov, betas)
    lines = ["# Lockdown confounding: what is the effect of stringency on transmission?", ""]
    lines += ["## 1. Lagged policy: case growth in weeks t+1..t+3 on stringency in week t", ""]
    lines += [*lagged_table(df, "g_fut", args.draws), ""]
    if betas is not None and df["b_fut"].notna().any():
        lines += ["Same, with the change of real-time beta over weeks t+1..t+3 as the outcome:", ""]
        lines += [*lagged_table(df, "b_fut", args.draws), ""]
    lines += ["## 2. Event study (weekly case growth vs the other countries)", ""]
    for sign, name in ((1, "tightening"), (-1, "loosening")):
        tab, n, (d, lo, hi) = event_study(df, sign, args.draws)
        lines += [
            f"**{name}** ({n} events); growth change, weeks +1..+4 minus -4..-1: "
            f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]",
            "",
            *tab,
            "",
        ]
    iv = df.dropna(subset=["g_fut", "S", "g_past", "g_past2", "lvl", "V"]).copy()
    iv["Z"] = iv.groupby("week_start")["S"].transform(lambda s: (s.sum() - s) / (len(s) - 1))
    coef, f_stat = tsls(iv, "g_fut", "S", "Z", ["g_past", "g_past2", "lvl", "V"], ["location"])
    lines += ["## 3. IV-style (instrument: other countries' mean stringency that week)", ""]
    lines += [
        f"2SLS effect of +10 points: {coef:+.4f}; first-stage F = {f_stat:.1f} "
        "(country fixed effects, recent growth and vaccination; no week effects, since the "
        "instrument is mostly a common shock).",
        "",
    ]
    if not args.no_model:
        from epiforecast.evaluation.backtest import with_covariates

        with_cov = with_covariates(panel, cov)
        eff = learned_effect(with_cov)
        lines += ["## 4. What the network learned (partial effect of the stringency input)", ""]
        lines += [*learned_table(eff), ""]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "RESULTS.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

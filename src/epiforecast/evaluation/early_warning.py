"""Early-warning test (a rigour check, docs/decisions.md "Early warning"): does the learned
beta(t), read in real time, warn of epidemic peaks and upturns earlier or better than simple
case-trend signals?

Inputs: ``reports/early_warning/beta_realtime.csv.gz`` (``physics_informed.realtime_beta``:
beta as the backtest's model reported it at each week, mean over 3 seeds) and the observed
weekly counts. Everything below was fixed before looking at any result.

**Events** (from the observed series with hindsight; labels only). ``s`` is the centred
3-week mean of log(1 + cases), as in the wave phases.
- *peak* at week p: s(p) is the largest within 2 weeks either side, s falls by at least
  log 1.5 within the 8 weeks after p and rose by at least log 1.5 within the 8 weeks before,
  and the smoothed count at p is at least 10.
- *upturn* at week u: s(u) is the smallest within 2 weeks either side and s rises by at least
  log 2 within the 8 weeks after u.

**Questions**, at every week t and country (the forecaster's position at origin t):
- peak: cases have been rising (2-week growth > 0); does a peak fall in weeks t .. t+H-1?
- upturn: cases have not been rising (2-week growth <= 0); does an upturn fall in t .. t+H-1?
H = 4 weeks (main) and 8 (secondary).

**Signals** (only weeks that ended before t): case trend = 1-, 2- and 4-week log growth, the
change of 2-week growth over 2 weeks (acceleration) and the level relative to the trailing
52-week maximum; beta = log beta now, its 2- and 4-week change, and the model's expected change
of log beta over the next 4 weeks.

**Out of sample**: a ridge logistic regression per disease and question, refitted every 13
weeks on the weeks whose labels were already known (t' + H + 12 weeks <= t), predicts week t.
Models: case trend only, beta only, both, and as the control for beta carrying the season,
case trend + season/weather (week of year, temperature, humidity, rainfall: what the network
reads) with and without beta. Scored on test weeks (t on or after dev_end) once at
least 10 events were in the training data: AUC, Brier skill vs the training base rate, and the
AUC gain of adding beta with a moving-block bootstrap interval (blocks of 8 weeks). Lead time:
for each test peak, the first week in the 8 before it at which the model's probability exceeds
the training-set 80th percentile of non-events' probabilities (a 20% false-alarm rate).

    uv run python -m epiforecast.evaluation.early_warning
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from epiforecast import paths
from epiforecast.data.panel import read_observations
from epiforecast.evaluation.config import BacktestConfig, load_backtest_config
from epiforecast.evaluation.cross_disease_results import _fmt, _table

WEEK = pd.Timedelta(days=7)
CASE = ["g1", "g2", "g4", "acc", "lvl"]
BETA = ["b_now", "db2", "db4", "b_fwd"]
# the season and weather the network itself reads (week of year of t, weather of the last
# complete week): the control for "beta only helps because it carries the season"
SEASON = ["woy_sin", "woy_cos", "temp", "hum", "rain"]
MODELS = {
    "case trend": CASE,
    "beta": BETA,
    "case trend + beta": CASE + BETA,
    "case trend + season/weather": CASE + SEASON,
    "case trend + season/weather + beta": CASE + SEASON + BETA,
}
GAINS = (
    ("beta added to case trend", "case trend", "case trend + beta"),
    (
        "beta added to case trend + season/weather",
        "case trend + season/weather",
        "case trend + season/weather + beta",
    ),
)
LABEL_DELAY = 12  # weeks after t + H until the label of week t is known
REFIT = 13
MIN_EVENTS = 10
BLOCK = 8
OUT = paths.REPO_ROOT / "reports/early_warning"


# ---------------------------------------------------------------- events


def smooth(logs: pd.Series) -> pd.Series:
    return logs.rolling(3, center=True, min_periods=2).mean()


def events(y: pd.Series) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Peak and upturn weeks of one weekly count series (index week_start, regular)."""
    s = smooth(np.log1p(y.clip(lower=0)))
    v = s.to_numpy()
    n = len(v)
    peaks, ups = [], []
    for i in range(n):
        if not np.isfinite(v[i]):
            continue
        near = v[max(0, i - 2) : i + 3]
        after = v[i + 1 : i + 9]
        before = v[max(0, i - 8) : i]
        if len(after) < 8 or not np.isfinite(after).any():
            continue
        if (
            v[i] >= np.nanmax(near)
            and len(before)
            and v[i] - np.nanmin(after) >= np.log(1.5)
            and v[i] - np.nanmin(before) >= np.log(1.5)
            and np.expm1(v[i]) >= 10
        ):
            peaks.append(s.index[i])
        if v[i] <= np.nanmin(near) and np.nanmax(after) - v[i] >= np.log(2.0):
            ups.append(s.index[i])
    return pd.DatetimeIndex(peaks), pd.DatetimeIndex(ups)


# ---------------------------------------------------------------- features


def features(y: pd.Series, beta: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """One row per week t (index): signals from weeks before t. `y`: weekly counts (regular
    index); `beta`: log_beta_now / log_beta_ahead indexed by t; `cov`: the location's weekly
    covariates indexed by week_start."""
    logs = np.log1p(y.clip(lower=0))
    lag = {k: logs.shift(k) for k in range(1, 6)}  # value of the week k weeks before t
    f = pd.DataFrame(index=y.index)
    f["g1"] = lag[1] - lag[2]
    f["g2"] = (lag[1] - lag[3]) / 2
    f["g4"] = (lag[1] - lag[5]) / 4
    f["acc"] = f["g2"] - (lag[3] - lag[5]) / 2
    f["lvl"] = lag[1] - lag[1].rolling(52, min_periods=8).max()
    b = beta.reindex(y.index)
    f["b_now"] = b["log_beta_now"]
    f["db2"] = b["log_beta_now"] - b["log_beta_now"].shift(2)
    f["db4"] = b["log_beta_now"] - b["log_beta_now"].shift(4)
    f["b_fwd"] = b["log_beta_ahead"] - b["log_beta_now"]
    c = cov.reindex(y.index)
    f["woy_sin"], f["woy_cos"] = c["woy_sin"], c["woy_cos"]  # calendar of week t: known
    f["temp"] = c["temperature_c"].shift(1)
    f["hum"] = c["specific_humidity_gkg"].shift(1)
    f["rain"] = c["rainfall_mm"].shift(1)
    return f


def build(
    panel: pd.DataFrame,
    betas: pd.DataFrame,
    covs: pd.DataFrame,
    cfg: BacktestConfig,
    horizon: int,
) -> pd.DataFrame:
    """Feature rows with both labels, every disease and country with real-time beta."""
    ok = panel[panel["quality_flag"] == "ok"]
    b = (
        betas.groupby(["disease", "location", "week_start"])[["log_beta_now", "log_beta_ahead"]]
        .mean()
        .reset_index()
    )
    parts = []
    for (d, loc), g in b.groupby(["disease", "location"]):
        obs = ok[(ok["disease"] == d) & (ok["location"].astype(str) == loc)]
        if obs.empty:
            continue
        ys = obs.set_index("week_start")["target"].astype(float).sort_index()
        idx = pd.date_range(ys.index.min(), ys.index.max(), freq="7D")
        y = ys.reindex(idx)
        cov = covs[covs["location"].astype(str) == loc].set_index("week_start")
        f = features(y, g.set_index("week_start"), cov)
        peaks, ups = events(y)
        t = pd.DatetimeIndex(f.index)
        tv = t.to_numpy()
        for name, ev in (("peak", peaks), ("upturn", ups)):
            hit = np.zeros(len(t), dtype=bool)
            for e in ev:
                ee = np.datetime64(e, "ns")
                hit |= (tv <= ee) & (ee < tv + np.timedelta64(7 * horizon, "D"))
            f[f"y_{name}"] = hit
            # weeks to the next event (lead-time analysis)
            nxt = np.full(len(t), np.nan)
            for e in sorted(ev, reverse=True):
                ee = np.datetime64(e, "ns")
                ahead = (ee >= tv) & (ee < tv + np.timedelta64(56, "D"))
                nxt[ahead] = (ee - tv[ahead]) / np.timedelta64(7, "D")
            f[f"next_{name}"] = nxt
        f["peak_week"] = t.isin(peaks)
        f["disease"] = str(d)
        f["location"] = str(loc)
        f["labels_until"] = y.index.max()
        parts.append(f.rename_axis("week_start").reset_index())
    out = pd.concat(parts, ignore_index=True)
    # a label needs the series to continue 10 weeks past t + H
    known = out["week_start"] + WEEK * (horizon + 10) <= out["labels_until"]
    return out[known & out[CASE + BETA + SEASON].notna().all(axis=1)].reset_index(drop=True)


# ---------------------------------------------------------------- models


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0) -> np.ndarray:
    """Ridge logistic regression by Newton steps; returns [intercept, weights] for
    standardized columns (standardization folded into the returned function by caller)."""
    xb = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(xb.shape[1])
    pen = np.full(xb.shape[1], l2)
    pen[0] = 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(xb @ w, -30, 30)))
        grad = xb.T @ (p - y) + pen * w
        h = (xb * (p * (1 - p))[:, None]).T @ xb + np.diag(pen + 1e-9)
        step = np.linalg.solve(h, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def auc(score: np.ndarray, y: np.ndarray) -> float:
    pos = y.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def predict_rolling(
    rows: pd.DataFrame, cols: Sequence[str], target: str, start: pd.Timestamp, horizon: int
) -> pd.DataFrame:
    """Out-of-sample probabilities for rows with week_start >= start: refitted every REFIT
    weeks on rows whose labels were known by then. Adds p and the alarm threshold."""
    weeks = sorted(rows.loc[rows["week_start"] >= start, "week_start"].unique())
    out = []
    i = 0
    while i < len(weeks):
        t0 = pd.Timestamp(weeks[i])
        chunk = [w for w in weeks[i:] if pd.Timestamp(w) < t0 + WEEK * REFIT]
        i += len(chunk)
        train = rows[rows["week_start"] + WEEK * (horizon + LABEL_DELAY) <= t0]
        if train[target].sum() < MIN_EVENTS or (~train[target]).sum() < MIN_EVENTS:
            continue
        x = train[list(cols)].to_numpy(dtype=float)
        mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-9
        w = fit_logistic((x - mu) / sd, train[target].to_numpy(dtype=float))
        test = rows[rows["week_start"].isin(chunk)].copy()

        def prob(
            df: pd.DataFrame, mu: np.ndarray = mu, sd: np.ndarray = sd, w: np.ndarray = w
        ) -> np.ndarray:
            z = (df[list(cols)].to_numpy(dtype=float) - mu) / sd
            return np.asarray(1 / (1 + np.exp(-(w[0] + z @ w[1:]))))

        test["p"] = prob(test)
        test["base"] = float(train[target].mean())
        neg = prob(train[~train[target]])
        test["thr"] = float(np.quantile(neg, 0.8))
        out.append(test)
    return (
        pd.concat(out, ignore_index=True) if out else rows.iloc[0:0].assign(p=[], base=[], thr=[])
    )


def brier_skill(p: np.ndarray, base: np.ndarray, y: np.ndarray) -> float:
    return float(1 - np.mean((p - y) ** 2) / np.mean((base - y) ** 2))


def block_bootstrap_gain(
    a: pd.DataFrame, b: pd.DataFrame, target: str, draws: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """AUC(b) - AUC(a) on the same rows, 95% interval resampling blocks of BLOCK weeks."""
    j = a[["week_start", "location", target, "p"]].merge(
        b[["week_start", "location", "p"]], on=["week_start", "location"], suffixes=("_a", "_b")
    )
    point = auc(j["p_b"].to_numpy(), j[target].to_numpy()) - auc(
        j["p_a"].to_numpy(), j[target].to_numpy()
    )
    weeks = np.sort(j["week_start"].unique())
    nb = int(np.ceil(len(weeks) / BLOCK))
    pos = {w: i for i, w in enumerate(weeks)}
    wi = j["week_start"].map(pos).to_numpy()
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(draws):
        starts = rng.integers(0, max(1, len(weeks) - BLOCK + 1), nb)
        cnt = np.bincount((starts[:, None] + np.arange(BLOCK)).ravel(), minlength=len(weeks))
        reps = cnt[wi]
        idx = np.repeat(np.arange(len(j)), reps)
        yy = j[target].to_numpy()[idx]
        gains.append(auc(j["p_b"].to_numpy()[idx], yy) - auc(j["p_a"].to_numpy()[idx], yy))
    lo, hi = np.nanpercentile(gains, [2.5, 97.5])
    return point, float(lo), float(hi)


def lead_times(pred: pd.DataFrame, rows: pd.DataFrame) -> tuple[float, float, int]:
    """For each peak week in the test rows: (share warned 1+ weeks ahead, median lead in weeks
    among those, number of peaks)."""
    peaks = rows[rows["peak_week"] & rows["week_start"].isin(pred["week_start"])]
    leads = []
    for _, pk in peaks.iterrows():
        win = pred[
            (pred["location"] == pk["location"])
            & (pred["week_start"] < pk["week_start"])
            & (pred["week_start"] >= pk["week_start"] - WEEK * 8)
        ]
        alarm = win[win["p"] >= win["thr"]]
        leads.append(((pk["week_start"] - alarm["week_start"].min()) / WEEK) if len(alarm) else 0)
    if not leads:
        return np.nan, np.nan, 0
    arr = np.asarray(leads, dtype=float)
    warned = arr[arr > 0]
    return float((arr > 0).mean()), float(np.median(warned)) if len(warned) else np.nan, len(arr)


def beta_peak_lag(rows: pd.DataFrame, cfg: BacktestConfig) -> list[str]:
    """Real-time version of the ablations' flu observation: for each test-period peak, weeks between
    the highest real-time beta in the 16 weeks before it and the peak."""
    out = []
    for d in rows["disease"].unique():
        end = pd.Timestamp(cfg.diseases[d].dev_end)
        r = rows[rows["disease"] == d]
        lags = []
        for _, pk in r[r["peak_week"] & (r["week_start"] >= end)].iterrows():
            win = r[
                (r["location"] == pk["location"])
                & (r["week_start"] <= pk["week_start"])
                & (r["week_start"] > pk["week_start"] - WEEK * 16)
            ]
            if len(win) >= 12:
                top = win.loc[win["b_now"].idxmax(), "week_start"]
                lags.append((pk["week_start"] - top) / WEEK)
        if lags:
            a = np.asarray(lags)
            out.append(
                [
                    d,
                    str(len(a)),
                    f"{np.median(a):.0f}",
                    f"{np.percentile(a, 25):.0f} to {np.percentile(a, 75):.0f}",
                    f"{(a >= 2).mean():.2f}",
                ]
            )
    return _table(
        out, ["disease", "peaks", "median weeks beta peak leads", "IQR", "share >= 2 weeks"]
    )


def analyse(rows_all: pd.DataFrame, cfg: BacktestConfig, horizon: int, draws: int) -> list[str]:
    lines = []
    for question, cond in (("peak", rows_all["g2"] > 0), ("upturn", rows_all["g2"] <= 0)):
        target = f"y_{question}"
        tab, gains, leads = [], [], []
        for d in ("covid", "flu", "dengue"):
            rows = rows_all[(rows_all["disease"] == d) & cond]
            if rows.empty:
                continue
            dev_end = cfg.diseases[d].dev_end
            assert dev_end is not None
            start = pd.Timestamp(dev_end)
            preds = {
                m: predict_rolling(rows, cols, target, start, horizon) for m, cols in MODELS.items()
            }
            common = None
            for p in preds.values():
                k = set(zip(p["week_start"], p["location"], strict=True))
                common = k if common is None else common & k
            for m, p in preds.items():
                keep = [
                    (w, loc) in (common or set())
                    for w, loc in zip(p["week_start"], p["location"], strict=True)
                ]
                preds[m] = p[keep]
            any_p = next(iter(preds.values()))
            n, ev = len(any_p), int(any_p[target].sum())
            for m, p in preds.items():
                yv = p[target].to_numpy(dtype=float)
                tab.append(
                    [
                        d,
                        m,
                        _fmt(auc(p["p"].to_numpy(), yv)),
                        _fmt(brier_skill(p["p"].to_numpy(), p["base"].to_numpy(), yv)),
                        str(n),
                        str(ev),
                    ]
                )
            gains.append(
                [
                    d,
                    *(
                        "{:+.3f} [{:+.3f}, {:+.3f}]".format(
                            *block_bootstrap_gain(preds[a], preds[b], target, draws)
                        )
                        for _, a, b in GAINS
                    ),
                ]
            )
            if question == "peak":
                for m in MODELS:
                    if m == "beta":
                        continue
                    share, med, npk = lead_times(preds[m], rows_all[rows_all["disease"] == d])
                    leads.append([d, m, _fmt(share, 2), _fmt(med, 1), str(npk)])
            # single signals (no fitting): sign chosen a priori
            for name, col, sign in (
                (
                    ("deceleration (-acc)", "acc", -1),
                    ("beta falling (-db2)", "db2", -1),
                    ("beta expected to fall (-b_fwd)", "b_fwd", -1),
                )
                if question == "peak"
                else (
                    ("acceleration (acc)", "acc", 1),
                    ("beta rising (db2)", "db2", 1),
                    ("beta expected to rise (b_fwd)", "b_fwd", 1),
                )
            ):
                yv = any_p[target].to_numpy(dtype=float)
                tab.append(
                    [
                        d,
                        f"single signal: {name}",
                        _fmt(auc(sign * any_p[col].to_numpy(), yv)),
                        "-",
                        str(n),
                        str(ev),
                    ]
                )
        what = "a peak" if question == "peak" else "an upturn"
        lines += [f"### Will {what} come within {horizon} weeks? (test weeks)", ""]
        lines += [
            *_table(tab, ["disease", "model", "AUC", "Brier skill", "weeks x countries", "events"]),
            "",
        ]
        lines += ["AUC gain from adding beta (95% block-bootstrap interval):", ""]
        lines += [*_table(gains, ["disease", *(g[0] for g in GAINS)]), ""]
        if leads:
            lines += ["Warning before each test-period peak (20% false-alarm threshold):", ""]
            lines += [
                *_table(
                    leads,
                    [
                        "disease",
                        "model",
                        "share of peaks warned 1+ weeks ahead",
                        "median lead (weeks)",
                        "peaks",
                    ],
                ),
                "",
            ]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--betas", type=Path, default=OUT / "beta_realtime.csv.gz")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args(argv)
    cfg = load_backtest_config()
    panel = read_observations(paths.DATA_PROCESSED / "panel.parquet")
    betas = pd.read_csv(args.betas, parse_dates=["week_start"])
    covs = pd.read_parquet(paths.DATA_PROCESSED / "covariates.parquet")
    lines = ["# Early warning: does real-time beta(t) warn of peaks and upturns?", ""]
    for horizon in (4, 8):
        rows = build(panel, betas, covs, cfg, horizon)
        if horizon == 4:
            lines += ["## Real-time beta peak before each test-period case peak", ""]
            lines += [*beta_peak_lag(rows, cfg), ""]
        lines += [f"## Horizon {horizon} weeks", ""]
        lines += analyse(rows, cfg, horizon, args.draws)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "RESULTS.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

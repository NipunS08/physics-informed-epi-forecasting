"""Cross-disease tables: cross-disease transfer results from the saved, scored forecasts.

Reads ``reports/cross_disease/forecasts.csv.gz`` (the cross-disease models and naive, from
``make cross-disease``) and
adds reference models from ``reports/backtest/forecasts.csv.gz`` (the tuned neural ODE
and the foundation models), then scores every comparison on its own common set: the cells where
every model in the comparison has a forecast. Relative MAE is the backtest's (geometric mean over
locations of MAE / naive MAE); ratios get block-bootstrap 95% intervals (origins resampled in
consecutive blocks, so serial correlation is kept). Writes ``reports/cross_disease/RESULTS.md``.

    uv run python -m epiforecast.evaluation.cross_disease_results
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from epiforecast import paths
from epiforecast.evaluation.config import BacktestConfig, load_backtest_config
from epiforecast.evaluation.periods import period_labels

KEYS = ["disease", "location", "origin", "horizon"]
REFERENCE_MODELS = ("neural_ode_tuned", "chronos", "timesfm", "lightgbm")
BLOCK_ORIGINS = {"covid": 8, "flu": 3, "dengue": 3}  # ~2 months (weekly) / ~3 months (4-weekly)


def load(
    forecasts: Path, backtest: Path, references: Sequence[str] = REFERENCE_MODELS
) -> pd.DataFrame:
    cols = [*KEYS, "model", "abs_err", "observed", "phase", "target_week"]
    a = pd.read_csv(forecasts, parse_dates=["origin", "target_week"], usecols=cols)
    out = [a]
    if backtest.is_file():
        b = pd.read_csv(backtest, parse_dates=["origin", "target_week"], usecols=cols)
        b = b[b["model"].isin(references) & b["disease"].isin(a["disease"].unique())]
        out.append(b)
    fc = pd.concat(out, ignore_index=True)
    return fc[fc["abs_err"].notna()]


def common(fc: pd.DataFrame, disease: str, models: Sequence[str]) -> pd.DataFrame:
    """Rows of `models` (and naive) on the cells of `disease` where all of them have an error."""
    want = list(dict.fromkeys(["naive", *models]))
    sub = fc[(fc["disease"] == disease) & fc["model"].isin(want)]
    n = sub.groupby(KEYS)["model"].nunique()
    cells = n[n == len(want)].index
    return sub.set_index(KEYS).loc[lambda d: d.index.isin(cells)].reset_index()


def _wide(c: pd.DataFrame) -> pd.DataFrame:
    return c.pivot_table(index=KEYS, columns="model", values="abs_err")


def rel_mae(w: pd.DataFrame, model: str) -> float:
    """Geometric mean over locations of MAE(model) / MAE(naive) (`w`: wide errors)."""
    loc = w.groupby(level="location")[[model, "naive"]].mean()
    r = loc[model] / loc["naive"]
    r = r[np.isfinite(r) & (r > 0)]
    return float(np.exp(np.log(r).mean())) if len(r) else np.nan


def bootstrap_ratio(
    w: pd.DataFrame, a: str, b: str, block: int, draws: int = 1000, seed: int = 0
) -> tuple[float, float, float]:
    """rel MAE(a) / rel MAE(b) with a 95% moving-block bootstrap interval over origins."""
    point = rel_mae(w, a) / rel_mae(w, b)
    origins = np.sort(w.index.get_level_values("origin").unique())
    if len(origins) < 2 * block:
        return point, np.nan, np.nan
    cols = list(dict.fromkeys([a, b, "naive"]))
    sums = (
        w[cols]
        .groupby([w.index.get_level_values("origin"), w.index.get_level_values("location")])
        .agg(["sum", "count"])
    )
    rng = np.random.default_rng(seed)
    starts = np.arange(len(origins) - block + 1)
    n_blocks = int(np.ceil(len(origins) / block))
    pos = {o: i for i, o in enumerate(origins)}
    o_idx = np.array([pos[o] for o in sums.index.get_level_values(0)])
    locs = sums.index.get_level_values(1)
    out = []
    for _ in range(draws):
        picks = rng.choice(starts, n_blocks)
        counts = np.bincount((picks[:, None] + np.arange(block)).ravel(), minlength=len(origins))
        wt = counts[o_idx]
        vals = {}
        for m in cols:
            s = pd.Series(sums[(m, "sum")].to_numpy() * wt).groupby(locs).sum()
            n = pd.Series(sums[(m, "count")].to_numpy() * wt).groupby(locs).sum()
            vals[m] = s / n.where(n > 0)
        ra = np.exp(np.log(vals[a] / vals["naive"]).mean())
        rb = np.exp(np.log(vals[b] / vals["naive"]).mean())
        out.append(ra / rb)
    lo, hi = np.nanpercentile(out, [2.5, 97.5])
    return point, float(lo), float(hi)


def period(c: pd.DataFrame, cfg: BacktestConfig, disease: str, which: str) -> pd.DataFrame:
    """Rows of `c` in period `which` (all, dev or test; see ``periods``: dev targets end by
    dev_end, boundary rows are in neither)."""
    end = cfg.diseases[disease].dev_end
    if which == "all" or end is None:
        return c
    lab = period_labels(c["origin"], c["target_week"], end)
    out: pd.DataFrame = c[lab == which]
    return out


def _fmt(v: float, digits: int = 3) -> str:
    return "-" if not np.isfinite(v) else f"{v:.{digits}f}"


def _table(rows: list[list[str]], headers: Sequence[str]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return out + ["| " + " | ".join(r) + " |" for r in rows]


def model_table(
    fc: pd.DataFrame, cfg: BacktestConfig, diseases: Sequence[str], models: Sequence[str]
) -> list[str]:
    rows = []
    for d in diseases:
        have = [m for m in models if (fc[(fc["disease"] == d)]["model"] == m).any()]
        c = common(fc, d, have)
        for m in have:
            r = [d, m]
            for p in ("all", "dev", "test"):
                w = _wide(period(c, cfg, d, p))
                r.append(_fmt(rel_mae(w, m)) if len(w) else "-")
            r.append(str(len(_wide(c))))
            rows.append(r)
    return _table(rows, ["disease", "model", "all", "dev", "test", "cells"])


def ratio_table(
    fc: pd.DataFrame,
    cfg: BacktestConfig,
    pairs: Sequence[tuple[str, str, str]],
    diseases: Sequence[str],
) -> list[str]:
    """Test-period ratios rel MAE(a) / rel MAE(b) with bootstrap intervals."""
    rows = []
    for label, a, b in pairs:
        r = [label]
        for d in diseases:
            have = set(fc[fc["disease"] == d]["model"])
            if a not in have or b not in have:
                r.append("-")
                continue
            w = _wide(period(common(fc, d, [a, b]), cfg, d, "test"))
            if w.empty or not {a, b, "naive"} <= set(w.columns):
                r.append("-")
                continue
            p, lo, hi = bootstrap_ratio(w, a, b, BLOCK_ORIGINS.get(d, 4))
            r.append(f"{_fmt(p, 2)} [{_fmt(lo, 2)}, {_fmt(hi, 2)}]")
        rows.append(r)
    return _table(rows, ["comparison (test period)", *diseases])


def breakdown(
    fc: pd.DataFrame, cfg: BacktestConfig, d: str, models: Sequence[str], by: str
) -> list[str]:
    """Test-period relative MAE of `models` by horizon or wave phase (common set)."""
    c = period(common(fc, d, models), cfg, d, "test")
    rows = []
    for key, g in c.groupby(by):
        w = _wide(g)
        rows.append([str(key), *[_fmt(rel_mae(w, m), 2) for m in models], str(len(w))])
    return _table(rows, [by, *models, "cells"])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--forecasts", type=Path, default=paths.REPO_ROOT / "reports/cross_disease/forecasts.csv.gz"
    )
    ap.add_argument(
        "--backtest", type=Path, default=paths.REPO_ROOT / "reports/backtest/forecasts.csv.gz"
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = load_backtest_config()
    fc = load(args.forecasts, args.backtest)
    diseases = [d for d in cfg.diseases if d in set(fc["disease"])]
    transfer = [
        "xd_single",
        "xd_lodo",
        "xd_joint",
        "xd_single_direct",
        "xd_lodo_direct",
        "neural_ode_tuned",
        "chronos",
        "timesfm",
    ]
    lines = [
        "# Cross-disease transfer",
        "",
        "Generated by `python -m epiforecast.evaluation.cross_disease_results` from"
        " `reports/cross_disease/forecasts.csv.gz`"
        " (reference models from `reports/backtest/forecasts.csv.gz`). Relative MAE vs naive"
        " (< 1 beats naive), each table on its own common set. *Dev* = origins before each"
        " disease's dev_end, *test* = the rest (scored once).",
        "",
        "## Leave one disease out, joint and single-disease training",
        "",
        *model_table(fc, cfg, diseases, transfer),
        "",
        "## Ratios on the test period (95% block-bootstrap intervals)",
        "",
        *ratio_table(
            fc,
            cfg,
            [
                ("never saw it / trained on it (xd_lodo / xd_single)", "xd_lodo", "xd_single"),
                ("all diseases / one (xd_joint / xd_single)", "xd_joint", "xd_single"),
                (
                    "no physics: never saw / trained (direct)",
                    "xd_lodo_direct",
                    "xd_single_direct",
                ),
                ("physics vs none, unseen disease", "xd_lodo", "xd_lodo_direct"),
                ("physics vs none, trained on it", "xd_single", "xd_single_direct"),
                ("never saw it / tuned model", "xd_lodo", "neural_ode_tuned"),
                ("trained on it / tuned model", "xd_single", "neural_ode_tuned"),
            ],
            diseases,
        ),
        "",
    ]
    for d in diseases:
        models = [m for m in ("xd_single", "xd_lodo", "xd_joint") if m in set(fc["model"])]
        if len(models) < 2:
            continue
        lines += [f"### {d}: by horizon and by wave phase (test period)", ""]
        lines += [*breakdown(fc, cfg, d, models, "horizon"), ""]
        lines += [*breakdown(fc, cfg, d, models, "phase"), ""]
    few = sorted(m for m in set(fc["model"]) if m.startswith("xd_few"))
    if few:
        weeks = sorted({int(m.split("_")[1][3:]) for m in few})
        lines += ["## Few-shot dengue", ""]
        for k in weeks:
            ms = [m for m in few if m.split("_")[1] == f"few{k}"]
            lines += [f"### {k} weeks of dengue history", ""]
            lines += [*model_table(fc, cfg, ["dengue"], [*ms, "xd_single", "xd_lodo"]), ""]
            pairs = [
                ("fine-tuned / pretrained as is", f"xd_few{k}_tune", f"xd_few{k}_zero"),
                ("fine-tuned / from scratch", f"xd_few{k}_tune", f"xd_few{k}_scratch"),
                ("fine-tuned / Chronos (same history)", f"xd_few{k}_tune", f"xd_few{k}_chronos"),
                ("fine-tuned / full-history model", f"xd_few{k}_tune", "xd_single"),
            ]
            lines += [*ratio_table(fc, cfg, pairs, ["dengue"]), ""]
    out = args.out or args.forecasts.parent / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

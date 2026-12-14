"""Rigour fixes: the dev/test boundary and reporting delays (docs/decisions.md
"Rigour fixes"). Reads saved, scored forecasts only and writes ``reports/rigour/RESULTS.md``.

1. **Boundary.** Every tuning and cross-disease dev choice is re-made with dev targets that ended by
   each disease's dev_end (``periods``), and for cross-disease from a dev run that read no disease's
   weeks after its own dev_end (``reports/cross_disease_dev_clean``). Old = the rule used until
   December 2026 (dev = origin before dev_end, data of other diseases up to the origin).
2. **Reporting lag.** The headline comparisons (tuned, cross-disease, ablations) at a simulated
   reporting lag of 0, 1 and 2 weeks: at each origin every model (naive included) sees only weeks
   that ended at least `lag` weeks before it, and horizon 1 is still the week starting at the
   origin. Lag 0 is the saved retrospective backtest (test origins); lags 1 and 2 come from
   ``make lag LAG=k`` (test origins only, same training origins as the full run).

    uv run python -m epiforecast.evaluation.rigour
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from epiforecast import paths
from epiforecast.evaluation.ablation_results import compare
from epiforecast.evaluation.config import BacktestConfig, load_backtest_config
from epiforecast.evaluation.cross_disease_results import (
    BLOCK_ORIGINS,
    KEYS,
    _fmt,
    _table,
    bootstrap_ratio,
    rel_mae,
)

REPORTS = paths.REPO_ROOT / "reports"
COLS = [*KEYS, "model", "point", "observed", "abs_err", "target_week", "phase"]
DISEASES = ("covid", "flu", "dengue")


def read(path: Path) -> pd.DataFrame:
    fc = pd.read_csv(path, parse_dates=["origin", "target_week"], usecols=COLS)
    return fc[fc["abs_err"].notna()]


def wide(fc: pd.DataFrame, disease: str, models: Sequence[str]) -> pd.DataFrame:
    """abs_err by cell (index KEYS) on the cells where naive and every model has one."""
    want = list(dict.fromkeys(["naive", *models]))
    sub = fc[(fc["disease"] == disease) & fc["model"].isin(want)]
    w = sub.pivot_table(index=KEYS, columns="model", values="abs_err")
    if not set(want) <= set(w.columns):
        return w.iloc[0:0]
    return w.dropna(subset=want)


def dev_cells(w: pd.DataFrame, cfg: BacktestConfig, disease: str, rule: str) -> pd.DataFrame:
    """Dev cells of `w` under the old rule (origin before dev_end) or the new one (target
    week ended by dev_end as well)."""
    end = pd.Timestamp(cfg.diseases[disease].dev_end)
    origin = w.index.get_level_values("origin")
    if rule == "old":
        out: pd.DataFrame = w[origin < end]
        return out
    horizon = np.asarray(w.index.get_level_values("horizon"), dtype=np.int64)
    target_end = pd.DatetimeIndex(origin) + pd.to_timedelta(7 * horizon, unit="D")
    out = w[
        (origin < end)
        & (target_end.to_numpy() <= np.datetime64(cfg.diseases[disease].dev_end, "ns"))
    ]
    return out


def test_cells(w: pd.DataFrame, cfg: BacktestConfig, disease: str) -> pd.DataFrame:
    end = pd.Timestamp(cfg.diseases[disease].dev_end)
    out: pd.DataFrame = w[w.index.get_level_values("origin") >= end]
    return out


def drop_shared(fc: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """`fc` without the rows whose (location, target week) was a dev target under the old rule
    (any target of an origin before dev_end): a strict test set for the boundary check."""
    keep = np.ones(len(fc), dtype=bool)
    for d, dc in cfg.diseases.items():
        if dc.dev_end is None:
            continue
        end = pd.Timestamp(dc.dev_end)
        dev_origins = [c for c in dc.origins.cutoffs() if c < end]
        last = max(dev_origins) + pd.Timedelta(days=7 * (cfg.horizons - 1))
        mask = (fc["disease"] == d).to_numpy() & (
            pd.to_datetime(fc["target_week"]).to_numpy() <= np.datetime64(last, "ns")
        )
        mask &= (pd.to_datetime(fc["origin"]) >= end).to_numpy()
        keep &= ~mask
    out: pd.DataFrame = fc[keep]
    return out


# ---------------------------------------------------------------- 1. boundary


@dataclass(frozen=True)
class Choice:
    """One dev decision: candidates compared by `score` (lower wins) per disease."""

    step: str
    question: str
    disease: str
    candidates: dict[str, list[str]]  # label -> models whose dev rel MAEs are averaged


TUNING_STAGE_A = {
    "covid": {
        "base neural ODE": ["neural_ode", "neural_ode_seed1", "neural_ode_seed2"],
        "+ variant share": [
            "neural_ode_variant",
            "neural_ode_variant_s1",
            "neural_ode_variant_s2",
        ],
        "+ per-country vector": ["neural_ode_embed", "neural_ode_embed_s1", "neural_ode_embed_s2"],
    },
    "flu": {
        "base neural ODE": ["neural_ode", "neural_ode_seed1", "neural_ode_seed2"],
        "+ humidity": ["neural_ode_humidity", "neural_ode_humidity_s1", "neural_ode_humidity_s2"],
        "+ per-country vector": ["neural_ode_embed", "neural_ode_embed_s1", "neural_ode_embed_s2"],
    },
    "dengue": {
        "base neural ODE": ["neural_ode", "neural_ode_seed1", "neural_ode_seed2"],
        "+ per-country vector": ["neural_ode_embed", "neural_ode_embed_s1", "neural_ode_embed_s2"],
    },
}
TUNING_STAGE_B = {
    "stage A choice": ["neural_ode_b_base"],
    "hidden 64": ["neural_ode_b_h64"],
    "shorter window": ["neural_ode_b_ctx_short"],
    "longer window": ["neural_ode_b_ctx_long"],
}
# Cross-disease input choice: lowest mean over the six (single, leave-one-out) x disease dev scores.
# The old run named today's case-history-only models xd_*_cases.
XD_INPUTS = {
    "weather, 52 weeks": ("xd_single_weather", "xd_lodo_weather"),
    "case history only, 52 weeks": ("xd_single", "xd_lodo"),
    "weather, 26 weeks": ("xd_single_c26", "xd_lodo_c26"),
}
XD_RECIPE = {
    "pretrained as is": "xd_cv8_zero",
    "30 steps": "xd_cv8_t30",
    "100 steps": "xd_cv8_t100",
    "300 steps": "xd_cv8_t300",
    "from scratch": "xd_cv8_scratch",
}


def _dev_rel(
    fc: pd.DataFrame, cfg: BacktestConfig, d: str, models: list[str], rule: str
) -> dict[str, float]:
    """Dev rel MAE of every model on their common cells (the tuning or cross-disease dev
    report's common set: every model of the dev run that is compared)."""
    w = dev_cells(wide(fc, d, models), cfg, d, rule)
    return {m: rel_mae(w, m) for m in models} | {"_cells": float(len(w))}


def _pick(scores: dict[str, float]) -> str:
    return min(scores, key=lambda k: scores[k])


def tuning_selection(fc: pd.DataFrame, cfg: BacktestConfig) -> tuple[list[str], bool]:
    """Stage A (mean of seeds 0-2) and stage B tables, old vs new rule; True if every
    choice is unchanged."""
    rows = []
    same = True
    models_by_d = {
        d: sorted(set(fc.loc[fc["disease"] == d, "model"]) - {"naive"}) for d in DISEASES
    }
    for d in DISEASES:
        models = models_by_d[d]
        rel = {r: _dev_rel(fc, cfg, d, models, r) for r in ("old", "new")}
        for stage, cands in (("A", TUNING_STAGE_A[d]), ("B", TUNING_STAGE_B)):
            score = {
                r: {k: float(np.mean([rel[r][m] for m in ms])) for k, ms in cands.items()}
                for r in ("old", "new")
            }
            win = {r: _pick(score[r]) for r in ("old", "new")}
            same &= win["old"] == win["new"]
            for k in cands:
                rows.append(
                    [
                        d,
                        stage,
                        k,
                        _fmt(score["old"][k]),
                        _fmt(score["new"][k]),
                        ("**chosen**" if k == win["new"] else "")
                        + (" (changed)" if (k == win["new"]) != (k == win["old"]) else ""),
                    ]
                )
        rows.append(
            [d, "", "dev cells", f"{rel['old']['_cells']:.0f}", f"{rel['new']['_cells']:.0f}", ""]
        )
    head = ["disease", "stage", "candidate", "dev rel. MAE, old rule", "new rule", "choice"]
    return _table(rows, head), same


def cross_disease_selection(
    old: pd.DataFrame, new: pd.DataFrame, cfg: BacktestConfig
) -> tuple[list[str], bool]:
    old = old.replace({"model": {"xd_single_cases": "xd_single", "xd_lodo_cases": "xd_lodo"}})
    inputs = [m for pair in XD_INPUTS.values() for m in pair]
    rows = []
    means: dict[str, dict[str, float]] = {}
    for label, fc, rule in (("old", old, "old"), ("new", new, "new")):
        cells = {}
        per: dict[str, list[float]] = {k: [] for k in XD_INPUTS}
        for d in DISEASES:
            rel = _dev_rel(fc, cfg, d, inputs, rule)
            cells[d] = rel["_cells"]
            for k, (s, lo) in XD_INPUTS.items():
                per[k] += [rel[s], rel[lo]]
        means[label] = {k: float(np.mean(v)) for k, v in per.items()}
        for k, v in per.items():
            rows.append([label, k, *[_fmt(x) for x in v], _fmt(means[label][k])])
        c = [f"{cells[d]:.0f}" for d in DISEASES]
        rows.append([label, "dev cells", c[0], "", c[1], "", c[2], "", ""])
    head = [
        "run",
        "candidate",
        "single COVID",
        "LODO COVID",
        "single flu",
        "LODO flu",
        "single dengue",
        "LODO dengue",
        "mean",
    ]
    inp_same = _pick(means["old"]) == _pick(means["new"])
    lines = [*_table(rows, head), ""]
    # few-shot recipe (COVID dev, 8 weeks of history)
    rec_rows = []
    picks = {}
    for label, fc, rule in (("old", old, "old"), ("new", new, "new")):
        rel = _dev_rel(fc, cfg, "covid", list(XD_RECIPE.values()), rule)
        sc = {k: rel[m] for k, m in XD_RECIPE.items()}
        picks[label] = _pick(sc)
        rec_rows.append([label, *[_fmt(sc[k]) for k in XD_RECIPE], f"{rel['_cells']:.0f}"])
    lines += _table(rec_rows, ["run", *XD_RECIPE, "dev cells"])
    return lines, inp_same and picks["old"] == picks["new"]


# ---------------------------------------------------------------- headline comparisons

HEADLINE_MODELS = (
    "naive",
    "lightgbm",
    "chronos",
    "timesfm",
    "neural_ode",
    "neural_ode_tuned",
    "ens_fm",
    "ens_node_fm",
)


def with_tuned_and_ensembles(fc: pd.DataFrame, rebuild: bool) -> pd.DataFrame:
    """Add the tuned model rebuilt from its seeds (``rebuild``: the 3-seed model is the
    mean of the predicted log changes of seeds 0-2, i.e. the geometric mean of the seeds'
    forecasts + 1) and the equal-weight ensembles ens_fm and ens_node_fm."""
    parts = [fc]
    if rebuild:
        seeds = [f"neural_ode_ab_full_s{k}" for k in range(3)]
        s = fc[fc["model"].isin(seeds)]
        if len(s):
            p = s.pivot_table(
                index=[*KEYS, "target_week", "observed"], columns="model", values="point"
            )
            p = p.dropna(subset=seeds)
            pt = pd.Series(np.expm1(np.log1p(p[seeds].clip(lower=0)).mean(axis=1)), index=p.index)
            t = pt.rename("point").reset_index().assign(model="neural_ode_tuned")
            parts.append(t)
    fc = pd.concat(parts, ignore_index=True)
    fc = fc[~fc["model"].isin(["ens_fm", "ens_node_fm"])] if rebuild else fc
    if rebuild:
        for name, members in (
            ("ens_fm", ["chronos", "timesfm"]),
            ("ens_node_fm", ["neural_ode_tuned", "chronos", "timesfm"]),
        ):
            p = fc[fc["model"].isin(members)].pivot_table(
                index=[*KEYS, "target_week", "observed"], columns="model", values="point"
            )
            if not set(members) <= set(p.columns):
                continue
            p = p.dropna(subset=members)
            e = p[members].mean(axis=1).rename("point").reset_index().assign(model=name)
            fc = pd.concat([fc, e], ignore_index=True)
    fc["abs_err"] = fc["abs_err"].where(fc["abs_err"].notna(), (fc["point"] - fc["observed"]).abs())
    return fc


@dataclass
class Headline:
    lag: int
    models: pd.DataFrame  # disease x model test rel MAE
    ratios: dict[tuple[str, str], tuple[float, float, float]]  # (comparison, disease) -> ratio
    cells: dict[str, int]


RATIOS = (
    ("tuned NODE / Chronos", "neural_ode_tuned", "chronos"),
    ("tuned NODE / TimesFM", "neural_ode_tuned", "timesfm"),
    ("tuned NODE / LightGBM", "neural_ode_tuned", "lightgbm"),
    ("NODE + FMs / FMs (ens_node_fm / ens_fm)", "ens_node_fm", "ens_fm"),
)
XD_RATIOS = (
    ("never saw it / trained on it (xd_lodo / xd_single)", "xd_lodo", "xd_single"),
    ("physics / no physics, never saw it", "xd_lodo", "xd_lodo_direct"),
    ("physics / no physics, trained on it", "xd_single", "xd_single_direct"),
)


def headline(
    main: pd.DataFrame,
    ablation: pd.DataFrame,
    xd: pd.DataFrame,
    cfg: BacktestConfig,
    lag: int,
    draws: int,
) -> Headline:
    rows = []
    ratios: dict[tuple[str, str], tuple[float, float, float]] = {}
    cells = {}
    for d in DISEASES:
        w = test_cells(wide(main, d, HEADLINE_MODELS), cfg, d)
        cells[d] = len(w)
        rows += [{"disease": d, "model": m, "rel_mae": rel_mae(w, m)} for m in HEADLINE_MODELS[1:]]
        for label, a, b in RATIOS:
            ratios[(label, d)] = bootstrap_ratio(w, a, b, BLOCK_ORIGINS[d], draws)
        for label, a, b in XD_RATIOS:
            w7 = test_cells(wide(xd, d, [a, b]), cfg, d)
            ratios[(label, d)] = (
                bootstrap_ratio(w7, a, b, BLOCK_ORIGINS[d], draws) if len(w7) else (np.nan,) * 3
            )
        r = compare(ablation, cfg, "direct", d, draws)
        ratios[("physics off / on (ablations; 5 seeds, 3 at lag 2)", d)] = (
            (r.ratio, r.lo, r.hi) if r else (np.nan,) * 3
        )
    return Headline(lag, pd.DataFrame(rows), ratios, cells)


def growth(mains: dict[int, pd.DataFrame], cfg: BacktestConfig) -> list[str]:
    """MAE at each lag relative to lag-0 naive, on the test cells every lag and model share:
    how much each model loses when the latest weeks are not yet reported."""
    rows = []
    models = [m for m in HEADLINE_MODELS]
    for d in DISEASES:
        ws = {}
        for lag, fc in mains.items():
            w = test_cells(wide(fc, d, models), cfg, d)
            ws[lag] = w[models].add_suffix(f"@{lag}")
        j = pd.concat(ws.values(), axis=1, join="inner").dropna()
        loc0 = j.groupby(level="location")["naive@0"].mean()
        for m in models:
            r = [d, m]
            for lag in mains:
                loc = j.groupby(level="location")[f"{m}@{lag}"].mean() / loc0
                r.append(_fmt(float(np.exp(np.log(loc[loc > 0]).mean())), 3))
            rows.append(r)
        rows.append([d, "cells", *[str(len(j))] * len(mains)])
    return _table(rows, ["disease", "model", *[f"lag {k}" for k in mains]])


def _ci(t: tuple[float, float, float]) -> str:
    p, lo, hi = t
    return f"{_fmt(p, 3)} [{_fmt(lo, 2)}, {_fmt(hi, 2)}]"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPORTS / "rigour")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--lags", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args(argv)
    cfg = load_backtest_config()
    lines = ["# Rigour fixes: dev/test boundary and reporting delays", ""]

    s6, same6 = tuning_selection(read(REPORTS / "tuning_dev/forecasts.csv.gz"), cfg)
    lines += ["## 1. Dev/test boundary: tuning choices re-made", "", *s6, ""]
    lines += [f"Every tuning choice unchanged: **{same6}**.", ""]
    clean = REPORTS / "cross_disease_dev_clean/forecasts.csv.gz"
    if clean.is_file():
        sel7, same7 = cross_disease_selection(
            read(REPORTS / "cross_disease_dev/forecasts.csv.gz"), read(clean), cfg
        )
        lines += ["## 1. Dev/test boundary: cross-disease choices re-made", "", *sel7, ""]
        lines += [f"Every cross-disease choice unchanged: **{same7}**.", ""]

    # test numbers are unchanged by the new rule (test = origins on or after dev_end, as
    # before); the strict check drops the target weeks that were also scored as dev
    t_main = read(REPORTS / "backtest/forecasts.csv.gz")
    t_main = t_main[t_main["model"].isin(HEADLINE_MODELS)]
    t8 = read(REPORTS / "ablations/forecasts.csv.gz")
    t8 = t8[t8["model"].str.contains("_ab_full_|_ab_direct_|^naive$", regex=True)]
    t7 = read(REPORTS / "cross_disease/forecasts.csv.gz")
    h_all = headline(t_main, t8, t7, cfg, 0, args.draws)
    h_strict = headline(
        drop_shared(t_main, cfg), drop_shared(t8, cfg), drop_shared(t7, cfg), cfg, 0, args.draws
    )
    rows = []
    for label in dict.fromkeys(k for k, _ in h_all.ratios):
        for name, h in (("test", h_all), ("test without shared target weeks", h_strict)):
            rows.append([label, name, *[_ci(h.ratios[(label, d)]) for d in DISEASES]])
    lines += ["## 1. Dev/test boundary: headline test comparisons", ""]
    lines += [*_table(rows, ["comparison", "test cells", *DISEASES]), ""]

    heads: dict[int, Headline] = {}
    mains: dict[int, pd.DataFrame] = {}
    for lag in args.lags:
        if lag == 0:
            main_fc = read(REPORTS / "backtest/forecasts.csv.gz")
            main_fc = main_fc[main_fc["model"].isin(HEADLINE_MODELS)]
            s8 = read(REPORTS / "ablations/forecasts.csv.gz")
            s8 = s8[s8["model"].str.contains("_ab_full_|_ab_direct_|^naive$", regex=True)]
            s7 = read(REPORTS / "cross_disease/forecasts.csv.gz")
            main_fc = with_tuned_and_ensembles(main_fc, rebuild=False)
        else:
            base = REPORTS / f"lag/lag{lag}"
            if not (base / "forecasts.csv.gz").is_file():
                continue
            raw = read(base / "forecasts.csv.gz")
            s8 = raw[raw["model"].str.contains("_ab_full_|_ab_direct_|^naive$", regex=True)]
            main_fc = with_tuned_and_ensembles(raw, rebuild=True)
            main_fc = main_fc[main_fc["model"].isin(HEADLINE_MODELS)]
            p7 = REPORTS / f"lag/lag{lag}_cross_disease/forecasts.csv.gz"
            s7 = read(p7) if p7.is_file() else raw.iloc[0:0]
        mains[lag] = main_fc
        heads[lag] = headline(main_fc, s8, s7, cfg, lag, args.draws)

    if heads:
        lags = list(heads)
        lines += ["## 2. Reporting delays: headline comparisons by lag (test period)", ""]
        rows = []
        for d in DISEASES:
            for m in HEADLINE_MODELS[1:]:
                r = [d, m]
                for lag in lags:
                    t = heads[lag].models
                    r.append(_fmt(float(t[(t.disease == d) & (t.model == m)]["rel_mae"].iloc[0])))
                rows.append(r)
            rows.append([d, "cells", *[str(heads[lag].cells[d]) for lag in lags]])
        lines += ["Relative MAE vs the naive forecast *with the same lag*:", ""]
        lines += [*_table(rows, ["disease", "model", *[f"lag {k}" for k in lags]]), ""]
        labels = list(dict.fromkeys(k for k, _ in heads[lags[0]].ratios))
        rows = []
        for label in labels:
            for lag in lags:
                rows.append(
                    [label, str(lag), *[_ci(heads[lag].ratios[(label, d)]) for d in DISEASES]]
                )
        lines += ["Ratios (95% block-bootstrap intervals):", ""]
        lines += [*_table(rows, ["comparison", "lag", *DISEASES]), ""]
        if len(mains) > 1:
            lines += ["MAE relative to the lag-0 naive forecast (common cells of all lags):", ""]
            lines += [*growth(mains, cfg), ""]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "RESULTS.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

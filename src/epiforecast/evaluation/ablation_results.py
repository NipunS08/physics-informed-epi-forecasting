"""Ablation tables: ablations of the tuned neural ODE from the saved, scored forecasts.

Reads ``reports/ablations/forecasts.csv.gz`` (naive and every ablation's single-seed models, from
``make ablations``) and, for the ensemble section, the tuned models in
``reports/backtest/forecasts.csv.gz``. Every comparison is scored on its own common set (the
cells where naive and every seed of both variants have an error), on the test period only
(origins on or after each disease's dev_end; scored once).

For each ablation and disease:

- relative MAE vs naive (backtest definition) of every seed, reported as the mean and spread;
- the ratio of the seed-averaged model's relative MAE to the full model's (the error of each
  cell averaged over seeds, i.e. the expected error of one randomly seeded net), with a
  95% moving-block bootstrap interval over origins (``cross_disease_results.bootstrap_ratio``);
- in how many seeds the ablation is worse than the full model with the same seed.

The country-count ablation is scored on the countries it forecasts (BRA, COL, PER).
Writes ``reports/ablations/RESULTS.md`` and ``reports/ablations/ablation_summary.csv``.

    uv run python -m epiforecast.evaluation.ablation_results
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from epiforecast import paths
from epiforecast.evaluation.config import BacktestConfig, load_backtest_config
from epiforecast.evaluation.cross_disease_results import (
    BLOCK_ORIGINS,
    KEYS,
    _fmt,
    _table,
    bootstrap_ratio,
    rel_mae,
)

REFERENCE = "full"
# readable labels for the write-up (ablation name -> what is switched off or changed)
LABELS = {
    "full": "full model (tuned, single seeds)",
    "direct": "physics off (same network, no ODE)",
    "noinputs": "all inputs off (case history only)",
    "weather": "weather swapped (COVID +, flu and dengue -)",
    "nocal": "time of year off",
    "nostringency": "stringency off",
    "novax": "vaccination off",
    "noembed": "country vector off",
    "c3": "trained on 3 countries (BRA, COL, PER)",
    "c1": "trained on 1 country (each alone)",
}
ENSEMBLE_MODELS = (
    "neural_ode_tuned",
    "chronos",
    "timesfm",
    "lightgbm",
    "ens_fm",
    "ens_lgbm_fm",
    "ens_node_chronos",
    "ens_node_timesfm",
    "ens_node_fm",
    "ens_node_fm_inv",
)


@dataclass(frozen=True)
class Row:
    disease: str
    ablation: str
    seeds: int
    rel_seeds: tuple[float, ...]  # test rel MAE of each seed
    full_seeds: tuple[float, ...]  # the full model's, same seeds, same cells
    ratio: float
    lo: float
    hi: float
    worse: int  # seeds in which the ablation is worse than the full model
    cells: int

    @property
    def mean(self) -> float:
        return float(np.mean(self.rel_seeds))

    @property
    def full_mean(self) -> float:
        return float(np.mean(self.full_seeds))


def load(path: Path) -> pd.DataFrame:
    cols = [*KEYS, "model", "point", "observed", "abs_err", "phase", "target_week"]
    fc = pd.read_csv(path, parse_dates=["origin", "target_week"], usecols=cols)
    return fc[fc["abs_err"].notna()]


def seed_models(fc: pd.DataFrame, cfg: BacktestConfig, ablation: str, disease: str) -> list[str]:
    have = set(fc.loc[fc["disease"] == disease, "model"])
    return [m for m in cfg.ablation_models(ablation, disease) if m in have]


def _cells(fc: pd.DataFrame, disease: str, models: Sequence[str]) -> pd.DataFrame:
    """Wide abs_err (index KEYS, one column per model) on the cells where naive and every
    model in `models` have an error, with the phase of each cell."""
    want = list(dict.fromkeys(["naive", *models]))
    sub = fc[(fc["disease"] == disease) & fc["model"].isin(want)]
    w = sub.pivot_table(index=KEYS, columns="model", values="abs_err")
    return w.dropna(subset=want)


def compare(
    fc: pd.DataFrame, cfg: BacktestConfig, ablation: str, disease: str, draws: int = 1000
) -> Row | None:
    ab = seed_models(fc, cfg, ablation, disease)
    full = seed_models(fc, cfg, REFERENCE, disease)
    if not ab or not full:
        return None
    full = full[: len(ab)] if ablation != REFERENCE else full
    w = _cells(fc, disease, [*ab, *full])
    end = cfg.diseases[disease].dev_end
    if end is not None:
        w = w[w.index.get_level_values("origin") >= pd.Timestamp(end)]
    if w.empty:
        return None
    rel_ab = tuple(rel_mae(w, m) for m in ab)
    rel_full = tuple(rel_mae(w, m) for m in full)
    avg = pd.DataFrame({"a": w[ab].mean(axis=1), "b": w[full].mean(axis=1), "naive": w["naive"]})
    if ablation == REFERENCE:
        ratio, lo, hi = 1.0, np.nan, np.nan
    else:
        ratio, lo, hi = bootstrap_ratio(avg, "a", "b", BLOCK_ORIGINS.get(disease, 4), draws)
    worse = sum(a > b for a, b in zip(rel_ab, rel_full, strict=False))
    return Row(disease, ablation, len(ab), rel_ab, rel_full, ratio, lo, hi, worse, len(w))


def summary(fc: pd.DataFrame, cfg: BacktestConfig, draws: int = 1000) -> list[Row]:
    rows = []
    for ablation in cfg.ablation.variants:
        for d in cfg.diseases:
            r = compare(fc, cfg, ablation, d, draws)
            if r is not None:
                rows.append(r)
    return rows


def summary_frame(rows: Sequence[Row]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "disease": r.disease,
                "ablation": r.ablation,
                "seeds": r.seeds,
                "rel_mae_mean": r.mean,
                "rel_mae_min": min(r.rel_seeds),
                "rel_mae_max": max(r.rel_seeds),
                "full_rel_mae_mean": r.full_mean,
                "ratio_to_full": r.ratio,
                "ratio_lo": r.lo,
                "ratio_hi": r.hi,
                "seeds_worse": r.worse,
                "cells": r.cells,
            }
            for r in rows
        ]
    )


def _ratio_cell(r: Row | None) -> str:
    if r is None:
        return "-"
    if r.ablation == REFERENCE:
        return f"{_fmt(r.mean, 3)} (range {_fmt(min(r.rel_seeds), 2)}-{_fmt(max(r.rel_seeds), 2)})"
    ci = f" [{_fmt(r.lo, 2)}, {_fmt(r.hi, 2)}]" if np.isfinite(r.lo) else ""
    return f"{_fmt(r.ratio, 2)}{ci}, worse in {r.worse}/{r.seeds}"


def main_table(rows: Sequence[Row], cfg: BacktestConfig) -> list[str]:
    diseases = list(cfg.diseases)
    by = {(r.ablation, r.disease): r for r in rows}
    out = []
    for ab in cfg.ablation.variants:
        if not any((ab, d) in by for d in diseases):
            continue
        n = max(by[(ab, d)].seeds for d in diseases if (ab, d) in by)
        out.append(
            [f"{LABELS.get(ab, ab)} (`{ab}`, {n} seeds)"]
            + [_ratio_cell(by.get((ab, d))) for d in diseases]
        )
    return _table(out, ["ablation (test period)", *diseases])


def detail_table(rows: Sequence[Row]) -> list[str]:
    out = []
    for r in rows:
        seeds = " ".join(_fmt(v, 2) for v in r.rel_seeds)
        out.append(
            [
                r.disease,
                r.ablation,
                _fmt(r.mean),
                seeds,
                _fmt(r.full_mean),
                _fmt(r.ratio, 3),
                str(r.cells),
            ]
        )
    return _table(
        out,
        [
            "disease",
            "ablation",
            "rel MAE (seed mean)",
            "each seed",
            "full, same cells",
            "ratio",
            "cells",
        ],
    )


def breakdown(
    fc: pd.DataFrame, cfg: BacktestConfig, disease: str, ablations: Sequence[str], by: str
) -> list[str]:
    """Test-period relative MAE of the seed-averaged errors by horizon or phase."""
    groups = {a: seed_models(fc, cfg, a, disease) for a in ablations}
    groups = {a: m for a, m in groups.items() if m}
    if len(groups) < 2:
        return []
    w = _cells(fc, disease, [m for ms in groups.values() for m in ms])
    end = cfg.diseases[disease].dev_end
    if end is not None:
        w = w[w.index.get_level_values("origin") >= pd.Timestamp(end)]
    avg = pd.DataFrame({a: w[ms].mean(axis=1) for a, ms in groups.items()})
    avg["naive"] = w["naive"]
    if by == "phase":
        ph = fc[(fc["disease"] == disease) & (fc["model"] == "naive")].set_index(KEYS)["phase"]
        key = ph.reindex(avg.index).fillna("unknown").to_numpy()
    else:
        key = avg.index.get_level_values(by).to_numpy()
    out = []
    for k in pd.unique(key):
        g = avg[key == k]
        out.append([str(k), *[_fmt(rel_mae(g, a), 2) for a in groups], str(len(g))])
    out.sort(key=lambda r: r[0])
    return _table(out, [by, *groups, "cells"])


# ---------------------------------------------------------------- ensembles


def seed_mean_rows(fc: pd.DataFrame, models: Sequence[str], name: str) -> pd.DataFrame:
    """One model whose point is the geometric seed mean (on log1p) of `models`' points."""
    sub = fc[fc["model"].isin(models)]
    g = sub.groupby(KEYS, observed=True)
    n = g["model"].nunique()
    pt = np.expm1(g["point"].apply(lambda s: np.log1p(s.clip(lower=0)).mean()))
    obs = g["observed"].first()
    out = pd.DataFrame({"point": pt, "observed": obs})[n == len(models)].reset_index()
    out["model"] = name
    out["abs_err"] = (out["point"] - out["observed"]).abs()
    return out


def ensemble_section(
    ablation: pd.DataFrame, backtest: pd.DataFrame, cfg: BacktestConfig, draws: int = 1000
) -> list[str]:
    """Ensemble vs each model alone (tuned-model forecasts, not retrained), and whether the
    ensemble's gain needs the physics: the 5-seed full model vs the 5-seed no-physics model,
    each averaged with Chronos and TimesFM."""
    lines: list[str] = []
    diseases = [d for d in cfg.diseases if d in set(backtest["disease"])]
    rows = []
    for d in diseases:
        have = [
            m for m in ENSEMBLE_MODELS if (backtest[backtest["disease"] == d]["model"] == m).any()
        ]
        w = _cells(backtest, d, have)
        w = w[
            w.index.get_level_values("origin")
            >= pd.Timestamp(cfg.diseases[d].dev_end or "1900-01-01")
        ]
        for m in have:
            if m == "ens_node_fm":
                rows.append([d, m, _fmt(rel_mae(w, m)), "1 (reference)"])
                continue
            p, lo, hi = bootstrap_ratio(w, m, "ens_node_fm", BLOCK_ORIGINS.get(d, 4), draws)
            rows.append([d, m, _fmt(rel_mae(w, m)), f"{_fmt(p, 2)} [{_fmt(lo, 2)}, {_fmt(hi, 2)}]"])
    lines += _table(rows, ["disease", "model", "test rel MAE", "ratio to ens_node_fm [95% CI]"])
    # physics in the ensemble
    pairs = []
    for d in diseases:
        full = seed_models(ablation, cfg, REFERENCE, d)
        direct = seed_models(ablation, cfg, "direct", d)
        if not full or not direct:
            continue
        s8 = ablation[ablation["disease"] == d]
        fm = backtest[
            (backtest["disease"] == d) & backtest["model"].isin(["chronos", "timesfm", "naive"])
        ]
        parts = [
            fm,
            seed_mean_rows(s8, full, "node_full"),
            seed_mean_rows(s8, direct, "node_direct"),
        ]
        allm = pd.concat(parts, ignore_index=True)
        wide_pt = allm.pivot_table(index=KEYS, columns="model", values="point")
        obs = allm.groupby(KEYS)["observed"].first()
        ens = {}
        for name, node in (("ens_full_fm", "node_full"), ("ens_direct_fm", "node_direct")):
            ens[name] = wide_pt[[node, "chronos", "timesfm"]].mean(axis=1, skipna=False)
        err = pd.DataFrame({k: (v - obs).abs() for k, v in ens.items()})
        for m in ("node_full", "node_direct", "chronos", "timesfm", "naive"):
            err[m] = (wide_pt[m] - obs).abs()
        err = err.dropna()
        err = err[
            err.index.get_level_values("origin")
            >= pd.Timestamp(cfg.diseases[d].dev_end or "1900-01-01")
        ]
        blk = BLOCK_ORIGINS.get(d, 4)
        for label, a, b in (
            ("ensemble with physics off / on", "ens_direct_fm", "ens_full_fm"),
            ("model alone: physics off / on (5-seed means)", "node_direct", "node_full"),
            ("ensemble with physics on / FM pair (Chronos, TimesFM mean)", "ens_full_fm", None),
        ):
            if b is None:
                err["fm_pair"] = (
                    (wide_pt[["chronos", "timesfm"]].mean(axis=1) - obs).abs().reindex(err.index)
                )
                b = "fm_pair"
            p, lo, hi = bootstrap_ratio(err, a, b, blk, draws)
            pairs.append(
                [
                    d,
                    label,
                    _fmt(rel_mae(err, a)),
                    _fmt(rel_mae(err, b)),
                    f"{_fmt(p, 2)} [{_fmt(lo, 2)}, {_fmt(hi, 2)}]",
                ]
            )
    if pairs:
        lines += [
            "",
            "Does the ensemble's gain need the physics? The 5-seed full model and the 5-seed"
            " no-physics model, each averaged with Chronos and TimesFM (equal weights):",
            "",
            *_table(pairs, ["disease", "comparison (test period)", "a", "b", "a / b [95% CI]"]),
        ]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--forecasts", type=Path, default=paths.REPO_ROOT / "reports/ablations/forecasts.csv.gz"
    )
    ap.add_argument(
        "--backtest", type=Path, default=paths.REPO_ROOT / "reports/backtest/forecasts.csv.gz"
    )
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = load_backtest_config()
    fc = load(args.forecasts)
    rows = summary(fc, cfg, args.draws)
    out_dir = args.out or args.forecasts.parent
    summary_frame(rows).to_csv(out_dir / "ablation_summary.csv", index=False, float_format="%.4g")
    diseases = list(cfg.diseases)
    lines = [
        "# Ablations",
        "",
        "Generated by `python -m epiforecast.evaluation.ablation_results` from"
        " `reports/ablations/forecasts.csv.gz`"
        " (ensemble section: `reports/backtest/forecasts.csv.gz`)."
        " Test period only (origins on or after each disease's dev_end), each comparison on its"
        " own common set. Relative MAE vs naive (< 1 beats naive). Ratios are the ablation's"
        " seed-averaged relative MAE over the full model's (> 1: switching the part off hurts),"
        " with 95% moving-block bootstrap intervals over origins; *worse in k/n* counts the seeds"
        " in which the ablation is worse than the full model trained from the same seed.",
        "",
        "## Every ablation against the full model",
        "",
        *main_table(rows, cfg),
        "",
        "## Each seed",
        "",
        *detail_table(rows),
        "",
    ]
    for d in diseases:
        for by in ("phase", "horizon"):
            t = breakdown(fc, cfg, d, ["full", "direct", "noinputs", "weather"], by)
            if t:
                lines += [f"### {d}: by {by} (test period, seed-averaged errors)", "", *t, ""]
    if args.backtest.is_file():
        bt = load(args.backtest)
        lines += [
            "## Ensemble vs each model alone",
            "",
            *ensemble_section(fc, bt, cfg, args.draws),
            "",
        ]
    out = out_dir / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

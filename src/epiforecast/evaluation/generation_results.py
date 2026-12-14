"""Tables for the generation-time check, generation-time-aware cross-disease transfer
(docs/decisions.md "Generation-time-aware transfer"): the dev choice between model-implied and
published generation times, then the test comparison of the chosen source with the plain
models, zero-shot (a disease never seen) and few-shot (dengue with 8 or 26 weeks of history).

Reads ``reports/generation_dev`` (``make gen-dev``), ``reports/generation`` (``make gen-test``)
and, for the few-shot references, ``reports/cross_disease``; writes
``reports/generation/RESULTS.md``.

    uv run python -m epiforecast.evaluation.generation_results
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import pandas as pd

from epiforecast import paths
from epiforecast.evaluation.config import load_backtest_config
from epiforecast.evaluation.cross_disease_results import (
    BLOCK_ORIGINS,
    _fmt,
    _table,
    bootstrap_ratio,
    rel_mae,
)
from epiforecast.evaluation.rigour import DISEASES, dev_cells, read, test_cells, wide
from epiforecast.physics_informed.generation import generation_weeks

REPORTS = paths.REPO_ROOT / "reports"
DEV_MODELS = (
    "xd_single",
    "xd_single_gtm",
    "xd_single_gtl",
    "xd_lodo",
    "xd_lodo_gtm",
    "xd_lodo_gtl",
    "xd_lodo_direct",
)
LABELS = {
    "xd_single": "plain ODE, trained on the disease",
    "xd_single_gtm": "+ generation time (model), trained on the disease",
    "xd_single_gtl": "+ generation time (published), trained on the disease",
    "xd_lodo": "plain ODE, never saw the disease",
    "xd_lodo_gtm": "+ generation time (model), never saw the disease",
    "xd_lodo_gtl": "+ generation time (published), never saw the disease",
    "xd_lodo_direct": "no physics, never saw the disease",
}


def _ci(t: tuple[float, float, float]) -> str:
    r, lo, hi = t
    return "-" if not pd.notna(r) else f"{r:.3f} [{lo:.2f}, {hi:.2f}]"


def dev_table(fc: pd.DataFrame) -> tuple[list[str], str]:
    cfg = load_backtest_config()
    rows, lodo = [], {}
    scores = {d: {} for d in DISEASES}  # type: dict[str, dict[str, float]]
    cells = {}
    for d in DISEASES:
        w = dev_cells(wide(fc, d, DEV_MODELS), cfg, d, "new")
        cells[d] = len(w)
        scores[d] = {m: rel_mae(w, m) for m in DEV_MODELS}
    for m in DEV_MODELS:
        vals = [scores[d][m] for d in DISEASES]
        mean = sum(vals) / len(vals)
        if m in ("xd_lodo_gtm", "xd_lodo_gtl"):
            lodo[m] = mean
        rows.append([LABELS[m], *(_fmt(v) for v in vals), _fmt(mean)])
    rows.append(["dev cells", *(str(cells[d]) for d in DISEASES), ""])
    choice = min(lodo, key=lambda k: lodo[k])
    return _table(rows, ["model", *DISEASES, "mean"]), choice


def test_tables(fc: pd.DataFrame, xd: pd.DataFrame, suffix: str, draws: int) -> list[str]:
    cfg = load_backtest_config()
    gs, gl = f"xd_single_gt{suffix}", f"xd_lodo_gt{suffix}"
    rel_rows, ratio_rows = [], []
    models = ["xd_single", gs, "xd_lodo", gl, "xd_lodo_direct"]
    pairs = (
        ("generation time / plain ODE, never saw it", gl, "xd_lodo"),
        ("generation time / no physics, never saw it", gl, "xd_lodo_direct"),
        ("plain ODE / no physics, never saw it", "xd_lodo", "xd_lodo_direct"),
        ("generation time / plain ODE, trained on it", gs, "xd_single"),
        ("never saw it / trained on it, generation time", gl, gs),
    )
    ratios: dict[str, list[str]] = {p[0]: [] for p in pairs}
    for d in DISEASES:
        w = test_cells(wide(fc, d, models), cfg, d)
        rel_rows.append([d, *(_fmt(rel_mae(w, m)) for m in models), str(len(w))])
        for label, a, b in pairs:
            ratios[label].append(_ci(bootstrap_ratio(w, a, b, BLOCK_ORIGINS[d], draws)))
    ratio_rows = [[k, *v] for k, v in ratios.items()]
    lines = ["Relative MAE vs naive (test):", ""]
    lines += _table(rel_rows, ["disease", *(LABELS.get(m, m) for m in models), "cells"])
    lines += ["", "Ratios (95% block-bootstrap intervals; < 1: the first is better):", ""]
    lines += _table(ratio_rows, ["comparison", *DISEASES])

    # few-shot, dengue: generation-time model as is vs the plain one, plus references
    few = pd.concat([fc, xd[xd["model"].str.match(r"xd_few\d+_(chronos|scratch)$")]])
    few_rows = []
    for h in (8, 26):
        ms = [f"xd_few{h}_zero", f"xd_few{h}_zero_gt{suffix}", f"xd_few{h}_chronos"]
        ms += [f"xd_few{h}_scratch"]
        w = test_cells(wide(few, "dengue", ms), cfg, "dengue")
        if not len(w):
            continue
        r = bootstrap_ratio(w, ms[1], ms[0], BLOCK_ORIGINS["dengue"], draws)
        few_rows.append([str(h), *(_fmt(rel_mae(w, m)) for m in ms), _ci(r), str(len(w))])
    lines += ["", "Few-shot dengue (pretrained on COVID and flu, used as is; test):", ""]
    lines += _table(
        few_rows,
        [
            "weeks of dengue history",
            "plain ODE",
            "+ generation time",
            "Chronos",
            "from scratch",
            "generation time / plain ODE",
            "cells",
        ],
    )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--draws", type=int, default=1000)
    args = ap.parse_args(argv)
    lines = ["# Generation-time-aware cross-disease transfer", ""]
    t = {s: generation_weeks(s) for s in ("model", "literature")}
    lines += ["Generation times (days):", ""]
    lines += _table(
        [[s, *(f"{t[s][d] * 7:.1f}" for d in DISEASES)] for s in t], ["source", *DISEASES]
    )
    dev = read(REPORTS / "generation_dev/forecasts.csv.gz")
    table, choice = dev_table(dev)
    suffix = choice[-1]
    lines += ["", "## Dev period: choosing the source (mean leave-one-out score)", ""]
    lines += [*table, "", f"Chosen: **{LABELS[choice]}**.", ""]
    path = REPORTS / "generation/forecasts.csv.gz"
    if path.is_file():
        lines += ["## Test period", ""]
        xd = read(REPORTS / "cross_disease/forecasts.csv.gz")
        lines += test_tables(read(path), xd, suffix, args.draws)
    out = REPORTS / "generation/RESULTS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

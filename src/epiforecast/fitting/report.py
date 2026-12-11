"""Markdown report and figures for the Step 2 physics-only fits (matplotlib imported lazily)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OBSERVED = "#6b6b6b"  # neutral: the data
FIT = "#257de0"  # categorical slot 1: in-window fit
FORECAST = "#f47230"  # categorical slot 2: out-of-window forecast (also dashed)


def plot_disease(series: pd.DataFrame, disease: str, windows: list[str], out: Path) -> Path:
    """Small multiples: one row per location; observed weekly counts with the fits of the
    given windows (solid) and their 4-week forecasts (dashed). Log y axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = series[(series["disease"] == disease) & (series["window"].isin(windows))]
    locs = sorted(s["location"].unique())
    fig, axes = plt.subplots(
        len(locs), 1, figsize=(10, 2.1 * len(locs) + 0.6), sharex=True, squeeze=False
    )
    for ax, loc in zip(axes[:, 0], locs, strict=True):
        sl = s[s["location"] == loc]
        obs = sl.drop_duplicates("week_start").sort_values("week_start")
        ax.plot(
            obs["week_start"],
            obs["observed"].clip(lower=1),
            ".",
            ms=3,
            color=OBSERVED,
            label="observed",
        )
        for i, (_, g) in enumerate(sl.groupby("window", sort=False)):
            fit = g[g["kind"] == "fit"]
            fc = g[g["kind"] == "forecast"]
            ax.plot(
                fit["week_start"],
                fit["predicted"].clip(lower=1),
                "-",
                lw=1.6,
                color=FIT,
                label="fit" if i == 0 else None,
            )
            if len(fc):
                xs = pd.concat([fit["week_start"].iloc[-1:], fc["week_start"]])
                ys = pd.concat([fit["predicted"].iloc[-1:], fc["predicted"]]).clip(lower=1)
                ax.plot(
                    xs,
                    ys,
                    "--",
                    lw=1.4,
                    color=FORECAST,
                    label="4-week forecast" if i == 0 else None,
                )
        ax.set_yscale("log")
        ax.set_ylabel(loc, rotation=0, ha="right", va="center", fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False, ncol=3)
    fig.suptitle(
        f"{disease}: weekly counts (log scale), physics-only fits", fontsize=11, x=0.01, ha="left"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def _skill(t: pd.DataFrame) -> pd.Series:
    """Forecast MAE / naive MAE per row (< 1 = better than carrying the last value)."""
    return t["fc_mae"] / t["naive_mae"].replace(0, np.nan)


def _ok(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["error"].isna()] if "error" in table.columns else table


def summary_by_disease(table: pd.DataFrame) -> pd.DataFrame:
    t = _ok(table)
    t = t.assign(
        kind=np.where(t["window"].str.startswith("r"), "rolling", "multi-season"), skill=_skill(t)
    )
    g = t.groupby(["disease", "kind"])
    return pd.DataFrame(
        {
            "fits": g.size(),
            "median_r2_log": g["r2_log"].median(),
            "median_rel_mae": g["rel_mae"].median(),
            "median_fc_vs_naive": g["skill"].median(),
            "share_beats_naive": g["skill"].apply(lambda s: float((s.dropna() < 1).mean())),
        }
    ).reset_index()


def write_report(
    table: pd.DataFrame,
    series: pd.DataFrame,
    out_md: Path,
    *,
    fig_dir: Path | None = None,
    header: str = "",
) -> Path:
    fig_dir = fig_dir or out_md.parent / "figures"
    lines = ["# Step 2: physics-only fits", ""]
    if header:
        lines += [header, ""]
    summ = summary_by_disease(table)
    lines += [
        "## Summary",
        "",
        "`r2_log`: R² of log1p weekly counts inside the window. `rel_mae`: in-window MAE / mean "
        "count. `fc vs naive`: MAE of the 4-week out-of-window forecast divided by the MAE of "
        "repeating the window's last value (< 1 beats naive). Medians over fits.",
        "",
        "| disease | windows | fits | median r2_log | median rel_mae | median fc vs naive "
        "| share beating naive |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in summ.iterrows():
        lines.append(
            f"| {r['disease']} | {r['kind']} | {r['fits']} | {_fmt(r['median_r2_log'])} | "
            f"{_fmt(r['median_rel_mae'])} | {_fmt(r['median_fc_vs_naive'])} | "
            f"{_fmt(r['share_beats_naive'], 2)} |"
        )
    lines.append("")
    if "error" in table.columns and table["error"].notna().any():
        lines += ["## Skipped windows", ""]
        for _, r in table[table["error"].notna()].iterrows():
            lines.append(f"- {r['disease']} {r['location']} {r['window']}: {r['error']}")
        lines.append("")
    for disease in sorted(table["disease"].unique()):
        t = _ok(table)
        t = t[t["disease"] == disease]
        pcols = [c for c in t.columns if c.startswith("p_") and t[c].notna().any()]
        lines += [f"## {disease}", ""]
        wins = list(dict.fromkeys(t["window"]))
        groups = {
            "rolling": [w for w in wins if w.startswith("r")],
            "multi-season": [w for w in wins if not w.startswith("r")],
        }
        for kind, ws in groups.items():
            if not ws:
                continue
            fig = plot_disease(series, disease, ws, fig_dir / f"{disease}_{kind}.png")
            rel = fig.relative_to(out_md.parent)
            lines += [f"![{disease} {kind} fits]({rel.as_posix()})", ""]
        head = [
            "location",
            "window",
            "n_ok",
            *[c[2:] for c in pcols],
            "R0",
            "r2_log",
            "rel_mae",
            "fc vs naive",
        ]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for _, r in t.iterrows():
            naive = r.get("naive_mae", math.nan)
            skill = r["fc_mae"] / naive if naive and math.isfinite(naive) else math.nan
            cells = [
                r["location"],
                r["window"],
                _fmt(r["n_ok"]),
                *[_fmt(r[c]) for c in pcols],
                _fmt(r.get("r0")),
                _fmt(r["r2_log"]),
                _fmt(r["rel_mae"]),
                _fmt(skill),
            ]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
        lines.append("")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md

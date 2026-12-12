"""Turn backtest point forecasts into scored tables, a markdown report and figures."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.evaluation.backtest import ok_history
from epiforecast.evaluation.config import BacktestConfig
from epiforecast.evaluation.intervals import add_intervals, level_name
from epiforecast.evaluation.metrics import common_set, location_mae, score, summarize
from epiforecast.evaluation.phases import PHASES, label_panel

OBSERVED = "#6b6b6b"
MODEL_COLORS = {
    "naive": "#9a9a9a",
    "seasonal_naive": "#2a9d8f",
    "physics": "#f47230",
    "lightgbm": "#3a6ea5",
    "lstm": "#8e5ea2",
    "patchtst": "#c44e52",
    "chronos": "#55a868",
    "timesfm": "#d4a017",
    "neural_ode": "#1b1b1b",
    "pinn": "#a0522d",
    "pinn_extrap": "#d2a679",
    # Step 6: the tuned neural ODE and the headline ensembles
    "neural_ode_tuned": "#e7298a",
    "ens_fm": "#7fbf7b",
    "ens_node_fm": "#1f78b4",
}
MODEL_ORDER = list(MODEL_COLORS)
EXAMPLE_MODELS = ["naive", "physics", "lightgbm", "chronos", "neural_ode"]  # example figure
# Step 6 summary: cells reported for the weak spots found in Step 5
WEAK_SPOTS = (("covid", "growth"), ("flu", "peak"))


def evaluate(forecasts: pd.DataFrame, panel: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """Intervals, scores and wave-phase labels for every forecast row."""
    lag = cfg.reporting_lag_weeks
    fc = add_intervals(forecasts, cfg.intervals, lag_weeks=lag)
    hist = ok_history(panel)
    scored = score(fc, hist, cfg.intervals.levels, lag_weeks=lag)
    phases = label_panel(hist, cfg.phases)
    return scored.merge(phases, on=["disease", "location", "target_week"], how="left")


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}g}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def _md_table(df: pd.DataFrame, cols: Sequence[str], headers: Sequence[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _model_rank(model: str) -> tuple[int, int, str]:
    """Built-in models in MODEL_ORDER, then Step 6 variants, then ensembles (by name)."""
    if model in MODEL_ORDER and not model.startswith(("neural_ode_", "ens_")):
        return (0, MODEL_ORDER.index(model), "")
    return (2 if model.startswith("ens_") else 1, 0, model)


def _sort_models(df: pd.DataFrame) -> pd.DataFrame:
    ranks = sorted(set(df["model"]), key=_model_rank)
    order = {m: i for i, m in enumerate(ranks)}
    return (
        df.assign(_o=df["model"].map(order))
        .sort_values([c for c in ["disease", "phase", "horizon"] if c in df.columns] + ["_o"])
        .drop(columns="_o")
    )


def _style(ax: Any) -> None:
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)


def _legend(axes: Any, **kwargs: Any) -> None:
    """One legend on the first panel with every label used in any panel."""
    seen: dict[str, Any] = {}
    for ax in np.ravel(axes):
        for h, lab in zip(*ax.get_legend_handles_labels(), strict=True):
            seen.setdefault(lab, h)
    if seen:
        np.ravel(axes)[0].legend(list(seen.values()), list(seen), frameon=False, **kwargs)


def plot_horizon(summary: pd.DataFrame, out: Path) -> Path:
    """MASE by horizon, one panel per disease, one line per model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    diseases = list(dict.fromkeys(summary["disease"]))
    fig, axes = plt.subplots(1, len(diseases), figsize=(3.6 * len(diseases), 3.0), squeeze=False)
    for ax, d in zip(axes[0], diseases, strict=True):
        s = summary[summary["disease"] == d]
        for m in MODEL_ORDER:
            sm = s[s["model"] == m].sort_values("horizon")
            if sm.empty:
                continue
            ax.plot(sm["horizon"], sm["mase"], "-o", ms=4, lw=1.8, color=MODEL_COLORS[m], label=m)
        ax.set_title(d, fontsize=10, loc="left")
        ax.set_xticks(sorted(s["horizon"].unique()))
        ax.set_xlabel("weeks ahead", fontsize=9)
        ax.set_ylim(bottom=0)
        _style(ax)
    axes[0, 0].set_ylabel("MASE (lower is better)", fontsize=9)
    _legend(axes, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_phase(phase_summary: pd.DataFrame, out: Path) -> Path:
    """Relative MAE vs naive by wave phase (all horizons), one panel per disease."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = phase_summary[phase_summary["model"] != "naive"]
    diseases = list(dict.fromkeys(phase_summary["disease"]))
    fig, axes = plt.subplots(1, len(diseases), figsize=(4.6 * len(diseases), 3.2), squeeze=False)
    for ax, d in zip(axes[0], diseases, strict=True):
        sd = s[s["disease"] == d]
        models = [m for m in MODEL_ORDER if m in set(sd["model"])]
        x = np.arange(len(PHASES))
        width = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            sm = sd[sd["model"] == m].set_index("phase").reindex(PHASES)
            ax.bar(x + i * width, sm["rel_mae"], width, color=MODEL_COLORS[m], label=m)
        ax.axhline(1.0, color="#333333", lw=0.8, ls="--")
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(PHASES, fontsize=8)
        ax.set_title(d, fontsize=10, loc="left")
        _style(ax)
    axes[0, 0].set_ylabel("MAE / naive MAE", fontsize=9)
    _legend(axes, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_examples(
    scored: pd.DataFrame, panel_hist: pd.DataFrame, picks: Sequence[tuple[str, str]], out: Path
) -> Path:
    """Observed counts with each model's 4-week-ahead forecasts and the physics model's
    95% interval, one row per (disease, location) pick. Log y axis."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = int(scored["horizon"].max())
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.3 * len(picks) + 0.4), squeeze=False)
    for ax, (d, loc) in zip(axes[:, 0], picks, strict=True):
        s = scored[
            (scored["disease"] == d) & (scored["location"] == loc) & (scored["horizon"] == h)
        ]
        if s.empty:
            continue
        t0, t1 = s["target_week"].min(), s["target_week"].max()
        obs = panel_hist[
            (panel_hist["disease"] == d)
            & (panel_hist["location"] == loc)
            & panel_hist["week_start"].between(t0, t1)
        ]
        ax.plot(
            obs["week_start"],
            obs["target"].clip(lower=1),
            ".",
            ms=2.5,
            color=OBSERVED,
            label="observed",
        )
        phys = s[s["model"] == "physics"].sort_values("target_week")
        if "lo_95" in phys and phys["lo_95"].notna().any():
            ax.fill_between(
                phys["target_week"],
                phys["lo_95"].clip(lower=1),
                phys["hi_95"].clip(lower=1),
                color=MODEL_COLORS["physics"],
                alpha=0.15,
                lw=0,
                label="physics 95% interval",
            )
        for m in EXAMPLE_MODELS:
            sm = s[s["model"] == m].sort_values("target_week")
            if sm.empty:
                continue
            ax.plot(
                sm["target_week"],
                sm["point"].clip(lower=1),
                "-",
                lw=1.1,
                color=MODEL_COLORS[m],
                label=f"{m} ({h} wk ahead)",
            )
        ax.set_yscale("log")
        ax.set_ylabel(f"{d}\n{loc}", rotation=0, ha="right", va="center", fontsize=9)
        _style(ax)
    _legend(axes, loc="upper left", fontsize=7, ncol=4)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def _period_table(common: pd.DataFrame, cfg: BacktestConfig, levels: Sequence[float]) -> str | None:
    """Markdown table of relative MAE per disease and model on the dev and test periods."""
    dev_end = {d: dc.dev_end for d, dc in cfg.diseases.items() if dc.dev_end is not None}
    c = common[common["disease"].isin(list(dev_end))].copy()
    if c.empty:
        return None
    ends = c["disease"].map({d: pd.Timestamp(v) for d, v in dev_end.items()})
    c["period"] = np.where(pd.to_datetime(c["origin"]) < ends, "dev", "test")
    s = summarize(c, ["disease", "period"], levels)
    wide = s.pivot_table(index=["disease", "model"], columns="period", values="rel_mae")
    n = s.pivot_table(index=["disease", "model"], columns="period", values="n")
    wide = wide.join(n, rsuffix="_n").reset_index()
    for col in ("dev", "test", "dev_n", "test_n"):
        if col not in wide:
            wide[col] = np.nan
    wide = _sort_models(wide)
    return _md_table(
        wide,
        ["disease", "model", "dev_n", "dev", "test_n", "test"],
        ["disease", "model", "dev forecasts", "dev rel. MAE", "test forecasts", "test rel. MAE"],
    )


def _with_period(common: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """`common` with a ``period`` column: dev (origin before dev_end) or test."""
    ends = {d: pd.Timestamp(dc.dev_end) for d, dc in cfg.diseases.items() if dc.dev_end}
    c = common.copy()
    end = c["disease"].map(ends)
    c["period"] = np.where(end.notna() & (pd.to_datetime(c["origin"]) < end), "dev", "test")
    return c


def step6_tables(common: pd.DataFrame, cfg: BacktestConfig, levels: Sequence[float]) -> str:
    """Markdown: relative MAE of every model per disease on all origins and on the test
    period (one row per model), then the same for the Step 5 weak spots (COVID growth, flu
    peaks)."""
    c = _with_period(common, cfg)
    diseases = [d for d in cfg.diseases if d in set(c["disease"])]
    out = []
    for title, sub in (
        ("All phases", c),
        *(
            (f"{d} {ph}", c[(c["disease"] == d) & (c["phase"] == ph)])
            for d, ph in WEAK_SPOTS
            if d in diseases
        ),
    ):
        if sub.empty:
            continue
        ds = [d for d in diseases if d in set(sub["disease"])]
        all_ = summarize(sub, ["disease"], levels).assign(period="all")
        test = summarize(sub[sub["period"] == "test"], ["disease"], levels).assign(period="test")
        t = pd.concat([all_, test], ignore_index=True)
        wide = t.pivot_table(index="model", columns=["disease", "period"], values="rel_mae")
        cols = [(d, p) for d in ds for p in ("all", "test") if (d, p) in wide.columns]
        wide = wide.reindex(columns=cols).reset_index()
        wide.columns = ["model", *[f"{d} {p}" for d, p in cols]]
        wide = _sort_models(wide)
        heads = ["model", *[f"{d} {p}" for d, p in cols]]
        out += [f"**{title}** (relative MAE vs naive; *test* = origins after dev_end)", ""]
        out += [_md_table(wide, heads, heads), ""]
    return "\n".join(out)


def write_report(
    scored: pd.DataFrame,
    panel: pd.DataFrame,
    cfg: BacktestConfig,
    out_dir: Path,
    *,
    header: str = "",
    figures: bool = True,
) -> Path:
    levels = cfg.intervals.levels
    names = [level_name(lv) for lv in levels]
    common = common_set(scored)
    by_h = _sort_models(summarize(common, ["disease", "horizon"], levels))
    by_phase = _sort_models(
        summarize(common[common["phase"].notna()], ["disease", "phase"], levels)
    )
    overall = _sort_models(summarize(common, ["disease"], levels))
    by_h.to_csv(out_dir / "summary_by_horizon.csv", index=False, float_format="%.6g")
    by_phase.to_csv(out_dir / "summary_by_phase.csv", index=False, float_format="%.6g")

    cov_cols = [f"cov_{n}" for n in names]
    cov_heads = [f"{n}% cov." for n in names]
    lines = ["# Rolling-origin backtest (Steps 3 to 6)", ""]
    if header:
        lines += [header, ""]
    lines += [
        "## Setup",
        "",
        f"- Horizons 1 to {cfg.horizons} weeks; horizon 1 is the week that starts on the origin "
        "(a Monday). At each origin a model sees only weeks that ended before it "
        f"(`filter_as_of`, reporting lag {cfg.reporting_lag_weeks} weeks).",
        "- Models: `naive` (last observed value), `seasonal_naive` (same week last year; flu "
        "and dengue), `physics` (the Step 2 model refitted at every origin on the last "
        "12 (COVID) or 52 (flu, dengue) weeks, then run forward).",
        "- Step 4 baselines, global per disease (one model for all its countries): `lightgbm`, "
        "`lstm` and `patchtst` are trained from scratch on log1p counts relative to the last "
        "observed value, on every country's as-of history at the first origin of each block of "
        f"{', '.join(f'{d} {dc.refit_weeks}' for d, dc in cfg.diseases.items())} weeks, with "
        "input windows of "
        f"{', '.join(f'{d} {dc.context_weeks}' for d, dc in cfg.diseases.items())} weeks; "
        f"`chronos` ({cfg.zero_shot.chronos_checkpoint}) and `timesfm` "
        f"({cfg.zero_shot.timesfm_checkpoint}) are pretrained foundation models used zero-shot "
        "(median forecast from up to "
        f"{cfg.zero_shot.context_weeks} weeks of raw as-of counts). No Step 4 model uses "
        "covariates.",
        "- Step 5 physics-informed models: `neural_ode` (main model) is the disease's "
        "compartment ODE with beta(t) = NN(inputs), global per disease, retrained in the same "
        "blocks and trained through the ODE solver on the same loss; its inputs are the as-of "
        "case window, the disease's covariates up to the origin (COVID stringency and "
        "vaccination, flu temperature, dengue temperature and rainfall) and, for flu and "
        "dengue, the time of year. `pinn` and `pinn_extrap` are the reference: a "
        "physics-informed network fitted per location and origin on the same window as "
        "`physics`; `pinn` runs the ODE on from its end state with beta held, `pinn_extrap` "
        "evaluates the network past the window.",
        "- MASE: absolute error / in-sample MAE of the one-week naive forecast, using the "
        "location's history before the origin. Relative MAE: geometric mean over locations of "
        "MAE / naive MAE (< 1 beats naive). Beats naive: share of forecasts with a smaller "
        "absolute error than naive.",
        f"- Intervals ({', '.join(n + '%' for n in names)}): quantiles of past log errors of "
        f"the same model, disease and horizon, from target weeks observed before the origin "
        f"(last {cfg.intervals.calibration_weeks} weeks, at least "
        f"{cfg.intervals.min_errors} errors). Coverage should match the nominal level.",
        "- Models are compared on a common set: the (location, origin, horizon) cells where "
        "every model of the disease has a forecast and the target week was observed.",
        "",
        "| disease | locations | origins | step (weeks) | first origin | last origin |",
        "|---|---|---:|---:|---|---|",
    ]
    for d, dc in cfg.diseases.items():
        if d not in set(scored["disease"]):
            continue
        cut = dc.origins.cutoffs()
        locs = sorted(scored[scored["disease"] == d]["location"].unique())
        lines.append(
            f"| {d} | {', '.join(locs)} | {len(cut)} | {dc.origins.step} | "
            f"{cut[0].date()} | {cut[-1].date()} |"
        )
    lines += ["", "## Overall (all horizons)", ""]
    lines.append(
        _md_table(
            overall,
            ["disease", "model", "n", "mase", "rel_mae", "beats_naive", *cov_cols],
            ["disease", "model", "forecasts", "MASE", "rel. MAE", "beats naive", *cov_heads],
        )
    )
    periods = _period_table(common, cfg, levels)
    if periods is not None:
        lines += [
            "",
            "## Development and test periods (all horizons)",
            "",
            "Step 5 and Step 6 settings were chosen on the development period only (origins "
            "before "
            + ", ".join(
                f"{d} {dc.dev_end}" for d, dc in cfg.diseases.items() if dc.dev_end is not None
            )
            + "); the test period is untouched by those choices. Relative MAE vs naive:",
            "",
            periods,
        ]
    if any(m.startswith(("neural_ode_", "ens_")) for m in set(common["model"])):
        lines += [
            "",
            "## Step 6 summary",
            "",
            "Every model, including the Step 6 neural ODE variants (`neural_ode_*`) and "
            "ensembles (`ens_*`), on the same common set. See docs/decisions.md (Step 6) for "
            "what each variant changes and how the final settings were chosen.",
            "",
            step6_tables(common, cfg, levels),
        ]
        if (out_dir / "figures" / "beta_before_after.png").is_file():
            lines += [
                "Learned transmission rate beta(t) of the Step 5 and the tuned neural ODE for "
                "Brazil, week by week, from models trained at each disease's last training "
                "origin (`make beta-figure`; seed 0 of the tuned model):",
                "",
                "![beta before and after](figures/beta_before_after.png)",
            ]
    lines += ["", "## By horizon", ""]
    if figures:
        plot_horizon(by_h, out_dir / "figures" / "mase_by_horizon.png")
        lines += ["![MASE by horizon](figures/mase_by_horizon.png)", ""]
    lines.append(
        _md_table(
            by_h,
            ["disease", "horizon", "model", "n", "mase", "rel_mae", "beats_naive", *cov_cols],
            ["disease", "h", "model", "forecasts", "MASE", "rel. MAE", "beats naive", *cov_heads],
        )
    )
    lines += [
        "",
        "## By wave phase (all horizons)",
        "",
        "Phase of the target week, from the smoothed observed series (see "
        "`epiforecast/evaluation/phases.py`): **growth**, **peak** (±1 week of a local "
        "maximum), **decline**, **low** (< 10% of the local wave height). Labels look at the "
        "whole series and are used only to slice scores, never as inputs.",
        "",
    ]
    if figures:
        plot_phase(by_phase, out_dir / "figures" / "rel_mae_by_phase.png")
        lines += ["![relative MAE by phase](figures/rel_mae_by_phase.png)", ""]
    lines.append(
        _md_table(
            by_phase,
            ["disease", "phase", "model", "n", "mase", "rel_mae", "beats_naive", *cov_cols],
            [
                "disease",
                "phase",
                "model",
                "forecasts",
                "MASE",
                "rel. MAE",
                "beats naive",
                *cov_heads,
            ],
        )
    )

    lines += ["", "## Forecasts that could not be made", ""]
    per_origin = scored.drop_duplicates(["disease", "location", "model", "origin"])
    failed = per_origin[per_origin["point"].isna()]
    lines.append(
        f"{len(failed)} of {len(per_origin)} (model, location, origin) forecasts are missing. "
        "Every model is scored only where all models of the disease have a forecast "
        "(common set), so a missing forecast removes that cell for all of them."
    )
    lines.append("")
    reason = (
        failed["note"]
        .astype(str)
        .str.replace(r"^\w+ [\w-]*: ", "", regex=True)
        .str.replace(r"\d+ (usable |training )?(weeks|windows)(?! before)", "few \\2", regex=True)
        .str.replace(r"\d{4}-\d{2}-\d{2}", "<date>", regex=True)
    )
    counts = failed.assign(reason=reason).groupby(["disease", "model", "reason"]).size()
    for row in counts.reset_index(name="n").itertuples(index=False):
        lines.append(f"- {row.disease} {row.model}: {row.n} x {row.reason}")

    lines += ["", "## MAE in counts by location (horizons 1 and 4)", ""]
    lm = location_mae(common)
    models_present = [m for m in MODEL_ORDER if m in lm.columns]
    hs = sorted({1, cfg.horizons})
    lines.append(
        _md_table(
            lm[lm["horizon"].isin(hs)],
            ["disease", "location", "horizon", *models_present],
            ["disease", "location", "h", *models_present],
        )
    )
    if figures:
        hist = ok_history(panel)
        picks = [(d, "BRA") for d in cfg.diseases if d in set(scored["disease"])]
        plot_examples(scored, hist, picks, out_dir / "figures" / "examples_bra.png")
        lines += [
            "",
            "## Example: Brazil, 4 weeks ahead",
            "",
            f"Lines: {', '.join(m for m in EXAMPLE_MODELS)} (all models are in the tables).",
            "",
            "![Brazil 4-week-ahead forecasts](figures/examples_bra.png)",
        ]
    path = out_dir / "README.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path

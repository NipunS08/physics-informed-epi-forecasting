"""Figures for the paper (``docs/paper/figures``), drawn from the committed result tables only, so
every number in a figure is the number in the matching table.

    uv run python -m epiforecast.evaluation.paper_figures      (make paper-figures)

Reads ``reports/backtest/README.md`` (dev/test table), ``reports/ablations/ablation_summary.csv``,
``reports/generation/RESULTS.md`` and ``reports/rigour/RESULTS.md``; copies the beta(t) figure of
the ablations. Writes PDF (vector) figures.
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import pandas as pd

from epiforecast import paths

REPORTS = paths.REPO_ROOT / "reports"
OUT = paths.REPO_ROOT / "docs/paper/figures"
DISEASES = {"covid": "COVID-19", "flu": "Influenza", "dengue": "Dengue"}

# one hue per model family (validated categorical slots), gray for every reference model
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#3d3d3d"


def md_tables(text: str) -> list[pd.DataFrame]:
    """Every pipe table of a markdown document, cells as strings."""
    tables, block = [], []
    for line in [*text.splitlines(), ""]:
        if line.startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif block:
            if len(block) > 2:
                tables.append(pd.DataFrame(block[2:], columns=block[0]))
            block = []
    return tables


def table_with(text: str, *columns: str) -> pd.DataFrame:
    for t in md_tables(text):
        if all(c in t.columns for c in columns):
            return t
    raise KeyError(columns)


def ci(cell: str) -> tuple[float, float, float]:
    """'1.02 [0.98, 1.05]' -> (1.02, 0.98, 1.05)."""
    m = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", cell)
    if not m:
        raise ValueError(cell)
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def _style(ax) -> None:  # type: ignore[no-untyped-def]
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdbdbd")
    ax.tick_params(colors=INK, labelsize=8, length=0)
    ax.grid(axis="x", color="#ececec", lw=0.6)
    ax.set_axisbelow(True)


ACCURACY_MODELS = {
    "physics": ("Physics only (refitted)", GRAY),
    "pinn": ("PINN", GRAY),
    "patchtst": ("PatchTST", GRAY),
    "lstm": ("LSTM", GRAY),
    "lightgbm": ("LightGBM", GRAY),
    "timesfm": ("TimesFM 2.5 (zero-shot)", ORANGE),
    "chronos": ("Chronos-3 (zero-shot)", ORANGE),
    "neural_ode": ("Neural ODE (base)", BLUE),
    "neural_ode_tuned": ("Neural ODE (tuned)", BLUE),
    "ens_fm": ("Chronos + TimesFM", AQUA),
    "ens_node_fm": ("Neural ODE + Chronos + TimesFM", AQUA),
}


def fig_accuracy(out: Path) -> Path:
    import matplotlib.pyplot as plt

    t = table_with((REPORTS / "backtest/README.md").read_text(), "test rel. MAE", "dev rel. MAE")
    t["test"] = t["test rel. MAE"].astype(float)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
    names = list(ACCURACY_MODELS)
    for ax, (d, label) in zip(axes, DISEASES.items(), strict=True):
        s = t[t["disease"] == d].set_index("model")["test"]
        for i, m in enumerate(names):
            if m not in s:
                continue
            v = s[m]
            color = ACCURACY_MODELS[m][1]
            ax.plot([1, v], [i, i], color="#dddddd", lw=1.2, zorder=1)
            ax.scatter([min(v, 2.2)], [i], s=36, color=color, zorder=3, edgecolor="white", lw=1)
            ax.text(min(v, 2.2) + 0.04, i, f"{v:.2f}", va="center", fontsize=7, color=INK)
        ax.axvline(1, color=INK, lw=0.8)
        ax.set_xlim(0.55, 2.45)
        ax.set_title(label, fontsize=9, loc="left", color=INK)
        ax.set_xlabel("test relative MAE (naive = 1, lower is better)", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(names)), [ACCURACY_MODELS[m][0] for m in names])
    axes[0].invert_yaxis()
    fig.tight_layout()
    return _save(fig, out / "accuracy.pdf")


ABLATION_LABELS = {
    "direct": "physics off (same net, no ODE)",
    "noinputs": "all inputs off",
    "weather": "weather removed (COVID: added)",
    "nocal": "time of year off",
    "nostringency": "stringency off",
    "novax": "vaccination off",
    "noembed": "country vector off",
    "c3": "trained on 3 countries",
    "c1": "trained on 1 country",
}


def fig_ablations(out: Path) -> Path:
    import matplotlib.pyplot as plt

    s = pd.read_csv(REPORTS / "ablations/ablation_summary.csv")
    s = s[s["ablation"] != "full"]
    names = list(ABLATION_LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, (d, label) in zip(axes, DISEASES.items(), strict=True):
        r = s[s["disease"] == d].set_index("ablation")
        for i, a in enumerate(names):
            if a not in r.index:
                continue
            row = r.loc[a]
            color = BLUE if a == "direct" else INK
            ax.plot([row["ratio_lo"], row["ratio_hi"]], [i, i], color=color, lw=1.6)
            ax.scatter([row["ratio_to_full"]], [i], s=30, color=color, zorder=3)
        ax.axvline(1, color=GRAY, lw=0.8, ls="--")
        ax.set_title(label, fontsize=9, loc="left", color=INK)
        ax.set_xlabel("error ratio, ablation / full model", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(names)), [ABLATION_LABELS[a] for a in names])
    axes[0].invert_yaxis()
    fig.tight_layout()
    return _save(fig, out / "ablations.pdf")


def fig_transfer(out: Path) -> Path:
    import matplotlib.pyplot as plt

    text = (REPORTS / "generation/RESULTS.md").read_text()
    t = table_with(text, "plain ODE, trained on the disease", "no physics, never saw the disease")
    cols = {
        "plain ODE, trained on the disease": ("trained on the disease", INK),
        "plain ODE, never saw the disease": ("never saw it: ODE", BLUE),
        "+ generation time (model), never saw the disease": (
            "never saw it: ODE + generation time",
            AQUA,
        ),
        "no physics, never saw the disease": ("never saw it: no physics", ORANGE),
    }
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for i, d in enumerate(DISEASES):
        row = t[t["disease"] == d].iloc[0]
        for j, (c, (lab, color)) in enumerate(cols.items()):
            y = i + (j - 1.5) * 0.18
            v = float(row[c])
            ax.plot([1, v], [y, y], color="#dddddd", lw=1.2, zorder=1)
            ax.scatter([v], [y], s=30, color=color, zorder=3, label=lab if i == 0 else None)
    ax.axvline(1, color=INK, lw=0.8)
    ax.set_yticks(range(3), list(DISEASES.values()))
    ax.invert_yaxis()
    ax.set_xlabel("test relative MAE (naive = 1, lower is better)", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    _style(ax)
    fig.tight_layout()
    return _save(fig, out / "transfer.pdf")


LAG_MODELS = {
    "naive": ("naive", GRAY),
    "chronos": ("Chronos", ORANGE),
    "neural_ode_tuned": ("neural ODE", BLUE),
    "ens_node_fm": ("ensemble", AQUA),
}


def fig_lag(out: Path) -> Path:
    import matplotlib.pyplot as plt

    text = (REPORTS / "rigour/RESULTS.md").read_text()
    head = "MAE relative to the lag-0 naive forecast"
    t = table_with(text[text.index(head) :], "lag 0", "lag 1", "lag 2")
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, (d, label) in zip(axes, DISEASES.items(), strict=True):
        r = t[t["disease"] == d].set_index("model")
        ends = []
        for m, (lab, color) in LAG_MODELS.items():
            v = r.loc[m, ["lag 0", "lag 1", "lag 2"]].astype(float).to_numpy()
            ax.plot([0, 1, 2], v, color=color, lw=2, marker="o", ms=4)
            ends.append((float(v[-1]), lab))
        label_ys = _spread([y for y, _ in ends], 0.065)
        for y, (_, lab) in zip(label_ys, ends, strict=True):
            ax.text(2.08, y, lab, fontsize=7, va="center", color=INK)
        ax.set_xticks([0, 1, 2], ["0", "1", "2"])
        ax.set_xlim(-0.1, 2.75)
        ax.set_xlabel("reporting lag (weeks withheld)", fontsize=8, color=INK)
        ax.set_title(label, fontsize=9, loc="left", color=INK)
        _style(ax)
        ax.grid(axis="y", color="#ececec", lw=0.6)
    axes[0].set_ylabel("MAE / lag-0 naive MAE", fontsize=8, color=INK)
    fig.tight_layout()
    return _save(fig, out / "lag.pdf")


def _spread(ys: list[float], gap: float) -> list[float]:
    """Label positions near ``ys`` that are at least ``gap`` apart (order kept)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for k in range(1, len(order)):
        lo, hi = order[k - 1], order[k]
        out[hi] = max(out[hi], out[lo] + gap)
    return out


def _save(fig, path: Path) -> Path:  # type: ignore[no-untyped-def]
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    for f in (fig_accuracy, fig_ablations, fig_transfer, fig_lag):
        print("wrote", f(args.out))
    beta = args.out / "beta_key.png"
    shutil.copyfile(REPORTS / "ablations/figures/beta_key.png", beta)
    print("wrote", beta)


if __name__ == "__main__":
    main()

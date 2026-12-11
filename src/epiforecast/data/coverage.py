"""Coverage report: which countries have usable data for which diseases (subtask 1.14)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.config.schema import DiseaseConfig
from epiforecast.data.cache import RawCache
from epiforecast.data.schema import coerce_observations
from epiforecast.data.sources import SOURCE_REGISTRY
from epiforecast.data.sources import flunet as flunet_mod
from epiforecast.data.sources.owid_covid import LOADER as OWID
from epiforecast.data.weekly import latest_complete_week

DISEASES = ("covid", "flu", "dengue")


def _longest_run(flags: np.ndarray) -> int:
    best = cur = 0
    for bad in flags:
        cur = cur + 1 if bad else 0
        best = max(best, cur)
    return best


def coverage_table(observations: pd.DataFrame) -> pd.DataFrame:
    """One row per (location, disease): first_week, last_week, n_weeks, n_ok, missing_share,
    longest_gap_weeks, n_negative_revisions."""
    rows = []
    obs = observations.sort_values(["location", "disease", "week_start"], kind="mergesort")
    for (loc, dis), g in obs.groupby(
        [obs["location"].astype(str), obs["disease"].astype(str)], sort=True
    ):
        flag = g["quality_flag"].astype(str).to_numpy()
        n = len(g)
        n_ok = int((flag == "ok").sum())
        rows.append(
            {
                "location": loc,
                "disease": dis,
                "first_week": g["week_start"].min(),
                "last_week": g["week_start"].max(),
                "n_weeks": n,
                "n_ok": n_ok,
                "missing_share": 1.0 - n_ok / n if n else 1.0,
                "longest_gap_weeks": _longest_run(flag != "ok"),
                "n_negative_revisions": int((flag == "negative_revision").sum()),
            }
        )
    cols = [
        "location",
        "disease",
        "first_week",
        "last_week",
        "n_weeks",
        "n_ok",
        "missing_share",
        "longest_gap_weeks",
        "n_negative_revisions",
    ]
    return pd.DataFrame(rows, columns=cols)


def qualifies(
    cov: pd.DataFrame,
    *,
    min_weeks: int = 104,
    max_missing_share: float = 0.2,
    diseases: Sequence[str] = DISEASES,
) -> pd.Series:
    """Per location: True if every listed disease has >= min_weeks 'ok' weeks and a missing
    share <= max_missing_share."""
    ok = (cov["n_ok"] >= min_weeks) & (cov["missing_share"] <= max_missing_share)
    table = (
        cov.assign(_ok=ok)
        .pivot_table(index="location", columns="disease", values="_ok", aggfunc="max")
        .reindex(columns=list(diseases))
    )
    result = table.fillna(False).astype(bool).all(axis=1)
    result.name = "qualifies"
    return result


def _fmt_cell(row: pd.Series | None) -> str:
    if row is None:
        return "—"
    return f"{int(row['n_ok'])} ok / {int(row['n_weeks'])} ({row['missing_share']:.0%} missing)"


def render_report(
    observations: pd.DataFrame,
    *,
    title: str,
    min_weeks: int = 104,
    max_missing_share: float = 0.2,
    snapshot_ids: Sequence[str] = (),
    note: str = "",
) -> str:
    cov = coverage_table(observations)
    q = qualifies(cov, min_weeks=min_weeks, max_missing_share=max_missing_share)
    diseases = [d for d in DISEASES if d in set(cov["disease"])]
    diseases += sorted(set(cov["disease"]) - set(diseases))
    per_disease_ok = (cov["n_ok"] >= min_weeks) & (cov["missing_share"] <= max_missing_share)
    lines = [f"# {title}", ""]
    if note:
        lines += [note, ""]
    lines += [
        f"Thresholds: a series is usable if it has at least **{min_weeks}** weeks with "
        f"`quality_flag == ok` and at most **{max_missing_share:.0%}** of its weeks missing "
        "or flagged. A location qualifies for the all-three set if covid, flu and dengue are all "
        "usable.",
        "",
        f"**Qualifying all-three set ({int(q.sum())}):** "
        + (", ".join(f"`{c}`" for c in q[q].index) or "none"),
        "",
    ]
    for d in diseases:
        usable = sorted(cov.loc[per_disease_ok & (cov["disease"] == d), "location"])
        lines.append(f"- Usable for **{d}** ({len(usable)}): {', '.join(usable) or 'none'}")
    lines += ["", "## Location by disease", ""]
    lines.append("| location | " + " | ".join(diseases) + " | all three |")
    lines.append("|---|" + "---|" * (len(diseases) + 1))
    idx = cov.set_index(["location", "disease"])
    for loc in sorted(set(cov["location"])):
        cells = [_fmt_cell(idx.loc[(loc, d)] if (loc, d) in idx.index else None) for d in diseases]
        lines.append(f"| {loc} | " + " | ".join(cells) + f" | {'yes' if q.get(loc) else 'no'} |")
    lines += ["", "## Detail", ""]
    lines.append(
        "| location | disease | first week | last week | weeks | ok | missing | longest gap "
        "(weeks) | negative revisions |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in cov.iterrows():
        lines.append(
            f"| {r['location']} | {r['disease']} | {r['first_week']:%Y-%m-%d} | "
            f"{r['last_week']:%Y-%m-%d} | {r['n_weeks']} | {r['n_ok']} | "
            f"{r['missing_share']:.1%} | {r['longest_gap_weeks']} | {r['n_negative_revisions']} |"
        )
    if snapshot_ids:
        lines += ["", "## Raw snapshots", ""]
        lines += [f"- `{s}`" for s in snapshot_ids]
    return "\n".join(lines) + "\n"


def write_coverage_report(
    observations: pd.DataFrame,
    out: Path,
    *,
    min_weeks: int = 104,
    max_missing_share: float = 0.2,
    snapshot_ids: Sequence[str] = (),
    title: str = "Data coverage report",
    note: str = "",
) -> None:
    """Markdown with the qualifying set, a location-by-disease matrix of n_weeks and
    missing_share, the thresholds used and the raw snapshot ids."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        render_report(
            observations,
            title=title,
            min_weeks=min_weeks,
            max_missing_share=max_missing_share,
            snapshot_ids=snapshot_ids,
            note=note,
        ),
        encoding="utf-8",
    )


def discover_observations(
    diseases: Mapping[str, DiseaseConfig], *, cache: RawCache, today: date | None = None
) -> pd.DataFrame:
    """Load every ISO3 code each source offers (not just the configured ones)."""
    as_of = latest_complete_week(today or date.today())
    owid_paths = OWID.fetch(cache, [], {})
    head = pd.read_csv(owid_paths[0], usecols=["code"], dtype="string")
    owid_codes = sorted(c for c in head["code"].dropna().unique() if not c.startswith("OWID_"))
    pops_df = OWID.load_populations(owid_paths, owid_codes)
    pops = dict(zip(pops_df["location"].astype(str), pops_df["population"], strict=True))
    frames = []
    for name in sorted(diseases):
        cfg = diseases[name]
        loader = SOURCE_REGISTRY[cfg.data.loader]
        opts: dict[str, Any] = {**dict(cfg.data.loader_options), "as_of": as_of}
        if cfg.data.loader == "owid_covid":
            paths, codes = owid_paths, owid_codes
        elif cfg.data.loader == "flunet":
            paths = [
                cache.get(
                    "flunet/ALL",
                    flunet_mod.URL,
                    params={"$format": "csv", "$select": ",".join(flunet_mod.COLUMNS)},
                    filename="ALL.csv",
                )
            ]
            codes = sorted(
                pd.read_csv(paths[0], usecols=["COUNTRY_CODE"])["COUNTRY_CODE"].dropna().unique()
            )
        elif cfg.data.loader == "opendengue":
            paths = loader.fetch(cache, [], opts)
            codes = loader.weekly_countries(paths[0])
        else:
            continue
        codes = [c for c in codes if c in pops]
        obs, _ = loader.load_observations(
            paths,
            disease=name,
            countries=codes,
            start=cfg.data.start,
            end=cfg.data.end,
            populations=pops,
            options=opts,
        )
        frames.append(obs)
    return coerce_observations(pd.concat(frames, ignore_index=True))

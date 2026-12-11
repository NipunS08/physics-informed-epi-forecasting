"""Panel builder: configs -> panel.parquet, covariates.parquet, populations.parquet, metadata."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from epiforecast import __version__, paths
from epiforecast.config.loader import ConfigError, check_countries, config_hash
from epiforecast.config.schema import CountryRegistry, CovariateConfig, DiseaseConfig
from epiforecast.data.cache import RawCache
from epiforecast.data.reports import DropReport
from epiforecast.data.schema import (
    OBSERVATION_COLUMNS,
    SCHEMA_VERSION,
    SchemaError,
    coerce_covariates,
    coerce_observations,
    validate_covariates,
    validate_observations,
)
from epiforecast.data.sources import SOURCE_REGISTRY
from epiforecast.data.sources.owid_covid import LOADER as OWID
from epiforecast.data.weekly import latest_complete_week
from epiforecast.logging import get_logger

log = get_logger(__name__)

NOTES = [
    "Latest-revised data, not real-time vintages (A-6).",
    "Weeks are ISO weeks starting Monday; Sunday-start sources use the mid-week rule (AD-7).",
    "No smoothing, interpolation or filling is applied (AD-10).",
]


@dataclass(frozen=True)
class PanelArtifacts:
    observations_path: Path
    covariates_path: Path
    populations_path: Path
    metadata_path: Path
    metadata: dict[str, Any]


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Deterministic parquet: zstd, no index, no pandas metadata (NFR-1)."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata(None)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


def read_observations(path: Path) -> pd.DataFrame:
    """Read panel.parquet back with the schema dtypes."""
    return coerce_observations(pd.read_parquet(path))


def read_covariates(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return coerce_covariates(df, [c for c in df.columns if c not in ("location", "week_start")])


def _covariate_field(cov: CovariateConfig) -> str:
    return f"{cov.field}:{cov.transform}" if cov.source == "calendar" else cov.field


def _collect_covariates(diseases: Mapping[str, DiseaseConfig]) -> dict[str, CovariateConfig]:
    out: dict[str, CovariateConfig] = {}
    for name in sorted(diseases):
        for cov in diseases[name].covariates:
            prev = out.get(cov.name)
            if prev is not None and prev != cov:
                raise ConfigError(f"covariate '{cov.name}' is defined differently in two configs")
            out[cov.name] = cov
    return out


def _snapshot_today(cache: RawCache, keys: Sequence[str]) -> date:
    """The date of the newest raw file used: weeks after it cannot be complete in the data."""
    dates = [cache.entry(k).retrieved_at[:10] for k in keys if cache.has(k)]
    if not dates:
        return date.today()
    return date.fromisoformat(max(dates))


def build_panel(
    diseases: Mapping[str, DiseaseConfig],
    registry: CountryRegistry,
    *,
    cache: RawCache,
    out_dir: Path | None = None,
    today: date | None = None,
    refresh: bool = False,
) -> PanelArtifacts:
    """Build the processed artifacts deterministically (subtask 1.13).

    `today` defaults to the retrieval date of the newest raw file used, so an offline rebuild
    from the same snapshot gives byte-identical files (NFR-1)."""
    out_dir = out_dir or paths.DATA_PROCESSED
    if not diseases:
        raise ConfigError("no diseases to build")
    # 1. countries exist in the registry
    for cfg in diseases.values():
        check_countries(cfg, registry)
        if cfg.data.loader not in SOURCE_REGISTRY:
            raise ConfigError(
                f"disease '{cfg.disease}': unknown loader '{cfg.data.loader}'; "
                f"registered: {sorted(SOURCE_REGISTRY)}"
            )
    all_countries = sorted({c for cfg in diseases.values() for c in cfg.data.countries})
    covariates = _collect_covariates(diseases)
    for cov in covariates.values():
        if cov.source not in SOURCE_REGISTRY or not hasattr(
            SOURCE_REGISTRY[cov.source], "load_covariates"
        ):
            raise ConfigError(f"covariate '{cov.name}': unknown covariate source '{cov.source}'")
    weather_points = {
        c: [(p.lat, p.lon, p.weight) for p in registry.countries[c].weather_points]
        for c in all_countries
    }
    base_opts: dict[str, Any] = {"refresh": refresh, "weather_points": weather_points}
    if today is not None:
        base_opts["today"] = today

    # 2-3a. fetch everything first (network phase), so `as_of` can come from the snapshot
    owid_paths = OWID.fetch(cache, all_countries, base_opts)
    jobs: list[tuple[str, str, Any, list[Path], dict[str, Any], DiseaseConfig]] = []
    for name in sorted(diseases):
        cfg = diseases[name]
        opts = {**dict(cfg.data.loader_options), **base_opts, "start": cfg.data.start}
        loaders = [cfg.data.loader]
        extra = cfg.data.loader_options.get("extra_sources", [])
        loaders += [extra] if isinstance(extra, str) else list(extra)  # type: ignore[arg-type]
        for lname in loaders:
            if lname not in SOURCE_REGISTRY:
                raise ConfigError(f"disease '{name}': unknown extra source '{lname}'")
            loader = SOURCE_REGISTRY[lname]
            fetched = loader.fetch(cache, cfg.data.countries, opts)
            jobs.append((name, lname, loader, fetched, opts, cfg))
    by_source: dict[str, list[CovariateConfig]] = {}
    for cov in covariates.values():
        by_source.setdefault(cov.source, []).append(cov)
    cov_paths = {
        src: SOURCE_REGISTRY[src].fetch(cache, all_countries, base_opts)
        for src in sorted(by_source)
    }
    used_keys = sorted(cache.accessed)
    as_of = latest_complete_week(today or _snapshot_today(cache, used_keys))

    # 2b. populations (needed by every disease)
    pops = OWID.load_populations(owid_paths, all_countries)
    missing_pop = sorted(set(all_countries) - set(pops["location"].astype(str)))
    if missing_pop:
        raise ConfigError(f"no OWID population for configured countries {missing_pop}")
    pop_map = dict(zip(pops["location"].astype(str), pops["population"], strict=True))

    # 3b. observations
    reports: dict[str, DropReport] = {}
    frames = []
    for name, lname, loader, fetched, opts, cfg in jobs:
        obs, rep = loader.load_observations(
            fetched,
            disease=name,
            countries=cfg.data.countries,
            start=cfg.data.start,
            end=cfg.data.end,
            populations=pop_map,
            options={**opts, "as_of": as_of, "target_name": cfg.observation.target_name}
            if lname == cfg.data.loader
            else {**opts, "as_of": as_of},
        )
        if lname == cfg.data.loader and obs.empty:
            raise SchemaError(f"disease '{name}': loader '{lname}' returned zero rows")
        reports[lname] = reports[lname].merge(rep) if lname in reports else rep
        frames.append(obs)
    # 4. concatenate, coerce, validate
    panel = coerce_observations(pd.concat(frames, ignore_index=True))
    validate_observations(panel)

    # 5. covariates over the union of countries and date ranges
    cov_start = min(cfg.data.start for cfg in diseases.values())
    cov_frames = []
    for src in sorted(by_source):
        covs = by_source[src]
        fields = sorted({_covariate_field(c) for c in covs})
        df, rep = SOURCE_REGISTRY[src].load_covariates(
            cov_paths[src],
            countries=all_countries,
            start=cov_start,
            end=None,
            fields=fields,
            options={**base_opts, "as_of": as_of},
        )
        reports[src] = reports[src].merge(rep) if src in reports else rep
        df = df.rename(columns={_covariate_field(c): c.name for c in covs})
        cov_frames.append(df[["location", "week_start", *sorted(c.name for c in covs)]])
    cov_names = sorted(covariates)
    if cov_frames:
        cov_df = cov_frames[0]
        for other in cov_frames[1:]:
            cov_df = cov_df.merge(other, on=["location", "week_start"], how="outer")
    else:
        cov_df = pd.DataFrame(
            {"location": pd.Series(dtype=str), "week_start": pd.Series(dtype="datetime64[ns]")}
        )
    for c in cov_names:
        if c not in cov_df.columns:
            raise SchemaError(f"covariate column '{c}' missing after loading")
    cov_df = coerce_covariates(cov_df, cov_names)
    validate_covariates(cov_df, cov_names)
    missing_cov_locs = sorted(set(all_countries) - set(cov_df["location"].astype(str)))
    if missing_cov_locs:
        raise SchemaError(f"no covariate rows for configured locations {missing_cov_locs}")

    # 6-7. write artifacts and metadata
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_path = out_dir / "panel.parquet"
    cov_path = out_dir / "covariates.parquet"
    pop_path = out_dir / "populations.parquet"
    meta_path = out_dir / "panel_metadata.json"
    write_parquet(panel, obs_path)
    write_parquet(cov_df, cov_path)
    write_parquet(pops, pop_path)
    metadata = _metadata(diseases, registry, cache, panel, reports, as_of, used_keys, cov_names)
    tmp = meta_path.with_name(meta_path.name + ".tmp")
    tmp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(meta_path)
    return PanelArtifacts(obs_path, cov_path, pop_path, meta_path, metadata)


def _metadata(
    diseases: Mapping[str, DiseaseConfig],
    registry: CountryRegistry,
    cache: RawCache,
    panel: pd.DataFrame,
    reports: Mapping[str, DropReport],
    as_of: pd.Timestamp,
    used_keys: Sequence[str],
    cov_names: Sequence[str],
) -> dict[str, Any]:
    row_counts: dict[str, int] = {}
    locations: dict[str, list[str]] = {}
    week_range: dict[str, list[str]] = {}
    missing_share: dict[str, dict[str, float]] = {}
    for disease, g in panel.groupby(panel["disease"].astype(str), sort=True):
        row_counts[str(disease)] = len(g)
        locs = g["location"].astype(str)
        locations[str(disease)] = sorted(locs.unique().tolist())
        week_range[str(disease)] = [
            g["week_start"].min().strftime("%Y-%m-%d"),
            g["week_start"].max().strftime("%Y-%m-%d"),
        ]
        not_ok = g["quality_flag"].astype(str) != "ok"
        share = not_ok.groupby(locs).mean()
        missing_share[str(disease)] = {str(k): round(float(v), 6) for k, v in share.items()}
    warnings = [w for k in sorted(reports) for w in reports[k].warnings]
    raw = [
        {
            "key": e.key,
            "sha256": e.sha256,
            "retrieved_at": e.retrieved_at,
            "source_version": e.source_version,
        }
        for e in cache.entries()
        if e.key in set(used_keys)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "package_version": __version__,
        "built_from": {
            "configs": {n: config_hash(diseases[n]) for n in sorted(diseases)},
            "countries_hash": config_hash(registry),
            "raw": raw,
        },
        "as_of": as_of.strftime("%Y-%m-%d"),
        "row_counts": row_counts,
        "locations": locations,
        "week_range": week_range,
        "missing_share": missing_share,
        "drops": {k: reports[k].to_dict() for k in sorted(reports)},
        "warnings": warnings,
        "covariates": list(cov_names),
        "observation_columns": list(OBSERVATION_COLUMNS),
        "notes": NOTES,
    }

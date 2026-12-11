"""OpenDengue national extract (pinned release) -> dengue observations."""

from __future__ import annotations

import zipfile
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.config.loader import ConfigError
from epiforecast.data.cache import RawCache
from epiforecast.data.reports import DropReport
from epiforecast.data.schema import SchemaError
from epiforecast.data.sources import finalize_observations, register_source
from epiforecast.data.weekly import period_to_iso_week

BASE = "https://raw.githubusercontent.com/OpenDengue/master-repo/main/data/releases"
COLUMNS = [
    "adm_0_name",
    "adm_1_name",
    "adm_2_name",
    "full_name",
    "ISO_A0",
    "FAO_GAUL_code",
    "RNE_iso_code",
    "IBGE_code",
    "calendar_start_date",
    "calendar_end_date",
    "Year",
    "dengue_total",
    "case_definition_standardised",
    "S_res",
    "T_res",
    "UUID",
]
DEFAULT_PRIORITY = ("Total", "Probable", "Confirmed")


def release_url(release: str) -> tuple[str, str]:
    filename = f"National_extract_{release.replace('.', '_')}.zip"
    return f"{BASE}/{release}/{filename}", filename


def _release(options: Mapping[str, Any]) -> str:
    release = options.get("release")
    if not isinstance(release, str) or not release or release.lower() == "latest":
        raise ConfigError("opendengue: loader_options.release must pin a release, e.g. 'V1.4'")
    return release


class OpenDengueLoader:
    name = "opendengue"

    def fetch(
        self, cache: RawCache, countries: Sequence[str], options: Mapping[str, Any]
    ) -> list[Path]:
        release = _release(options)
        url, filename = release_url(release)
        return [
            cache.get(
                "opendengue/national",
                url,
                filename=filename,
                source_version=release,
                refresh=bool(options.get("refresh")),
            )
        ]

    @staticmethod
    def read(path: Path) -> pd.DataFrame:
        with zipfile.ZipFile(path) as zf:
            csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if len(csvs) != 1:
                raise SchemaError(f"{path}: expected one CSV in the zip, found {csvs}")
            with zf.open(csvs[0]) as fh:
                df = pd.read_csv(fh, na_values=["NA"], keep_default_na=True, dtype=str)
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise SchemaError(f"{path}: OpenDengue columns missing {missing}")
        df["dengue_total"] = pd.to_numeric(df["dengue_total"], errors="raise")
        return df

    def load_observations(
        self,
        paths: Sequence[Path],
        *,
        disease: str,
        countries: Sequence[str],
        start: date,
        end: date | None,
        populations: Mapping[str, float],
        options: Mapping[str, Any],
    ) -> tuple[pd.DataFrame, DropReport]:
        (path,) = paths
        release = _release(options)
        report = DropReport(self.name)
        resolution = str(options.get("temporal_resolution", "Week"))
        if resolution != "Week":
            raise ConfigError("opendengue: only temporal_resolution 'Week' is supported (AD-10)")
        priority_opt = options.get("case_definition_priority", list(DEFAULT_PRIORITY))
        priority = [priority_opt] if isinstance(priority_opt, str) else list(priority_opt)
        raw = self.read(path)
        raw = raw[(raw["S_res"] == "Admin0") & raw["ISO_A0"].isin(countries)].copy()
        # monthly / yearly records are never disaggregated to weeks (AD-10)
        weekly_mask = raw["T_res"] == resolution
        report.add("non_weekly_resolution", int((~weekly_mask).sum()))
        raw = raw[weekly_mask].copy()
        start_d = pd.to_datetime(raw["calendar_start_date"])
        end_d = pd.to_datetime(raw["calendar_end_date"])
        raw["week_start"], valid = period_to_iso_week(start_d, end_d, expected_days=7)
        report.add("bad_period_length", int((~valid.to_numpy()).sum()))
        raw = raw[valid.to_numpy()].copy()
        # P8: duplicates resolved by fixed metadata priority, then latest UUID
        rank = {c: i for i, c in enumerate(priority)}
        raw["_rank"] = raw["case_definition_standardised"].map(rank).fillna(len(rank))
        raw = raw.sort_values(
            ["ISO_A0", "week_start", "_rank", "UUID"],
            ascending=[True, True, True, False],
            kind="mergesort",
        )
        dup = raw.duplicated(["ISO_A0", "week_start"], keep="first")
        report.add("duplicate_period", int(dup.sum()))
        raw = raw[~dup]
        df = pd.DataFrame(
            {
                "location": raw["ISO_A0"].astype(str).to_numpy(),
                "week_start": raw["week_start"].to_numpy(),
                "target": raw["dengue_total"].astype("float64").to_numpy(),
                "denominator": np.nan,
            }
        )
        obs = finalize_observations(
            df,
            disease=disease,
            countries=countries,
            start=start,
            end=end,
            as_of=pd.Timestamp(options["as_of"]),
            populations=populations,
            source=self.name,
            source_version=release,
            target_name=str(options.get("target_name", "dengue_cases")),
            report=report,
        )
        return obs, report

    def weekly_countries(self, path: Path) -> list[str]:
        """ISO3 codes with any national weekly record (for coverage discovery)."""
        raw = self.read(path)
        mask = (raw["S_res"] == "Admin0") & (raw["T_res"] == "Week")
        return sorted(raw.loc[mask, "ISO_A0"].dropna().unique().tolist())


LOADER = register_source(OpenDengueLoader())

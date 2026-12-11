"""WHO FluNet (OData CSV, one request per country) -> flu observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from epiforecast.config.loader import ConfigError
from epiforecast.data.cache import RawCache
from epiforecast.data.reports import DropReport
from epiforecast.data.schema import SchemaError
from epiforecast.data.sources import finalize_observations, register_source

URL = "https://xmart-api-public.who.int/FLUMART/VIW_FNT"
COLUMNS = [
    "COUNTRY_CODE",
    "ISO_WEEKSTARTDATE",
    "ISO_YEAR",
    "ISO_WEEK",
    "ORIGIN_SOURCE",
    "SPEC_PROCESSED_NB",
    "INF_ALL",
    "INF_A",
    "INF_B",
]
ORIGIN_SOURCES = ("SENTINEL", "NONSENTINEL", "NOTDEFINED")


def request_params(iso3: str) -> dict[str, str]:
    return {
        "$format": "csv",
        "$filter": f"COUNTRY_CODE eq '{iso3}'",
        "$select": ",".join(COLUMNS),
    }


def _origin_sources(options: Mapping[str, Any]) -> list[str] | None:
    value = options.get("origin_sources", "all")
    if value == "all":
        return None
    if isinstance(value, str):
        value = [value]
    bad = [v for v in value if v not in ORIGIN_SOURCES]
    if bad:
        raise ConfigError(f"flunet: unknown origin_sources {bad}; expected {ORIGIN_SOURCES}")
    return list(value)


class FluNetLoader:
    name = "flunet"

    def fetch(
        self, cache: RawCache, countries: Sequence[str], options: Mapping[str, Any]
    ) -> list[Path]:
        refresh = bool(options.get("refresh"))
        return [
            cache.get(
                f"flunet/{c}",
                URL,
                params=request_params(c),
                filename=f"{c}.csv",
                refresh=refresh,
            )
            for c in sorted(set(countries))
        ]

    @staticmethod
    def read(paths: Sequence[Path]) -> pd.DataFrame:
        frames = []
        for p in paths:
            df = pd.read_csv(p, dtype={"COUNTRY_CODE": "string", "ORIGIN_SOURCE": "string"})
            missing = [c for c in COLUMNS if c not in df.columns]
            if missing:
                raise SchemaError(f"{p}: FluNet columns missing {missing} (API changed?)")
            df["_snapshot"] = p.parent.name
            frames.append(df)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)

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
        report = DropReport(self.name)
        target_col = str(options.get("target_column", "INF_ALL"))
        tests_col = str(options.get("tests_column", "SPEC_PROCESSED_NB"))
        if target_col != "INF_ALL" or tests_col != "SPEC_PROCESSED_NB":
            raise ConfigError(
                "flunet: target_column must be INF_ALL, tests_column SPEC_PROCESSED_NB"
            )
        raw = self.read(paths)
        raw = raw[raw["ISO_WEEKSTARTDATE"].notna() & raw["COUNTRY_CODE"].isin(countries)].copy()
        raw["week_start"] = pd.to_datetime(raw["ISO_WEEKSTARTDATE"].astype(str).str.slice(0, 10))
        not_monday = int((raw["week_start"].dt.day_of_week != 0).sum())
        if not_monday:
            raise SchemaError(
                f"flunet: ISO_WEEKSTARTDATE is not a Monday in {not_monday} rows (API changed?)"
            )
        origins = _origin_sources(options)
        if origins is not None:
            keep = raw["ORIGIN_SOURCE"].isin(origins)
            report.add("origin_source_excluded", int((~keep).sum()))
            raw = raw[keep]
        # INF_ALL empty but subtypes present -> reconstruct (counted)
        recon = raw["INF_ALL"].isna() & (raw["INF_A"].notna() | raw["INF_B"].notna())
        report.add("inf_all_reconstructed", int(recon.sum()))
        raw.loc[recon, "INF_ALL"] = raw.loc[recon, ["INF_A", "INF_B"]].sum(axis=1, min_count=1)
        # P2: sum origin-source sub-rows of the same week
        weekly = (
            raw.groupby(["COUNTRY_CODE", "week_start"], sort=True)[["INF_ALL", "SPEC_PROCESSED_NB"]]
            .sum(min_count=1)
            .reset_index()
            .rename(
                columns={
                    "COUNTRY_CODE": "location",
                    "INF_ALL": "target",
                    "SPEC_PROCESSED_NB": "denominator",
                }
            )
        )
        weekly["location"] = weekly["location"].astype(str)
        # positives cannot exceed tests: keep the positives, drop the inconsistent denominator
        bad = weekly["denominator"].notna() & (weekly["target"] > weekly["denominator"])
        report.add("denominator_below_target", int(bad.sum()))
        weekly.loc[bad, "denominator"] = float("nan")
        snapshots = sorted(set(raw["_snapshot"])) if len(raw) else ["unknown"]
        obs = finalize_observations(
            weekly,
            disease=disease,
            countries=countries,
            start=start,
            end=end,
            as_of=pd.Timestamp(options["as_of"]),
            populations=populations,
            source=self.name,
            source_version="+".join(snapshots),
            target_name=str(options.get("target_name", "lab_positives")),
            report=report,
        )
        return obs, report


LOADER = register_source(FluNetLoader())

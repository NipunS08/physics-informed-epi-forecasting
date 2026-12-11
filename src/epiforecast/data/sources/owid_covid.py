"""Our World in Data COVID-19 compact file -> covid observations, covariates, populations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.config.loader import ConfigError
from epiforecast.data.cache import RawCache, sha256_file
from epiforecast.data.reports import DropReport
from epiforecast.data.sources import finalize_observations, register_source, window_end
from epiforecast.data.weekly import daily_to_weekly, iso_week_start

URL = "https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv"
KEY = "owid_covid/compact"
FILENAME = "compact.csv"
CHUNKSIZE = 500_000

# covariate field -> within-week aggregation (P3)
COVARIATE_AGG: dict[str, str] = {
    "stringency_index": "mean",
    "people_vaccinated_per_hundred": "last",
}
_USECOLS = ["country", "code", "date", "new_cases", "population", *COVARIATE_AGG]
_DTYPES = {"country": "string", "code": "string", **{c: "float64" for c in _USECOLS[3:]}}


def check_codes(countries: Sequence[str]) -> None:
    agg = [c for c in countries if c.startswith("OWID_")]
    if agg:
        raise ConfigError(f"OWID aggregate codes are not countries: {agg}")


class OwidCovidLoader:
    name = "owid_covid"

    def __init__(self) -> None:
        self._memo: dict[tuple[str, tuple[str, ...]], pd.DataFrame] = {}

    def fetch(
        self, cache: RawCache, countries: Sequence[str], options: Mapping[str, Any]
    ) -> list[Path]:
        check_codes(countries)
        return [cache.get(KEY, URL, filename=FILENAME, refresh=bool(options.get("refresh")))]

    # -- parsing --------------------------------------------------------------------------
    def read(self, path: Path, countries: Sequence[str]) -> pd.DataFrame:
        """Stream the CSV in chunks, keeping only `countries` (NFR-7)."""
        check_codes(countries)
        key = (str(path), tuple(sorted(countries)))
        if key not in self._memo:
            wanted = set(countries)
            parts = [
                chunk[chunk["code"].isin(wanted)]
                for chunk in pd.read_csv(
                    path,
                    usecols=_USECOLS,
                    dtype=_DTYPES,
                    parse_dates=["date"],
                    chunksize=CHUNKSIZE,
                )
            ]
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=_USECOLS)
            df = df.rename(columns={"code": "location"})
            df["location"] = df["location"].astype(str)
            self._memo = {key: df}  # keep only the latest read
        return self._memo[key]

    @staticmethod
    def version(path: Path) -> str:
        return sha256_file(path)[:12]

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
        report = DropReport(self.name)
        target_col = str(options.get("target_column", "new_cases"))
        if target_col != "new_cases":
            raise ConfigError("owid_covid: only target_column 'new_cases' is supported")
        raw = self.read(path, countries)
        weekly = daily_to_weekly(
            raw, date_col="date", value_cols=["new_cases"], by=["location"], how="sum"
        )
        report.add("partial_week", int(weekly.attrs["n_partial_weeks"]))
        df = weekly.rename(columns={"new_cases": "target"})[["location", "week_start", "target"]]
        obs = finalize_observations(
            df,
            disease=disease,
            countries=countries,
            start=start,
            end=end,
            as_of=pd.Timestamp(options["as_of"]),
            populations=populations,
            source=self.name,
            source_version=self.version(path),
            target_name=str(options.get("target_name", "cases")),
            report=report,
        )
        return obs, report

    def load_covariates(
        self,
        paths: Sequence[Path],
        *,
        countries: Sequence[str],
        start: date,
        end: date | None,
        fields: Sequence[str],
        options: Mapping[str, Any],
    ) -> tuple[pd.DataFrame, DropReport]:
        (path,) = paths
        report = DropReport(self.name)
        unknown = [f for f in fields if f not in COVARIATE_AGG]
        if unknown:
            raise ConfigError(f"owid_covid: unsupported covariate fields {unknown}")
        raw = self.read(path, countries)
        out: pd.DataFrame | None = None
        for f in fields:
            weekly = daily_to_weekly(
                raw,
                date_col="date",
                value_cols=[f],
                by=["location"],
                how=COVARIATE_AGG[f],  # type: ignore[arg-type]
            )
            report.add(f"partial_week:{f}", int(weekly.attrs["n_partial_weeks"]))
            weekly = weekly[["location", "week_start", f]]
            out = (
                weekly
                if out is None
                else out.merge(weekly, on=["location", "week_start"], how="outer")
            )
        assert out is not None
        first = iso_week_start(pd.Series([pd.Timestamp(start)])).iloc[0]
        last = window_end(end, pd.Timestamp(options["as_of"]))
        out = out[(out["week_start"] >= first) & (out["week_start"] <= last)]
        return out.reset_index(drop=True), report

    def load_populations(self, paths: Sequence[Path], countries: Sequence[str]) -> pd.DataFrame:
        """location, population (most frequent non-null value), source, source_version."""
        (path,) = paths
        raw = self.read(path, countries)
        rows = []
        for loc in sorted(set(countries)):
            values = raw.loc[raw["location"] == loc, "population"].dropna()
            if values.empty:
                continue
            mode = values.value_counts().sort_index(ascending=False)
            rows.append((loc, float(mode.index[int(np.argmax(mode.to_numpy()))])))
        df = pd.DataFrame(rows, columns=["location", "population"])
        df["location"] = df["location"].astype("category")
        df["population"] = df["population"].astype("float64")
        df["source"] = pd.Series([self.name] * len(df), dtype="category")
        df["source_version"] = pd.Series([self.version(path)] * len(df), dtype="string")
        return df


LOADER = register_source(OwidCovidLoader())

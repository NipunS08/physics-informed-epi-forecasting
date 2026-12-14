"""Open-Meteo historical archive (ERA5) -> weekly population-weighted temperature / rainfall,
and (a tuning input, source ``weather_humidity``) specific humidity from daily dew point and surface
pressure."""

from __future__ import annotations

import json
import time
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
from epiforecast.data.sources import register_source, window_end
from epiforecast.data.weekly import daily_to_weekly, iso_week_start, latest_complete_week

URL = "https://archive-api.open-meteo.com/v1/archive"
FIELDS: dict[str, str] = {"temperature_2m_mean": "mean", "precipitation_sum": "sum"}
ARCHIVE_START = "2010-01-01"
PAUSE_S = 0.2

Point = tuple[float, float, float]  # lat, lon, weight


def point_id(lat: float, lon: float) -> str:
    return f"{lat:.2f}_{lon:.2f}"


def _points(options: Mapping[str, Any], countries: Sequence[str]) -> dict[str, list[Point]]:
    pts: Mapping[str, Sequence[Point]] = options["weather_points"]
    missing = [c for c in countries if c not in pts or not pts[c]]
    if missing:
        raise ConfigError(f"weather: no weather_points for {missing}")
    return {c: [tuple(map(float, p)) for p in pts[c]] for c in countries}  # type: ignore[misc]


class WeatherLoader:
    name = "weather"
    # daily Open-Meteo variables requested (and cached) for every point
    daily_vars: tuple[str, ...] = tuple(FIELDS)
    # covariate field -> within-week aggregation of its daily values
    fields: dict[str, str] = FIELDS

    def __init__(self, pause_s: float = PAUSE_S) -> None:
        self.pause_s = pause_s

    def fetch(
        self, cache: RawCache, countries: Sequence[str], options: Mapping[str, Any]
    ) -> list[Path]:
        today = options.get("today") or date.today()
        end = latest_complete_week(today) + pd.Timedelta(days=6)
        refresh = bool(options.get("refresh"))
        paths: list[Path] = []
        seen: set[str] = set()
        for c in sorted(set(countries)):
            for lat, lon, _ in _points(options, [c])[c]:
                pid = point_id(lat, lon)
                if pid in seen:
                    continue
                seen.add(pid)
                key = f"{self.name}/{pid}"
                uncached = refresh or not cache.has(key)
                if uncached and not cache.offline and paths:
                    time.sleep(self.pause_s)
                paths.append(
                    cache.get(
                        key,
                        URL,
                        params={
                            "latitude": f"{lat:.2f}",
                            "longitude": f"{lon:.2f}",
                            "start_date": ARCHIVE_START,
                            "end_date": end.strftime("%Y-%m-%d"),
                            "daily": ",".join(self.daily_vars),
                            "timezone": "UTC",
                        },
                        filename=f"{pid}.json",
                        refresh=refresh,
                    )
                )
        return paths

    def read_point(self, path: Path) -> pd.DataFrame:
        payload = json.loads(path.read_text(encoding="utf-8"))
        daily = payload.get("daily")
        if not daily or "time" not in daily:
            raise SchemaError(f"{path}: Open-Meteo response has no 'daily' block")
        df = pd.DataFrame({"date": pd.to_datetime(daily["time"])})
        for f in self.daily_vars:
            if f not in daily:
                raise SchemaError(f"{path}: Open-Meteo response lacks '{f}'")
            df[f] = pd.to_numeric(pd.Series(daily[f], dtype="object")).astype("float64")
        return self.derive(df)

    @staticmethod
    def derive(daily: pd.DataFrame) -> pd.DataFrame:
        """Daily covariate fields computed from the requested variables (none here)."""
        return daily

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
        report = DropReport(self.name)
        unknown = [f for f in fields if f not in self.fields]
        if unknown:
            raise ConfigError(
                f"{self.name}: unsupported fields {unknown}; known {sorted(self.fields)}"
            )
        by_name = {p.stem: p for p in paths}
        pts = _points(options, countries)
        first = iso_week_start(pd.Series([pd.Timestamp(start)])).iloc[0]
        last = window_end(end, pd.Timestamp(options["as_of"]))
        frames = []
        for c in sorted(set(countries)):
            weighted = []
            for lat, lon, w in pts[c]:
                pid = point_id(lat, lon)
                if pid not in by_name:
                    raise FileNotFoundError(f"weather: no cached file for point {pid} ({c})")
                daily = self.read_point(by_name[pid])
                daily["location"] = c
                per_field = []
                for f in fields:
                    wk = daily_to_weekly(
                        daily,
                        date_col="date",
                        value_cols=[f],
                        by=["location"],
                        how=self.fields[f],  # type: ignore[arg-type]
                    )
                    report.add("partial_week", int(wk.attrs["n_partial_weeks"]))
                    per_field.append(wk.set_index("week_start")[f])
                wdf = pd.concat(per_field, axis=1)
                wdf["_w"] = w
                weighted.append(wdf)
            # P9: weighted average across points, renormalizing over non-NaN points per week
            idx = sorted(set().union(*(wd.index for wd in weighted)))
            out = pd.DataFrame(index=pd.DatetimeIndex(idx, name="week_start"))
            for f in fields:
                vals = np.column_stack([wd[f].reindex(out.index).to_numpy() for wd in weighted])
                wts = np.array([wd["_w"].iloc[0] for wd in weighted], dtype=float)
                present = ~np.isnan(vals)
                wsum = (present * wts).sum(axis=1)
                num = np.where(present, vals, 0.0) @ wts
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[f] = np.where(wsum > 0, num / np.where(wsum > 0, wsum, 1.0), np.nan)
            out["location"] = c
            frames.append(out.reset_index())
        df = pd.concat(frames, ignore_index=True)
        df = df[(df["week_start"] >= first) & (df["week_start"] <= last)]
        return df[["location", "week_start", *fields]].reset_index(drop=True), report


def specific_humidity(dew_point_c: pd.Series, pressure_hpa: pd.Series) -> pd.Series:
    """Specific humidity in g/kg from dew point (deg C) and surface pressure (hPa): vapour
    pressure from the Magnus formula (Bolton 1980), then q = 0.622 e / (p - 0.378 e)."""
    e = 6.112 * np.exp(17.67 * dew_point_c / (dew_point_c + 243.5))
    out: pd.Series = 1000.0 * 0.622 * e / (pressure_hpa - 0.378 * e)
    return out


class HumidityLoader(WeatherLoader):
    """Tuning input: weekly mean specific humidity (g/kg), the humidity measure linked to influenza
    transmission (Shaman & Kohn 2009). Cached separately from the temperature / rainfall files
    so adding it needs no refetch of those."""

    name = "weather_humidity"
    daily_vars = ("dew_point_2m_mean", "surface_pressure_mean")
    fields = {"specific_humidity": "mean"}  # noqa: RUF012

    @staticmethod
    def derive(daily: pd.DataFrame) -> pd.DataFrame:
        out = daily.copy()
        out["specific_humidity"] = specific_humidity(
            out["dew_point_2m_mean"], out["surface_pressure_mean"]
        )
        return out


LOADER = register_source(WeatherLoader())
HUMIDITY_LOADER = register_source(HumidityLoader())

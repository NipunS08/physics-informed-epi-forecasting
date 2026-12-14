"""Test helpers: seeding an offline cache from fixtures, building expected frames."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.data.schema import coerce_observations

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOT = "2026-12-11"


def seed(
    root: Path,
    key: str,
    src: Path | bytes,
    filename: str,
    *,
    snapshot: str = SNAPSHOT,
    source_version: str | None = None,
) -> Path:
    """Place a file in an offline cache at <root>/<source>/<snapshot>/<filename> and record it."""
    source = key.split("/", 1)[0]
    snap = source_version or snapshot
    dest = root / source / snap / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(src, bytes):
        dest.write_bytes(src)
    else:
        shutil.copyfile(src, dest)
    manifest = root / "MANIFEST.json"
    data: dict[str, Any] = (
        json.loads(manifest.read_text()) if manifest.exists() else {"entries": []}
    )
    data["entries"] = [e for e in data["entries"] if e["key"] != key]
    data["entries"].append(
        {
            "key": key,
            "relpath": f"{source}/{snap}/{filename}",
            "url": f"https://fixture.invalid/{key}",
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
            "n_bytes": dest.stat().st_size,
            "retrieved_at": f"{snapshot}T00:00:00Z",
            "source_version": source_version,
        }
    )
    data["entries"].sort(key=lambda e: e["key"])
    manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return dest


def opendengue_zip(tmp: Path, csv_path: Path | None = None) -> bytes:
    csv_path = csv_path or FIXTURES / "opendengue_sample.csv"
    out = tmp / "od.zip"
    with zipfile.ZipFile(out, "w") as zf:
        zf.write(csv_path, "National_extract_V1_4.csv")
    return out.read_bytes()


def weather_json(lat: float, lon: float, start: str, end: str, *, offset: float = 0.0) -> bytes:
    days = pd.date_range(start, end, freq="D")
    doy = days.day_of_year.to_numpy()
    temp = 20.0 + offset + 5.0 * np.sin(2 * np.pi * doy / 365.25)
    rain = np.where(doy % 3 == 0, 0.0, 2.5 + offset)
    payload = {
        "latitude": lat,
        "longitude": lon,
        "daily": {
            "time": [d.strftime("%Y-%m-%d") for d in days],
            "temperature_2m_mean": [round(float(v), 2) for v in temp],
            "precipitation_sum": [float(v) for v in rain],
        },
    }
    return json.dumps(payload).encode()


def humidity_json(lat: float, lon: float, start: str, end: str, *, offset: float = 0.0) -> bytes:
    """Open-Meteo-shaped daily dew point and surface pressure (tuning humidity source)."""
    days = pd.date_range(start, end, freq="D")
    doy = days.day_of_year.to_numpy()
    dew = 12.0 + offset + 4.0 * np.sin(2 * np.pi * doy / 365.25)
    payload = {
        "latitude": lat,
        "longitude": lon,
        "daily": {
            "time": [d.strftime("%Y-%m-%d") for d in days],
            "dew_point_2m_mean": [round(float(v), 2) for v in dew],
            "surface_pressure_mean": [1000.0 - offset] * len(days),
        },
    }
    return json.dumps(payload).encode()


def covariants_json() -> bytes:
    """CoVariants-shaped clade counts for BRA and MEX (tuning variant source)."""
    weeks = pd.date_range("2021-11-01", periods=12, freq="14D")
    counts = {
        "week": [w.strftime("%Y-%m-%d") for w in weeks],
        "total_sequences": [100] * 12,
        "21J (Delta)": [100.0] * 4 + [40.0] + [0.0] * 7,
        "21K (Omicron)": [0.0] * 4 + [60.0] + [100.0] * 7,
    }
    payload = {"countries": {"Brazil": counts, "Mexico": counts}, "plotting_dates": {}}
    return json.dumps(payload).encode()


def expected(rows: list[dict[str, Any]], **const: Any) -> pd.DataFrame:
    df = pd.DataFrame([{**const, **r} for r in rows])
    df["week_start"] = pd.to_datetime(df["week_start"])
    cal = df["week_start"].dt.isocalendar()
    df["iso_year"], df["iso_week"] = cal["year"], cal["week"]
    if "denominator" not in df:
        df["denominator"] = np.nan
    return coerce_observations(df)

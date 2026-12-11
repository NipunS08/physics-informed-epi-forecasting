"""CDC FluView via Delphi Epidata (optional, US only) -> flu_ili observations (Q-5: stretch)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from epiforecast.data.cache import RawCache
from epiforecast.data.reports import DropReport
from epiforecast.data.schema import SchemaError
from epiforecast.data.sources import finalize_observations, register_source
from epiforecast.data.weekly import latest_complete_week, period_to_iso_week

URL = "https://api.delphi.cmu.edu/epidata/fluview/"
DISEASE = "flu_ili"  # avoids key collisions with FluNet USA rows


def mmwr_week_start(epiweek: int) -> pd.Timestamp:
    """Sunday starting MMWR week `YYYYWW`. Week 1 is the Sunday-Saturday week containing Jan 4."""
    year, week = divmod(int(epiweek), 100)
    jan4 = pd.Timestamp(year=year, month=1, day=4)
    week1 = jan4 - pd.Timedelta(days=(jan4.day_of_week + 1) % 7)
    return week1 + pd.Timedelta(weeks=week - 1)


def to_epiweek(ts: pd.Timestamp) -> int:
    """MMWR epiweek containing `ts`."""
    sunday = ts.normalize() - pd.Timedelta(days=(ts.day_of_week + 1) % 7)
    year = (sunday + pd.Timedelta(days=3)).year  # the Wednesday decides the MMWR year
    week = (sunday - mmwr_week_start(year * 100 + 1)).days // 7 + 1
    return year * 100 + week


class FluViewLoader:
    name = "fluview"

    def fetch(
        self, cache: RawCache, countries: Sequence[str], options: Mapping[str, Any]
    ) -> list[Path]:
        start = to_epiweek(pd.Timestamp(options.get("start", "2010-01-04")))
        today = options.get("today") or date.today()
        end = to_epiweek(latest_complete_week(today))
        return [
            cache.get(
                "fluview/nat",
                URL,
                params={"regions": "nat", "epiweeks": f"{start}-{end}"},
                filename=f"nat_{start}-{end}.json",
                refresh=bool(options.get("refresh")),
            )
        ]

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
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("result") != 1:
            raise SchemaError(
                f"fluview: Delphi returned result={payload.get('result')!r}: "
                f"{payload.get('message')}"
            )
        rows = payload.get("epidata") or []
        df = pd.DataFrame(rows, columns=["epiweek", "num_ili", "num_patients", "region"])
        starts = pd.Series([mmwr_week_start(int(w)) for w in df["epiweek"]], dtype="datetime64[ns]")
        week, valid = period_to_iso_week(starts, starts + pd.Timedelta(days=6))
        out = pd.DataFrame(
            {
                "location": "USA",
                "week_start": week.to_numpy(),
                "target": pd.to_numeric(df["num_ili"]).astype("float64").to_numpy(),
                "denominator": pd.to_numeric(df["num_patients"]).astype("float64").to_numpy(),
            }
        )
        out = out[valid.to_numpy()]
        obs = finalize_observations(
            out,
            disease=DISEASE,
            countries=["USA"],
            start=start,
            end=end,
            as_of=pd.Timestamp(options["as_of"]),
            populations=populations,
            source=self.name,
            source_version=path.parent.name,
            target_name="ili",
            report=report,
        )
        return obs, report


LOADER = register_source(FluViewLoader())

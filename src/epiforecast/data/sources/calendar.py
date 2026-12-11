"""Week-of-year covariates (no network)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from epiforecast.config.loader import ConfigError
from epiforecast.data.cache import RawCache
from epiforecast.data.reports import DropReport
from epiforecast.data.sources import register_source, window_end
from epiforecast.data.weekly import complete_weekly_index, iso_week_start

WEEKS_PER_YEAR = 52.1775  # mean number of ISO weeks per year


def week_of_year_features(
    week_starts: pd.Series, transform: Literal["sin", "cos", "none"]
) -> pd.Series:
    """ISO week w (1..53) -> sin(2*pi*(w-1)/52.1775) or cos(...); 'none' returns w as float."""
    w = pd.to_datetime(week_starts).dt.isocalendar()["week"].astype("float64").to_numpy()
    angle = 2.0 * math.pi * (w - 1.0) / WEEKS_PER_YEAR
    if transform == "sin":
        values = np.sin(angle)
    elif transform == "cos":
        values = np.cos(angle)
    elif transform == "none":
        values = w
    else:
        raise ConfigError(f"calendar: unsupported transform '{transform}'")
    return pd.Series(values, index=week_starts.index, dtype="float64")


class CalendarLoader:
    name = "calendar"

    def fetch(
        self, cache: RawCache, countries: Sequence[str], options: Mapping[str, Any]
    ) -> list[Path]:
        return []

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
        """`fields` are '<field>:<transform>' strings, e.g. 'week_of_year:sin'."""
        first = iso_week_start(pd.Series([pd.Timestamp(start)])).iloc[0]
        last = window_end(end, pd.Timestamp(options["as_of"]))
        weeks = complete_weekly_index(first, last)
        locs = sorted(set(countries))
        out = pd.DataFrame(
            {
                "location": np.repeat(locs, len(weeks)),
                "week_start": np.tile(weeks.to_numpy(), len(locs)),
            }
        )
        for spec in fields:
            field, _, transform = spec.partition(":")
            if field != "week_of_year":
                raise ConfigError(f"calendar: unknown field '{field}'")
            out[spec] = week_of_year_features(out["week_start"], transform or "none")  # type: ignore[arg-type]
        return out, DropReport(self.name)


LOADER = register_source(CalendarLoader())

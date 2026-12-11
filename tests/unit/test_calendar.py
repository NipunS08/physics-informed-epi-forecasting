"""T-CAL-1..2."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from epiforecast.config import ConfigError
from epiforecast.data.sources.calendar import CalendarLoader, week_of_year_features

WEEKS = pd.Series(pd.date_range("2019-12-23", "2026-01-05", freq="W-MON"))


def test_cal1_unit_circle() -> None:
    s = week_of_year_features(WEEKS, "sin")
    c = week_of_year_features(WEEKS, "cos")
    np.testing.assert_allclose(s**2 + c**2, 1.0, rtol=1e-12)
    assert week_of_year_features(WEEKS, "none").iloc[0] == 52.0


def test_cal2_year_boundary_continuity() -> None:
    s = week_of_year_features(WEEKS, "sin").to_numpy()
    c = week_of_year_features(WEEKS, "cos").to_numpy()
    jumps = np.hypot(np.diff(s), np.diff(c))
    assert jumps.max() < 0.15


def test_calendar_loader_grid() -> None:
    df, rep = CalendarLoader().load_covariates(
        [],
        countries=["MEX", "BRA"],
        start=date(2024, 1, 3),
        end=None,
        fields=["week_of_year:sin", "week_of_year:cos"],
        options={"as_of": pd.Timestamp("2024-01-15")},
    )
    assert df["location"].tolist() == ["BRA"] * 3 + ["MEX"] * 3
    assert df["week_start"].min() == pd.Timestamp("2024-01-01")
    assert df["week_of_year:sin"].iloc[0] == 0.0
    assert rep.to_dict() == {}
    with pytest.raises(ConfigError):
        CalendarLoader().load_covariates(
            [],
            countries=["BRA"],
            start=date(2024, 1, 3),
            end=None,
            fields=["moon:sin"],
            options={"as_of": pd.Timestamp("2024-01-15")},
        )
    with pytest.raises(ConfigError):
        week_of_year_features(WEEKS, "tan")  # type: ignore[arg-type]

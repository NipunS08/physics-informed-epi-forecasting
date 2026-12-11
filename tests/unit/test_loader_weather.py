"""T-LOAD-WX-1..3."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import FIXTURES, seed
from stubs import FakeResponse, FakeSession, NoNetworkSession

from epiforecast.config import ConfigError
from epiforecast.data.cache import RawCache
from epiforecast.data.schema import SchemaError
from epiforecast.data.sources.weather import WeatherLoader, point_id

AS_OF = pd.Timestamp("2024-01-08")
PTS = {"BRA": [(-23.55, -46.63, 0.75), (-22.91, -43.17, 0.25)]}


def _setup(tmp_path, second_nan_week2: bool = False):
    base = json.loads((FIXTURES / "openmeteo_sample.json").read_text())
    other = json.loads(json.dumps(base))
    other["daily"]["temperature_2m_mean"] = [10.0] * 14
    other["daily"]["precipitation_sum"] = [4.0] * 14
    if second_nan_week2:
        other["daily"]["temperature_2m_mean"][7:] = [None] * 7
        other["daily"]["precipitation_sum"][7:] = [None] * 7
    seed(
        tmp_path,
        f"weather/{point_id(-23.55, -46.63)}",
        json.dumps(base).encode(),
        f"{point_id(-23.55, -46.63)}.json",
    )
    seed(
        tmp_path,
        f"weather/{point_id(-22.91, -43.17)}",
        json.dumps(other).encode(),
        f"{point_id(-22.91, -43.17)}.json",
    )
    cache = RawCache(tmp_path, offline=True, session=NoNetworkSession())
    loader = WeatherLoader()
    paths = loader.fetch(cache, ["BRA"], {"weather_points": PTS, "today": date(2024, 1, 20)})
    return loader.load_covariates(
        paths,
        countries=["BRA"],
        start=date(2024, 1, 1),
        end=None,
        fields=["temperature_2m_mean", "precipitation_sum"],
        options={"weather_points": PTS, "as_of": AS_OF},
    )


def test_wx1_weighted_mean_and_sum(tmp_path) -> None:
    df, _ = _setup(tmp_path)
    assert df["week_start"].tolist() == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-08")]
    # point A: temps 20..26 (mean 23), 27..33 (mean 30); point B: 10. Weights 0.75/0.25.
    np.testing.assert_allclose(
        df["temperature_2m_mean"], [0.75 * 23 + 0.25 * 10, 0.75 * 30 + 0.25 * 10]
    )
    # rain: A 0 then 7; B 28 per week
    np.testing.assert_allclose(df["precipitation_sum"], [0.25 * 28, 0.75 * 7 + 0.25 * 28])


def test_wx2_nan_renormalization(tmp_path) -> None:
    df, _ = _setup(tmp_path, second_nan_week2=True)
    np.testing.assert_allclose(df["temperature_2m_mean"], [0.75 * 23 + 0.25 * 10, 30.0])
    np.testing.assert_allclose(df["precipitation_sum"], [0.25 * 28, 7.0])


def test_wx3_zero_rainfall_preserved(tmp_path) -> None:
    pts = {"BRA": [(-23.55, -46.63, 1.0)]}
    base = (FIXTURES / "openmeteo_sample.json").read_bytes()
    seed(tmp_path, f"weather/{point_id(-23.55, -46.63)}", base, f"{point_id(-23.55, -46.63)}.json")
    cache = RawCache(tmp_path, offline=True, session=NoNetworkSession())
    loader = WeatherLoader()
    paths = loader.fetch(cache, ["BRA"], {"weather_points": pts, "today": date(2024, 1, 20)})
    df, _ = loader.load_covariates(
        paths,
        countries=["BRA"],
        start=date(2024, 1, 1),
        end=None,
        fields=["precipitation_sum"],
        options={"weather_points": pts, "as_of": AS_OF},
    )
    assert df["precipitation_sum"].tolist()[0] == 0.0


def test_errors(tmp_path) -> None:
    loader = WeatherLoader()
    with pytest.raises(ConfigError, match="no weather_points"):
        loader.fetch(RawCache(tmp_path, offline=True), ["MEX"], {"weather_points": PTS})
    with pytest.raises(ConfigError, match="unsupported fields"):
        loader.load_covariates(
            [],
            countries=["BRA"],
            start=date(2024, 1, 1),
            end=None,
            fields=["wind"],
            options={"weather_points": PTS, "as_of": AS_OF},
        )
    bad = tmp_path / "x.json"
    bad.write_text("{}")
    with pytest.raises(SchemaError, match="no 'daily' block"):
        loader.read_point(bad)


def test_fetch_pauses_between_uncached_calls(tmp_path, monkeypatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr("epiforecast.data.sources.weather.time.sleep", slept.append)
    body = (FIXTURES / "openmeteo_sample.json").read_bytes()
    s = FakeSession(lambda url, params: FakeResponse(body))
    cache = RawCache(tmp_path, session=s, sleep=lambda x: None)
    WeatherLoader().fetch(cache, ["BRA"], {"weather_points": PTS, "today": date(2024, 1, 20)})
    assert len(s.calls) == 2 and slept == [0.2]
    assert s.calls[0][1]["end_date"] == "2024-01-14" and s.calls[0][1]["timezone"] == "UTC"

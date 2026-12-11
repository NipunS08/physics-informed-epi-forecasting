"""Live smoke tests (opt-in: `make test-network`). One country (BRA) per source, temp cache.

Each test checks schema drift (expected raw columns are a subset of the live header), runs the
loader, validates the schema and asserts at least 100 'ok' weeks where the source is weekly.
"""

from __future__ import annotations

import json
import zipfile
from datetime import date

import pandas as pd
import pytest

from epiforecast.config import load_countries, load_disease_config
from epiforecast.data.cache import RawCache
from epiforecast.data.schema import validate_observations
from epiforecast.data.sources import flunet, fluview, opendengue, owid_covid, weather
from epiforecast.data.weekly import latest_complete_week

pytestmark = pytest.mark.network

TODAY = date.today()
AS_OF = latest_complete_week(TODAY)
POPS = {"BRA": 2.1e8, "USA": 3.4e8}


@pytest.fixture
def cache(tmp_path) -> RawCache:
    return RawCache(tmp_path)


def _ok_weeks(obs: pd.DataFrame) -> int:
    return int((obs["quality_flag"].astype(str) == "ok").sum())


def test_owid_live(cache) -> None:
    loader = owid_covid.LOADER
    (path,) = loader.fetch(cache, ["BRA"], {})
    header = pd.read_csv(path, nrows=0).columns
    assert set(owid_covid._USECOLS) <= set(header)
    obs, _ = loader.load_observations(
        [path],
        disease="covid",
        countries=["BRA"],
        start=date(2020, 3, 2),
        end=None,
        populations=POPS,
        options={"as_of": AS_OF},
    )
    validate_observations(obs)
    assert _ok_weeks(obs) >= 100


def test_flunet_live(cache) -> None:
    loader = flunet.LOADER
    paths = loader.fetch(cache, ["BRA"], {})
    header = pd.read_csv(paths[0], nrows=0).columns
    assert set(flunet.COLUMNS) <= set(header)
    obs, _ = loader.load_observations(
        paths,
        disease="flu",
        countries=["BRA"],
        start=date(2010, 1, 4),
        end=None,
        populations=POPS,
        options={"as_of": AS_OF},
    )
    validate_observations(obs)
    assert _ok_weeks(obs) >= 100


def test_opendengue_live(cache) -> None:
    cfg = load_disease_config("dengue")
    loader = opendengue.LOADER
    opts = {**cfg.data.loader_options, "as_of": AS_OF}
    (path,) = loader.fetch(cache, ["BRA"], opts)
    with zipfile.ZipFile(path) as zf, zf.open(zf.namelist()[0]) as fh:
        header = pd.read_csv(fh, nrows=0).columns
    assert set(opendengue.COLUMNS) <= set(header)
    obs, _ = loader.load_observations(
        [path],
        disease="dengue",
        countries=["BRA"],
        start=date(2014, 1, 6),
        end=None,
        populations=POPS,
        options=opts,
    )
    validate_observations(obs)
    assert _ok_weeks(obs) >= 100


def test_fluview_live(cache) -> None:
    loader = fluview.LOADER
    paths = loader.fetch(cache, ["USA"], {"today": TODAY, "start": "2010-01-04"})
    payload = json.loads(paths[0].read_text())
    assert payload["result"] == 1
    assert {"epiweek", "num_ili", "num_patients"} <= set(payload["epidata"][0])
    obs, _ = loader.load_observations(
        paths,
        disease="flu",
        countries=["USA"],
        start=date(2010, 1, 4),
        end=None,
        populations=POPS,
        options={"as_of": AS_OF},
    )
    validate_observations(obs)
    assert _ok_weeks(obs) >= 100


def test_weather_live(cache) -> None:
    reg = load_countries()
    p = reg.countries["BRA"].weather_points[0]
    pts = {"BRA": [(p.lat, p.lon, 1.0)]}
    loader = weather.LOADER
    paths = loader.fetch(cache, ["BRA"], {"weather_points": pts, "today": TODAY})
    df, _ = loader.load_covariates(
        paths,
        countries=["BRA"],
        start=date(2010, 1, 4),
        end=None,
        fields=list(weather.FIELDS),
        options={"weather_points": pts, "as_of": AS_OF},
    )
    assert df["temperature_2m_mean"].notna().sum() >= 100
    assert df["precipitation_sum"].notna().sum() >= 100

"""T-LOAD-OWID-1..4."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import FIXTURES, expected, seed
from stubs import NoNetworkSession

from epiforecast.config import ConfigError
from epiforecast.data.cache import RawCache, sha256_file
from epiforecast.data.sources.owid_covid import KEY, OwidCovidLoader

AS_OF = pd.Timestamp("2022-02-28")
POPS = {"BRA": 215e6, "MEX": 128e6}


@pytest.fixture
def owid(tmp_path):
    seed(tmp_path, KEY, FIXTURES / "owid_compact_sample.csv", "compact.csv")
    cache = RawCache(tmp_path, offline=True, session=NoNetworkSession())
    loader = OwidCovidLoader()
    return loader, loader.fetch(cache, ["BRA", "MEX"], {})


def _load(loader, paths, countries=("BRA", "MEX")):
    return loader.load_observations(
        paths,
        disease="covid",
        countries=list(countries),
        start=date(2022, 1, 3),
        end=None,
        populations=POPS,
        options={"as_of": AS_OF, "target_column": "new_cases"},
    )


def test_owid1_fixture_to_expected_frame(owid) -> None:
    loader, paths = owid
    obs, report = _load(loader, paths)
    version = sha256_file(paths[0])[:12]
    exp = expected(
        [
            {
                "location": "BRA",
                "week_start": "2022-01-03",
                "target": 28.0,
                "quality_flag": "ok",
                "population": 215e6,
            },
            {
                "location": "BRA",
                "week_start": "2022-01-10",
                "target": 4210.0,
                "quality_flag": "ok",
                "population": 215e6,
            },
            {
                "location": "BRA",
                "week_start": "2022-01-17",
                "target": np.nan,
                "quality_flag": "negative_revision",
                "population": 215e6,
            },
            {
                "location": "MEX",
                "week_start": "2022-01-03",
                "target": 35.0,
                "quality_flag": "ok",
                "population": 128e6,
            },
            {
                "location": "MEX",
                "week_start": "2022-01-10",
                "target": np.nan,
                "quality_flag": "missing",
                "population": 128e6,
            },
            {
                "location": "MEX",
                "week_start": "2022-01-17",
                "target": 35.0,
                "quality_flag": "ok",
                "population": 128e6,
            },
        ],
        disease="covid",
        target_name="cases",
        source="owid_covid",
        source_version=version,
    )
    pd.testing.assert_frame_equal(obs, exp)
    assert report.to_dict() == {"negative_revision": 1, "partial_week": 1}


def test_owid2_aggregate_code_rejected(owid) -> None:
    loader, paths = owid
    with pytest.raises(ConfigError, match="OWID aggregate codes"):
        _load(loader, paths, countries=("BRA", "OWID_WRL"))


def test_owid3_weekly_reporting_sum(owid) -> None:
    loader, paths = owid
    obs, _ = _load(loader, paths, countries=("BRA",))
    row = obs[obs["week_start"] == pd.Timestamp("2022-01-10")]
    assert row["target"].tolist() == [4210.0]


def test_owid4_covariates_no_forward_fill(owid) -> None:
    loader, paths = owid
    cov, report = loader.load_covariates(
        paths,
        countries=["BRA", "MEX"],
        start=date(2022, 1, 3),
        end=None,
        fields=["stringency_index", "people_vaccinated_per_hundred"],
        options={"as_of": AS_OF},
    )
    bra = cov[cov["location"] == "BRA"].set_index("week_start")
    assert bra["stringency_index"].tolist()[0] == 13.0
    assert np.isnan(bra["stringency_index"].tolist()[1])  # all-NaN week stays NaN
    assert bra["stringency_index"].tolist()[2] == 20.0
    vac = bra["people_vaccinated_per_hundred"].tolist()
    assert vac[0] == 7.0 and vac[1] == 9.0 and np.isnan(vac[2])  # no carry-forward
    assert report.to_dict()["partial_week:stringency_index"] == 1
    with pytest.raises(ConfigError, match="unsupported covariate fields"):
        loader.load_covariates(
            paths,
            countries=["BRA"],
            start=date(2022, 1, 3),
            end=None,
            fields=["new_deaths"],
            options={"as_of": AS_OF},
        )


def test_owid_populations(owid) -> None:
    loader, paths = owid
    pops = loader.load_populations(paths, ["BRA", "MEX", "ZZZ"])
    assert pops["location"].astype(str).tolist() == ["BRA", "MEX"]
    assert pops["population"].tolist() == [215e6, 128e6]
    assert str(pops["source_version"].dtype) == "string"


def test_owid_end_date_and_target_column(owid) -> None:
    loader, paths = owid
    obs, _ = loader.load_observations(
        paths,
        disease="covid",
        countries=["BRA"],
        start=date(2022, 1, 3),
        end=date(2022, 1, 12),
        populations=POPS,
        options={"as_of": AS_OF},
    )
    assert obs["week_start"].max() == pd.Timestamp("2022-01-10")
    with pytest.raises(ConfigError, match="new_cases"):
        loader.load_observations(
            paths,
            disease="covid",
            countries=["BRA"],
            start=date(2022, 1, 3),
            end=None,
            populations=POPS,
            options={"as_of": AS_OF, "target_column": "new_deaths"},
        )


def test_owid_offline_miss_and_no_network(tmp_path) -> None:
    cache = RawCache(tmp_path, offline=True, session=NoNetworkSession())
    with pytest.raises(FileNotFoundError):
        OwidCovidLoader().fetch(cache, ["BRA"], {})

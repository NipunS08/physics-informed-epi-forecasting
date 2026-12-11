"""T-LOAD-DEN-1..5."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import expected, opendengue_zip, seed
from stubs import NoNetworkSession

from epiforecast.config import ConfigError
from epiforecast.data.cache import RawCache
from epiforecast.data.sources.opendengue import OpenDengueLoader, release_url

AS_OF = pd.Timestamp("2014-03-03")
POPS = {"BRA": 200e6, "MEX": 120e6, "IND": 1.3e9}
OPTS = {
    "release": "V1.4",
    "temporal_resolution": "Week",
    "case_definition_priority": ["Total", "Probable", "Confirmed"],
    "as_of": AS_OF,
}


@pytest.fixture
def loaded(tmp_path):
    seed(
        tmp_path,
        "opendengue/national",
        opendengue_zip(tmp_path),
        "National_extract_V1_4.zip",
        source_version="V1.4",
    )
    cache = RawCache(tmp_path, offline=True, session=NoNetworkSession())
    loader = OpenDengueLoader()
    paths = loader.fetch(cache, ["BRA", "MEX", "IND"], OPTS)
    return loader.load_observations(
        paths,
        disease="dengue",
        countries=["BRA", "MEX", "IND"],
        start=date(2013, 12, 30),
        end=None,
        populations=POPS,
        options=OPTS,
    )


def test_den1_fixture_to_expected_frame(loaded) -> None:
    obs, report = loaded
    const = {
        "disease": "dengue",
        "target_name": "dengue_cases",
        "source": "opendengue",
        "source_version": "V1.4",
    }
    exp = expected(
        [
            {
                "location": "BRA",
                "week_start": "2013-12-30",
                "target": 100.0,
                "quality_flag": "ok",
                "population": 200e6,
            },
            {
                "location": "BRA",
                "week_start": "2014-01-06",
                "target": 120.0,
                "quality_flag": "ok",
                "population": 200e6,
            },
            {
                "location": "BRA",
                "week_start": "2014-01-13",
                "target": np.nan,
                "quality_flag": "source_gap",
                "population": 200e6,
            },
            {
                "location": "BRA",
                "week_start": "2014-01-20",
                "target": 90.0,
                "quality_flag": "ok",
                "population": 200e6,
            },
            {
                "location": "MEX",
                "week_start": "2014-01-06",
                "target": 10.0,
                "quality_flag": "ok",
                "population": 120e6,
            },
            {
                "location": "MEX",
                "week_start": "2014-01-13",
                "target": np.nan,
                "quality_flag": "missing",
                "population": 120e6,
            },
            {
                "location": "MEX",
                "week_start": "2014-01-20",
                "target": 15.0,
                "quality_flag": "ok",
                "population": 120e6,
            },
        ],
        **const,
    )
    pd.testing.assert_frame_equal(obs, exp)
    assert report.to_dict() == {
        "bad_period_length": 1,
        "duplicate_period": 2,
        "no_usable_rows": 1,
        "non_weekly_resolution": 3,
    }
    assert report.warnings == ["dengue/IND: no usable rows from opendengue"]


def test_den2_sunday_start_mapping(loaded) -> None:
    obs, _ = loaded
    assert obs["week_start"].min() == pd.Timestamp("2013-12-30")  # 2013-12-29 -> 2013-12-30
    assert (obs["week_start"].dt.day_of_week == 0).all()


def test_den3_monthly_dropped_and_counted(loaded) -> None:
    obs, report = loaded
    assert 999.0 not in obs["target"].tolist() and 500.0 not in obs["target"].tolist()
    assert report.counts["non_weekly_resolution"] == 3


def test_den4_duplicate_resolution(loaded) -> None:
    obs, report = loaded
    bra = obs[(obs["location"] == "BRA") & (obs["week_start"] == pd.Timestamp("2014-01-06"))]
    assert bra["target"].tolist() == [120.0]  # Total beats Confirmed
    mex = obs[(obs["location"] == "MEX") & (obs["week_start"] == pd.Timestamp("2014-01-20"))]
    assert mex["target"].tolist() == [15.0]  # same definition: latest UUID wins
    assert report.counts["duplicate_period"] == 2


def test_den5_bad_period_length(loaded) -> None:
    obs, report = loaded
    assert 300.0 not in obs["target"].tolist()
    assert report.counts["bad_period_length"] == 1


def test_release_pinning_and_url() -> None:
    url, filename = release_url("V1.4")
    assert url.endswith("/data/releases/V1.4/National_extract_V1_4.zip")
    assert filename == "National_extract_V1_4.zip"
    with pytest.raises(ConfigError, match="must pin a release"):
        OpenDengueLoader().fetch(RawCache(offline=True), ["BRA"], {"release": "latest"})


def test_weekly_countries(tmp_path) -> None:
    p = seed(
        tmp_path,
        "opendengue/national",
        opendengue_zip(tmp_path),
        "National_extract_V1_4.zip",
        source_version="V1.4",
    )
    assert OpenDengueLoader().weekly_countries(p) == ["BRA", "MEX"]

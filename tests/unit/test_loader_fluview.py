"""T-LOAD-FV-1..2."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import FIXTURES, expected, seed
from stubs import FakeResponse, FakeSession, NoNetworkSession

from epiforecast.data.cache import RawCache
from epiforecast.data.schema import SchemaError
from epiforecast.data.sources.fluview import FluViewLoader, mmwr_week_start, to_epiweek

AS_OF = pd.Timestamp("2024-02-26")


def _load(tmp_path, src):
    seed(tmp_path, "fluview/nat", src, "nat.json")
    cache = RawCache(tmp_path, offline=True, session=NoNetworkSession())
    loader = FluViewLoader()
    paths = loader.fetch(cache, ["USA"], {"today": date(2024, 3, 1)})
    return loader.load_observations(
        paths,
        disease="flu",
        countries=["USA"],
        start=date(2024, 1, 1),
        end=None,
        populations={"USA": 3.3e8},
        options={"as_of": AS_OF},
    )


def test_fv1_fixture_to_expected(tmp_path) -> None:
    obs, report = _load(tmp_path, FIXTURES / "fluview_sample.json")
    exp = expected(
        [
            {
                "week_start": "2024-01-01",
                "target": 1000.0,
                "denominator": 20000.0,
                "quality_flag": "ok",
            },
            {
                "week_start": "2024-01-08",
                "target": 800.0,
                "denominator": 19000.0,
                "quality_flag": "ok",
            },
            {
                "week_start": "2024-01-15",
                "target": np.nan,
                "denominator": np.nan,
                "quality_flag": "missing",
            },
            {
                "week_start": "2024-01-22",
                "target": 700.0,
                "denominator": 18000.0,
                "quality_flag": "ok",
            },
        ],
        disease="flu_ili",
        location="USA",
        target_name="ili",
        population=3.3e8,
        source="fluview",
        source_version="2026-12-11",
    )
    pd.testing.assert_frame_equal(obs, exp)
    assert report.to_dict() == {}


def test_fv2_result_not_one_raises(tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"epidata": [], "result": -2, "message": "no results"}))
    with pytest.raises(SchemaError, match="result=-2: no results"):
        _load(tmp_path / "c", bad)


def test_mmwr_conversions() -> None:
    assert mmwr_week_start(202401) == pd.Timestamp("2023-12-31")
    assert mmwr_week_start(202101) == pd.Timestamp("2021-01-03")
    assert mmwr_week_start(202053) == pd.Timestamp("2020-12-27")
    assert to_epiweek(pd.Timestamp("2024-01-03")) == 202401
    assert to_epiweek(pd.Timestamp("2021-01-01")) == 202053
    assert to_epiweek(pd.Timestamp("2010-01-04")) == 201001


def test_fetch_builds_epiweek_range(tmp_path) -> None:
    body = (FIXTURES / "fluview_sample.json").read_bytes()
    s = FakeSession(lambda url, params: FakeResponse(body))
    cache = RawCache(tmp_path, session=s, sleep=lambda x: None)
    FluViewLoader().fetch(cache, ["USA"], {"today": date(2024, 3, 1), "start": "2010-01-04"})
    assert s.calls[0][1] == {"regions": "nat", "epiweeks": "201001-202408"}

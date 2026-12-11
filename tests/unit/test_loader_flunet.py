"""T-LOAD-FLU-1..4."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import FIXTURES, expected, seed
from stubs import NoNetworkSession

from epiforecast.config import ConfigError
from epiforecast.data.cache import RawCache
from epiforecast.data.schema import SchemaError
from epiforecast.data.sources.flunet import FluNetLoader, request_params

AS_OF = pd.Timestamp("2023-02-27")
POPS = {"BRA": 215e6, "MEX": 128e6}


def _cache(tmp_path, src=FIXTURES / "flunet_sample.csv"):
    for c in ("BRA", "MEX"):
        seed(tmp_path, f"flunet/{c}", src, f"{c}.csv")
    return RawCache(tmp_path, offline=True, session=NoNetworkSession())


def _load(tmp_path, **options):
    loader = FluNetLoader()
    paths = loader.fetch(_cache(tmp_path), ["BRA"], {})
    return loader.load_observations(
        paths,
        disease="flu",
        countries=["BRA"],
        start=date(2023, 1, 2),
        end=None,
        populations=POPS,
        options={"as_of": AS_OF, **options},
    )


def test_flu1_fixture_to_expected_frame(tmp_path) -> None:
    obs, report = _load(tmp_path)
    const = {
        "disease": "flu",
        "location": "BRA",
        "target_name": "lab_positives",
        "population": 215e6,
        "source": "flunet",
        "source_version": "2026-12-11",
    }
    exp = expected(
        [
            {
                "week_start": "2023-01-02",
                "target": 97.0,
                "denominator": 7519.0,
                "quality_flag": "ok",
            },
            {"week_start": "2023-01-09", "target": 6.0, "denominator": 100.0, "quality_flag": "ok"},
            {
                "week_start": "2023-01-16",
                "target": np.nan,
                "denominator": np.nan,
                "quality_flag": "missing",
            },
            {"week_start": "2023-01-23", "target": 0.0, "denominator": 50.0, "quality_flag": "ok"},
            {
                "week_start": "2023-01-30",
                "target": np.nan,
                "denominator": 10.0,
                "quality_flag": "source_gap",
            },
        ],
        **const,
    )
    pd.testing.assert_frame_equal(obs, exp)
    assert report.to_dict() == {"inf_all_reconstructed": 1}


def test_flu2_origin_aggregation_matches_guide_example(tmp_path) -> None:
    obs, _ = _load(tmp_path)
    row = obs.iloc[0]
    assert (row["target"], row["denominator"]) == (97.0, 7519.0)


def test_flu3_sentinel_only(tmp_path) -> None:
    obs, report = _load(tmp_path, origin_sources=["SENTINEL"])
    assert obs["week_start"].dt.strftime("%m-%d").tolist() == ["01-02", "01-09", "01-16", "01-23"]
    assert obs["target"].tolist()[0] == 3.0 and obs["denominator"].tolist()[0] == 46.0
    assert obs["quality_flag"].astype(str).tolist() == ["ok", "missing", "missing", "ok"]
    assert report.to_dict()["origin_source_excluded"] == 3
    with pytest.raises(ConfigError, match="unknown origin_sources"):
        _load(tmp_path / "x", origin_sources=["HOSPITAL"])


def test_flu4_non_monday_raises(tmp_path) -> None:
    bad = tmp_path / "bad.csv"
    text = (FIXTURES / "flunet_sample.csv").read_text().replace("2023-01-09", "2023-01-10")
    bad.write_text(text)
    with pytest.raises(SchemaError, match="not a Monday"):
        _load_from(tmp_path / "c", bad)


def _load_from(root, src):
    loader = FluNetLoader()
    paths = loader.fetch(_cache(root, src), ["BRA"], {})
    return loader.load_observations(
        paths,
        disease="flu",
        countries=["BRA"],
        start=date(2023, 1, 2),
        end=None,
        populations=POPS,
        options={"as_of": AS_OF},
    )


def test_denominator_below_target_dropped(tmp_path) -> None:
    loader = FluNetLoader()
    paths = loader.fetch(_cache(tmp_path), ["MEX"], {})
    obs, report = loader.load_observations(
        paths,
        disease="flu",
        countries=["MEX"],
        start=date(2023, 1, 2),
        end=None,
        populations=POPS,
        options={"as_of": AS_OF},
    )
    assert obs["target"].tolist() == [5.0, 6.0]
    assert obs["denominator"].tolist()[0] == 20.0 and np.isnan(obs["denominator"].tolist()[1])
    assert report.to_dict()["denominator_below_target"] == 1


def test_missing_columns_and_params(tmp_path) -> None:
    bad = tmp_path / "cols.csv"
    bad.write_text("COUNTRY_CODE,ISO_WEEKSTARTDATE\nBRA,2023-01-02\n")
    with pytest.raises(SchemaError, match="FluNet columns missing"):
        _load_from(tmp_path / "c", bad)
    p = request_params("BRA")
    assert p["$filter"] == "COUNTRY_CODE eq 'BRA'" and p["$format"] == "csv"
    with pytest.raises(ConfigError):
        _load(tmp_path / "d", target_column="INF_A")

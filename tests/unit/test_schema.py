"""T-SCH-1..14 and T-LEAK-2: standard data format."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from epiforecast.data.reports import DropReport
from epiforecast.data.schema import (
    OBSERVATION_COLUMNS,
    SchemaError,
    coerce_covariates,
    coerce_observations,
    empty_observations,
    filter_as_of,
    validate_covariates,
    validate_observations,
)
from epiforecast.paths import REPO_ROOT


def obs(n: int = 4, **overrides) -> pd.DataFrame:
    weeks = pd.date_range("2022-12-26", periods=n, freq="W-MON")
    cal = weeks.isocalendar()
    df = pd.DataFrame(
        {
            "disease": "flu",
            "location": "BRA",
            "week_start": weeks,
            "iso_year": cal["year"].to_numpy(),
            "iso_week": cal["week"].to_numpy(),
            "target": np.arange(n, dtype=float) + 1,
            "target_name": "lab_positives",
            "denominator": 100.0,
            "population": 2.15e8,
            "quality_flag": "ok",
            "source": "flunet",
            "source_version": "2026-12-11",
        }
    )
    for k, v in overrides.items():
        df[k] = v
    return coerce_observations(df)


def bad(df: pd.DataFrame, pattern: str) -> None:
    with pytest.raises(SchemaError, match=pattern):
        validate_observations(df)


def test_valid_frame_and_empty() -> None:
    validate_observations(obs())
    e = empty_observations()
    assert list(e.columns) == list(OBSERVATION_COLUMNS)
    validate_observations(coerce_observations(e))


def test_sch1_columns_and_order() -> None:
    df = obs()
    bad(df[[*reversed(df.columns)]], r"\(set and order\)")
    bad(df.drop(columns="denominator"), r"\(set and order\)")


def test_sch1b_dtypes() -> None:
    df = obs()
    df["iso_week"] = df["iso_week"].astype("int64")
    bad(df, "column 'iso_week' has dtype int64, expected int8")


def test_sch2_key_unique_and_not_nan() -> None:
    df = obs()
    dup = pd.concat([df, df.iloc[[1]]]).sort_values("week_start", kind="mergesort")
    bad(dup.reset_index(drop=True), "not unique")
    df2 = obs()
    df2.loc[0, "week_start"] = pd.NaT
    bad(df2, "NaN in key columns")


def test_sch3_mondays() -> None:
    df = obs()
    df.loc[1, "week_start"] = pd.Timestamp("2023-01-03")
    bad(df, r"week_start is not a Monday in 1 rows")


def test_sch4_iso_consistency() -> None:
    df = obs()
    df.loc[0, "iso_week"] = 5
    bad(df, "iso_year/iso_week inconsistent")


def test_sch5_negative_and_nan_flag_rules() -> None:
    bad(obs(target=[1.0, -2.0, 3.0, 4.0]), "negative target")
    bad(obs(target=[1.0, np.nan, 3.0, 4.0]), "target NaN must coincide")
    bad(obs(quality_flag=["ok", "missing", "ok", "ok"]), "target NaN must coincide")
    bad(obs(quality_flag="weird", target=np.nan), r"unknown quality_flag values \['weird'\]")
    bad(obs(target=[1.0, np.inf, 3.0, 4.0]), "target contains inf")
    validate_observations(
        obs(target=[1.0, np.nan, 3.0, 4.0], quality_flag=["ok", "missing", "ok", "ok"])
    )


def test_sch6_population() -> None:
    bad(obs(population=[1.0, 2.0, 1.0, 1.0]), "population not constant within location")
    bad(obs(population=0.0), "population must be > 0")


def test_sch7_denominator() -> None:
    bad(obs(denominator=2.0), "target exceeds denominator")
    validate_observations(obs(denominator=np.nan))


def test_sch8_sorted() -> None:
    df = obs().iloc[::-1].reset_index(drop=True)
    bad(df, "rows not sorted")


def test_sch9_gap_free() -> None:
    df = obs(5).drop(index=2).reset_index(drop=True)
    bad(df, r"weekly range has gaps \(missing rows\) for \['flu/BRA'\]")


def test_sch10_reports_all_violations() -> None:
    df = obs(target=[1.0, -2.0, 3.0, 4.0], population=[1.0, 2.0, 1.0, 1.0], denominator=3.5)
    with pytest.raises(SchemaError) as exc:
        validate_observations(df)
    msg = str(exc.value)
    for part in ("negative target", "population not constant", "target exceeds denominator"):
        assert part in msg


def cov(**overrides) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "location": ["BRA", "BRA", "MEX"],
            "week_start": pd.to_datetime(["2023-01-02", "2023-01-09", "2023-01-02"]),
            "temperature_c": [24.0, np.nan, 18.0],
        }
    )
    for k, v in overrides.items():
        df[k] = v
    return coerce_covariates(df, ["temperature_c"])


def test_cov_valid() -> None:
    validate_covariates(cov(), ["temperature_c"])


def test_sch11_cov_missing_fixed_and_expected() -> None:
    with pytest.raises(SchemaError, match="missing fixed covariate columns"):
        validate_covariates(cov().drop(columns="location"), ["temperature_c"])
    with pytest.raises(SchemaError, match=r"missing covariate columns \['rainfall_mm'\]"):
        validate_covariates(cov(), ["temperature_c", "rainfall_mm"])


def test_sch12_cov_key_and_mondays() -> None:
    df = cov()
    df.loc[1, "week_start"] = pd.Timestamp("2023-01-02")
    with pytest.raises(SchemaError, match="not unique"):
        validate_covariates(df, ["temperature_c"])
    df = cov()
    df.loc[0, "week_start"] = pd.Timestamp("2023-01-03")
    with pytest.raises(SchemaError, match="not a Monday"):
        validate_covariates(df, ["temperature_c"])


def test_sch13_cov_dtype_and_inf() -> None:
    df = cov()
    df["temperature_c"] = df["temperature_c"].astype("float32")
    with pytest.raises(SchemaError, match="expected float64"):
        validate_covariates(df, ["temperature_c"])
    with pytest.raises(SchemaError, match="contains inf"):
        validate_covariates(cov(temperature_c=[1.0, np.inf, 2.0]), ["temperature_c"])


def test_sch14_cov_sorted() -> None:
    df = cov().iloc[::-1].reset_index(drop=True)
    with pytest.raises(SchemaError, match="rows not sorted"):
        validate_covariates(df, ["temperature_c"])


def test_coerce_missing_column() -> None:
    with pytest.raises(SchemaError, match="missing observation columns"):
        coerce_observations(obs().drop(columns="source"))


def test_leak2_filter_as_of() -> None:
    df = obs(6)  # weeks from 2022-12-26
    cutoff = pd.Timestamp("2023-01-16")  # Monday
    out = filter_as_of(df, cutoff)
    assert out["week_start"].max() == pd.Timestamp("2023-01-09")  # ended Sunday 01-15
    assert (out["week_start"] + pd.Timedelta(days=7) <= cutoff).all()
    assert pd.Timestamp("2023-01-16") not in set(out["week_start"])
    lagged = filter_as_of(df, cutoff, horizon_weeks=1)
    assert lagged["week_start"].max() == pd.Timestamp("2023-01-02")
    with pytest.raises(ValueError, match="Monday"):
        filter_as_of(df, pd.Timestamp("2023-01-17"))
    with pytest.raises(ValueError, match=">= 0"):
        filter_as_of(df, cutoff, horizon_weeks=-1)


def test_drop_report() -> None:
    a = DropReport("x")
    a.add("neg", 2)
    a.add("neg", 1)
    a.add("zero", 0)
    b = DropReport("x", {"gap": 4})
    assert a.merge(b).to_dict() == {"gap": 4, "neg": 3}
    assert a.to_dict() == {"neg": 3}
    with pytest.raises(ValueError):
        a.add("neg", -1)


def test_docs_cover_every_column() -> None:
    text = (REPO_ROOT / "docs" / "standard_format.md").read_text()
    documented = set(re.findall(r"^\| `([a-z_0-9]+)`", text, flags=re.M))
    expected = set(OBSERVATION_COLUMNS) | {
        "location",
        "week_start",
        "stringency_index",
        "people_vaccinated_per_100",
        "woy_sin",
        "woy_cos",
        "temperature_c",
        "rainfall_mm",
    }
    assert expected <= documented, sorted(expected - documented)

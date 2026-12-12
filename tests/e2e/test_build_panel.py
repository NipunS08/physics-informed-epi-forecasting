"""T-E2E-1..3 and T-REPRO-1: fixtures -> processed artifacts, offline and deterministic."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import yaml
from helpers import FIXTURES, covariants_json, humidity_json, opendengue_zip, seed, weather_json
from stubs import NoNetworkSession

from epiforecast.config import load_countries, parse_disease_config
from epiforecast.data.cache import RawCache
from epiforecast.data.panel import build_panel, read_covariates, read_observations
from epiforecast.data.schema import validate_covariates, validate_observations
from epiforecast.data.sources.weather import point_id
from epiforecast.paths import CONFIGS_DIR

COUNTRIES = ["BRA", "MEX"]
STARTS = {"covid": "2022-01-03", "flu": "2023-01-02", "dengue": "2013-12-30"}


def fixture_configs(tmp: Path) -> dict[str, Path]:
    out = {}
    for name, start in STARTS.items():
        d = yaml.safe_load((CONFIGS_DIR / "diseases" / f"{name}.yaml").read_text())
        d["data"]["countries"] = COUNTRIES
        d["data"]["start"] = start
        p = tmp / f"{name}.yaml"
        p.write_text(yaml.safe_dump(d))
        out[name] = p
    return out


def seed_fixture_cache(root: Path) -> None:
    seed(root, "owid_covid/compact", FIXTURES / "owid_compact_sample.csv", "compact.csv")
    lines = (FIXTURES / "flunet_sample.csv").read_text().splitlines()
    for c in COUNTRIES:  # one file per country, as the API returns them
        body = "\n".join([lines[0], *[ln for ln in lines[1:] if ln.startswith(c)]]) + "\n"
        seed(root, f"flunet/{c}", body.encode(), f"{c}.csv")
    seed(
        root,
        "opendengue/national",
        opendengue_zip(root),
        "National_extract_V1_4.zip",
        source_version="V1.4",
    )
    reg = load_countries()
    for c in COUNTRIES:
        for i, p in enumerate(reg.countries[c].weather_points):
            pid = point_id(p.lat, p.lon)
            body = weather_json(p.lat, p.lon, "2013-12-30", "2026-12-06", offset=float(i))
            seed(root, f"weather/{pid}", body, f"{pid}.json")
            hum = humidity_json(p.lat, p.lon, "2013-12-30", "2026-12-06", offset=float(i))
            seed(root, f"weather_humidity/{pid}", hum, f"{pid}.json")
    seed(root, "covariants/clusters", covariants_json(), "EUClusters_data.json")


def build(tmp: Path, out: Path):
    raw = tmp / "raw"
    if not (raw / "MANIFEST.json").exists():
        seed_fixture_cache(raw)
    cfgs = {
        n: parse_disease_config(yaml.safe_load(p.read_text()))
        for n, p in fixture_configs(tmp).items()
    }
    cache = RawCache(raw, offline=True, session=NoNetworkSession())
    return build_panel(cfgs, load_countries(), cache=cache, out_dir=out)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_e2e1_build_from_fixtures(tmp_path) -> None:
    art = build(tmp_path, tmp_path / "out")
    for p in (art.observations_path, art.covariates_path, art.populations_path, art.metadata_path):
        assert p.is_file()
    obs = read_observations(art.observations_path)
    validate_observations(obs)
    assert set(obs["disease"].astype(str)) == {"covid", "flu", "dengue"}
    cov = read_covariates(art.covariates_path)
    expected_cov = [
        "people_vaccinated_per_100",
        "rainfall_mm",
        "specific_humidity_gkg",
        "stringency_index",
        "temperature_c",
        "variant_novel_share",
        "woy_cos",
        "woy_sin",
    ]
    validate_covariates(cov, expected_cov)
    assert set(cov["location"].astype(str)) == set(COUNTRIES)
    assert cov["woy_sin"].notna().all()
    m = art.metadata
    assert m["as_of"] == "2026-11-30"  # snapshot date 2026-12-11 -> last complete week
    assert m["row_counts"] == {"covid": 6, "dengue": 7, "flu": 7}
    assert m["locations"]["dengue"] == ["BRA", "MEX"]
    assert set(m["built_from"]["configs"]) == {"covid", "flu", "dengue"}
    assert {r["key"] for r in m["built_from"]["raw"]} >= {
        "owid_covid/compact",
        "flunet/BRA",
        "opendengue/national",
    }
    on_disk = json.loads(art.metadata_path.read_text())
    assert on_disk == m and list(on_disk) == sorted(on_disk)


def test_e2e1_drops_equal_sum_of_fixture_reports(tmp_path) -> None:
    m = build(tmp_path, tmp_path / "out").metadata
    assert m["drops"]["owid_covid"] == {
        "negative_revision": 1,
        "partial_week": 1,
        "partial_week:people_vaccinated_per_hundred": 1,
        "partial_week:stringency_index": 1,
    }
    assert m["drops"]["flunet"] == {"denominator_below_target": 1, "inf_all_reconstructed": 1}
    assert m["drops"]["opendengue"] == {
        "bad_period_length": 1,
        "duplicate_period": 2,
        "non_weekly_resolution": 1,
    }


def test_repro1_byte_identical(tmp_path) -> None:
    a = build(tmp_path, tmp_path / "a")
    b = build(tmp_path, tmp_path / "b")
    for pa_, pb_ in [
        (a.observations_path, b.observations_path),
        (a.covariates_path, b.covariates_path),
        (a.populations_path, b.populations_path),
        (a.metadata_path, b.metadata_path),
    ]:
        assert sha(pa_) == sha(pb_), pa_.name


def _cli(args: list[str], data_dir: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "EPIFORECAST_DATA_DIR": str(data_dir)}
    return subprocess.run(
        [sys.executable, "-m", "epiforecast.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_e2e2_cli_offline(tmp_path) -> None:
    data = tmp_path / "data"
    seed_fixture_cache(data / "raw")
    paths = fixture_configs(tmp_path)
    res = _cli(["build-data", "--offline", "--diseases", *map(str, paths.values())], data)
    assert res.returncode == 0, res.stderr
    assert "as_of: 2026-11-30" in res.stdout and "dengue" in res.stdout
    assert (data / "processed" / "panel.parquet").is_file()


def test_e2e3_broken_yaml_exit_2(tmp_path) -> None:
    d = yaml.safe_load((CONFIGS_DIR / "diseases" / "covid.yaml").read_text())
    d["model"]["trasitions"] = []
    bad = tmp_path / "broken.yaml"
    bad.write_text(yaml.safe_dump(d))
    res = _cli(["build-data", "--offline", "--diseases", str(bad)], tmp_path / "data")
    assert res.returncode == 2
    assert "broken.yaml" in res.stderr and "model.trasitions" in res.stderr


def test_cli_offline_without_cache_exit_4(tmp_path) -> None:
    res = _cli(["build-data", "--offline", "--diseases", "covid"], tmp_path / "empty")
    assert res.returncode == 4
    assert "run `make data` online first" in res.stderr


def test_cli_show_model() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "epiforecast.cli", "show-model", "dengue"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "7 compartments + 1 counter(s), 10 transitions" in res.stdout
    assert "dSh/dt = - human_infection + human_waning" in res.stdout


def test_coverage_report_from_fixture_panel(tmp_path) -> None:
    from epiforecast.data.coverage import coverage_table, qualifies, write_coverage_report

    art = build(tmp_path, tmp_path / "out")
    obs = read_observations(art.observations_path)
    cov = coverage_table(obs)
    assert len(cov) == 6
    bra_covid = cov[(cov["location"] == "BRA") & (cov["disease"] == "covid")].iloc[0]
    assert (bra_covid["n_weeks"], bra_covid["n_ok"], bra_covid["n_negative_revisions"]) == (3, 2, 1)
    q = qualifies(cov, min_weeks=1, max_missing_share=0.5)
    assert q.to_dict() == {"BRA": True, "MEX": True}
    assert not qualifies(cov).any()
    out = tmp_path / "coverage.md"
    write_coverage_report(obs, out, min_weeks=1, max_missing_share=0.5, snapshot_ids=["x"])
    text = out.read_text()
    assert "**Qualifying all-three set (2):** `BRA`, `MEX`" in text and "`x`" in text


def test_zero_rows_for_a_disease_is_an_error(tmp_path) -> None:
    from epiforecast.data.schema import SchemaError

    raw = tmp_path / "raw"
    seed_fixture_cache(raw)
    cfgs = {
        n: parse_disease_config(yaml.safe_load(p.read_text()))
        for n, p in fixture_configs(tmp_path).items()
    }
    d = cfgs["dengue"].model_dump(mode="json")
    d["data"]["start"] = "2025-01-06"
    cfgs["dengue"] = parse_disease_config(d)
    with pytest.raises(SchemaError, match="returned zero rows"):
        build_panel(
            cfgs, load_countries(), cache=RawCache(raw, offline=True), out_dir=tmp_path / "o"
        )


def test_injected_today(tmp_path) -> None:
    raw = tmp_path / "raw"
    seed_fixture_cache(raw)
    cfgs = {
        n: parse_disease_config(yaml.safe_load(p.read_text()))
        for n, p in fixture_configs(tmp_path).items()
    }
    art = build_panel(
        cfgs,
        load_countries(),
        cache=RawCache(raw, offline=True),
        out_dir=tmp_path / "o",
        today=date(2023, 1, 25),
    )
    assert art.metadata["as_of"] == "2023-01-16"
    obs = pd.read_parquet(art.observations_path)
    assert pd.to_datetime(obs["week_start"]).max() <= pd.Timestamp("2023-01-16")

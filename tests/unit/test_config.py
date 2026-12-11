"""T-CFG-1..14: config schema and loader."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from epiforecast.config import (
    ConfigError,
    CountryConfig,
    check_countries,
    config_hash,
    load_all_diseases,
    load_countries,
    load_disease_config,
    parse_disease_config,
)
from epiforecast.config.schema import CountryRegistry


def _err(data, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        parse_disease_config(data, origin="test.yaml")


# --- T-CFG-1..12: negative cases -------------------------------------------------------


def test_cfg1_unknown_key(raw_config) -> None:
    d = raw_config()
    d["model"]["trasitions"] = []
    _err(d, r"model\.trasitions: Extra inputs are not permitted")


def test_cfg2_unknown_compartment(raw_config) -> None:
    d = raw_config()
    d["model"]["transitions"][1]["target"] = "X"
    _err(d, "transition 'progression': unknown compartment 'X'")


def test_cfg3_duplicate_transition(raw_config) -> None:
    d = raw_config()
    d["model"]["transitions"].append(dict(d["model"]["transitions"][1]))
    _err(d, "duplicate transition name 'progression'")


def test_cfg4_counter_missing_transition(raw_config) -> None:
    d = raw_config()
    d["model"]["counters"] = {"C": "nope"}
    _err(d, "counter 'C' refers to unknown transition 'nope'")


def test_cfg5_missing_parameter(raw_config) -> None:
    d = raw_config()
    del d["model"]["parameters"]["sigma"]
    _err(d, "parameter 'sigma' is referenced but not declared")


def test_cfg6_unused_parameter(raw_config) -> None:
    d = raw_config()
    d["model"]["parameters"]["zeta"] = {"init": 1.0, "lower": 0.5, "upper": 2.0}
    _err(d, r"unused parameters \['zeta'\]")


def test_cfg7_lower_gt_upper(raw_config) -> None:
    d = raw_config()
    d["model"]["parameters"]["beta"] = {"init": 1.0, "lower": 2.0, "upper": 1.0}
    _err(d, "lower > upper")


def test_cfg8_init_out_of_bounds(raw_config) -> None:
    d = raw_config()
    d["model"]["parameters"]["beta"]["init"] = 10.0
    _err(d, r"init 10.0 out of bounds \[0.01, 3.0\]")


def test_cfg9_log_scale_zero_lower(raw_config) -> None:
    d = raw_config()
    d["model"]["parameters"]["omega"] = {"init": 0.0, "lower": 0.0, "upper": 0.03}
    _err(d, r"parameter 'omega': log_scale requires lower > 0 \(got 0.0\)")


def test_cfg10_cross_group_transition(raw_config) -> None:
    d = raw_config("dengue")
    d["model"]["transitions"][0]["target"] = "Ev"
    _err(d, "transition 'human_infection' crosses groups")


def test_cfg11_bad_iso3_pattern() -> None:
    with pytest.raises(ValueError, match="String should match pattern"):
        CountryConfig(
            iso3="Br",
            name="x",
            hemisphere="south",
            weather_points=[{"lat": 0, "lon": 0, "weight": 1}],
        )


def test_cfg12_start_after_end(raw_config) -> None:
    d = raw_config()
    d["data"]["end"] = "2019-01-01"
    _err(d, "data.start must be before data.end")


# --- extra negative cases ---------------------------------------------------------------


def test_source_and_target_null(raw_config) -> None:
    d = raw_config()
    d["model"]["transitions"][3]["source"] = None
    d["model"]["transitions"][3]["target"] = None
    _err(d, "source and target cannot both be null")


def test_observation_counter_unknown(raw_config) -> None:
    d = raw_config()
    d["observation"]["counter"] = "Z"
    _err(d, "observation.counter 'Z' is not a model counter")


def test_registry_key_mismatch() -> None:
    pt = {"lat": 0, "lon": 0, "weight": 1}
    with pytest.raises(ValueError, match="registry key 'BRA' != iso3 'MEX'"):
        CountryRegistry(
            countries={
                "BRA": {
                    "iso3": "MEX",
                    "name": "m",
                    "hemisphere": "tropical",
                    "weather_points": [pt],
                }
            }
        )


def test_error_names_file(tmp_path: Path, raw_config) -> None:
    d = raw_config()
    d["model"]["trasitions"] = []
    p = tmp_path / "broken.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(ConfigError, match=r"broken\.yaml: model\.trasitions"):
        load_disease_config(p)


def test_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_disease_config("no_such_disease")


def test_invalid_yaml(tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("model: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_disease_config(p)


# --- T-CFG-13/14 ------------------------------------------------------------------------


def test_cfg13_all_configs_load_and_countries_exist() -> None:
    cfgs = load_all_diseases()
    reg = load_countries()
    assert set(cfgs) == {"covid", "flu", "dengue"}
    for cfg in cfgs.values():
        check_countries(cfg, reg)
        assert cfg.model.time_unit == "day"


def test_check_countries_rejects_unknown(raw_config) -> None:
    d = raw_config()
    d["data"]["countries"] = ["BRA", "ZZZ"]
    cfg = parse_disease_config(d)
    with pytest.raises(ConfigError, match=r"\['ZZZ'\] not in countries.yaml"):
        check_countries(cfg, load_countries())


def test_cfg14_config_hash_stability(tmp_path: Path, raw_config) -> None:
    from epiforecast.paths import CONFIGS_DIR

    original = (CONFIGS_DIR / "diseases" / "covid.yaml").read_text()
    h0 = config_hash(load_disease_config("covid"))
    # comments and key order do not matter
    commented = tmp_path / "commented.yaml"
    commented.write_text("# a comment\n" + original + "\n# trailing\n")
    reordered = tmp_path / "reordered.yaml"
    d = raw_config()
    reordered.write_text(yaml.safe_dump(dict(reversed(list(d.items()))), sort_keys=False))
    assert config_hash(load_disease_config(commented)) == h0
    assert config_hash(load_disease_config(reordered)) == h0
    # a value change does
    d["model"]["parameters"]["beta"]["init"] = 0.31
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(d))
    assert config_hash(load_disease_config(changed)) != h0
    assert len(h0) == 12


def test_countries_cover_configs_with_weather_points() -> None:
    reg = load_countries()
    for cfg in load_all_diseases().values():
        for c in cfg.data.countries:
            assert len(reg.countries[c].weather_points) >= 1

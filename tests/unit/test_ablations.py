"""Ablations: config expansion into single-seed variants, the no-physics control,
training-country subsets, the resumable job cache, and leakage for the new variants."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from test_physics_informed import BT_CFG, LOCS, _corrupt_from, _covariates, _panel

from epiforecast.config.loader import ConfigError
from epiforecast.evaluation.backtest import (
    GlobalJob,
    make_global_model,
    plan_jobs,
    run_backtest,
    run_global_job,
    with_covariates,
)
from epiforecast.evaluation.config import parse_backtest_config
from epiforecast.fitting.config import load_fitting_config

ABLATION = {
    "base": "neural_ode_base",
    "seeds": {"main": 2, "minor": 1},
    "variants": {
        "full": {"seeds": "main"},
        "direct": {"seeds": "main", "set": {"kind": "direct"}},
        "noinputs": {"seeds": "main", "set": {"inputs": [], "calendar": False}},
        "swap": {"seeds": "minor", "per_disease": {"covid": {"inputs": ["stringency_index"]}}},
        "two": {"seeds": "minor", "set": {"train_countries": ["AAA", "BBB"]}},
        "one": {"seeds": "minor", "set": {"per_location": True, "train_countries": ["AAA"]}},
    },
}


def _raw() -> dict[str, object]:
    raw = json.loads(json.dumps(BT_CFG))
    raw["diseases"]["covid"]["ode_variants"] = {
        "neural_ode_base": {"location_embedding": 2, "n_seeds": 3, "seed": 7}
    }
    raw["ablation"] = json.loads(json.dumps(ABLATION))
    return raw


def _cfg() -> object:
    return parse_backtest_config(_raw())


@pytest.fixture(scope="module")
def panel8() -> pd.DataFrame:
    return with_covariates(_panel(), _covariates())


def test_ablations_expand_into_single_seed_variants() -> None:
    cfg = _cfg()
    v = cfg.diseases["covid"].ode_variants  # type: ignore[attr-defined]
    assert [m for m in v if m.startswith("neural_ode_ab_full")] == [
        "neural_ode_ab_full_s0",
        "neural_ode_ab_full_s1",
    ]
    full1 = v["neural_ode_ab_full_s1"]
    assert full1.seed == 1 and full1.n_seeds == 1 and full1.location_embedding == 2
    assert v["neural_ode_ab_direct_s0"].kind == "direct"
    assert (
        v["neural_ode_ab_noinputs_s0"].inputs == []
        and v["neural_ode_ab_noinputs_s0"].calendar is False
    )
    assert v["neural_ode_ab_swap_s0"].inputs == ["stringency_index"]
    assert "neural_ode_ab_swap_s1" not in v  # minor: one seed here
    assert cfg.ablation_models("full", "covid") == [
        "neural_ode_ab_full_s0",
        "neural_ode_ab_full_s1",
    ]  # type: ignore[attr-defined]


def test_ablation_config_errors() -> None:
    raw = _raw()
    raw["ablation"]["base"] = "neural_ode_missing"  # type: ignore[index]
    with pytest.raises(ConfigError, match="not a variant"):
        parse_backtest_config(raw)
    raw = _raw()
    raw["ablation"]["variants"]["two"]["set"]["train_countries"] = ["ZZZ"]  # type: ignore[index]
    with pytest.raises(ConfigError, match="ZZZ"):
        parse_backtest_config(raw)
    raw = _raw()
    raw["ablation"]["variants"]["full"]["diseases"] = ["measles"]  # type: ignore[index]
    with pytest.raises(ConfigError, match="unknown diseases"):
        parse_backtest_config(raw)


def test_train_countries_restrict_the_jobs() -> None:
    cfg = _cfg()
    jobs = plan_jobs(
        cfg, models=["neural_ode_ab_two_s0", "neural_ode_ab_one_s0", "neural_ode_ab_full_s0"]
    )  # type: ignore[arg-type]
    by_model = {j.model: j.countries for j in jobs if isinstance(j, GlobalJob)}
    assert by_model["neural_ode_ab_two_s0"] == ("AAA", "BBB")
    assert by_model["neural_ode_ab_one_s0"] == ("AAA",)
    assert by_model["neural_ode_ab_full_s0"] == tuple(loc for loc, _, _ in LOCS)


def test_jobs_follow_the_order_of_models() -> None:
    cfg = _cfg()
    models = ["naive", "neural_ode_ab_direct_s1", "neural_ode_ab_full_s0"]
    jobs = plan_jobs(cfg, models=models)  # type: ignore[arg-type]
    assert {j.model for j in jobs if isinstance(j, GlobalJob)} == set(models[1:])


@pytest.mark.torch
def test_direct_variant_has_no_ode(panel8: pd.DataFrame) -> None:
    cfg = _cfg()
    model = make_global_model("covid", "neural_ode_ab_direct_s0", cfg, load_fitting_config())  # type: ignore[arg-type]
    cutoff = pd.Timestamp("2020-09-07")
    asof = panel8[panel8["week_start"] + pd.Timedelta(days=7) <= cutoff]
    w = model._windows(asof, cutoff)  # type: ignore[attr-defined]
    net, inputs = model.fit_net(w)  # type: ignore[attr-defined]
    assert hasattr(net, "head") and not hasattr(net, "dynamics")
    ode = make_global_model("covid", "neural_ode_ab_full_s0", cfg, load_fitting_config())  # type: ignore[arg-type]
    net2, _ = ode.fit_net(w)  # type: ignore[attr-defined]
    assert hasattr(net2, "dynamics") and not hasattr(net2, "head")
    import torch

    out = net(torch.as_tensor(inputs(w)))
    assert out.shape == (len(w), 3) and torch.isfinite(out).all()


@pytest.mark.torch
@pytest.mark.parametrize("variant", ["neural_ode_ab_direct_s0", "neural_ode_ab_noinputs_s0"])
def test_eval2_future_data_cannot_change_ablations(panel8: pd.DataFrame, variant: str) -> None:
    cfg = _cfg()
    fit_cfg = load_fitting_config()
    origins = tuple(pd.date_range("2020-09-07", periods=3, freq="14D"))
    job = GlobalJob("covid", variant, origins, tuple(loc for loc, _, _ in LOCS))
    a = run_global_job(job, panel8, cfg, fit_cfg=fit_cfg)  # type: ignore[arg-type]
    assert a["point"].notna().all()
    c = run_global_job(job, _corrupt_from(panel8, origins[-1]), cfg, fit_cfg=fit_cfg)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(a, c)


@pytest.mark.torch
def test_noinputs_ignores_covariates(panel8: pd.DataFrame) -> None:
    cfg = _cfg()
    fit_cfg = load_fitting_config()
    job = GlobalJob(
        "covid", "neural_ode_ab_noinputs_s0", (pd.Timestamp("2020-09-07"),), ("AAA", "BBB")
    )
    a = run_global_job(job, panel8, cfg, fit_cfg=fit_cfg)  # type: ignore[arg-type]
    changed = panel8.copy()
    changed["stringency_index"] = 100 - changed["stringency_index"]
    b = run_global_job(job, changed, cfg, fit_cfg=fit_cfg)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.torch
def test_job_cache_resumes_with_identical_forecasts(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = _cfg()
    fit_cfg = load_fitting_config()
    models = ["naive", "neural_ode_ab_full_s0", "neural_ode_ab_two_s0"]
    kw = {"models": models, "covariates": _covariates(), "job_cache": tmp_path}
    first = run_backtest(_panel(), cfg, fit_cfg, **kw)  # type: ignore[arg-type]
    files = sorted(tmp_path.glob("*.pkl"))
    assert files and all(f.name.startswith("covid_neural_ode_ab_") for f in files)
    stamps = {f: f.stat().st_mtime_ns for f in files}
    again = run_backtest(_panel(), cfg, fit_cfg, **kw)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(first, again)
    assert {f: f.stat().st_mtime_ns for f in files} == stamps  # read back, not retrained
    # different data -> a different key (never a stale forecast)
    changed = _panel()
    changed["target"] = changed["target"] + 1
    run_backtest(changed, cfg, fit_cfg, **kw)  # type: ignore[arg-type]
    assert len(list(tmp_path.glob("*.pkl"))) == 2 * len(files)
    two = first[first["model"] == "neural_ode_ab_two_s0"]
    assert set(two["location"]) == {"AAA", "BBB"}
    assert np.isfinite(two["point"]).all()


# ---------------------------------------------------------------- results tables


def _scored(cfg: object, worse_by: float) -> pd.DataFrame:
    """Synthetic scored forecasts: naive error 10, full seeds 5 (+ noise), the direct seeds
    `worse_by` times the full model's error."""
    rng = np.random.default_rng(0)
    origins = pd.date_range("2020-09-07", periods=40, freq="7D")
    rows = []
    for loc, _, _ in LOCS:
        for o in origins:
            for h in (1, 2, 3):
                base = 5 + rng.uniform(0, 1)
                errs = {"naive": 10.0}
                for k in range(2):
                    errs[f"neural_ode_ab_full_s{k}"] = base
                    errs[f"neural_ode_ab_direct_s{k}"] = base * worse_by
                for m, e in errs.items():
                    rows.append(
                        {
                            "disease": "covid",
                            "location": loc,
                            "origin": o,
                            "horizon": h,
                            "model": m,
                            "point": 100.0 + e,
                            "observed": 100.0,
                            "abs_err": e,
                            "phase": "growth",
                            "target_week": o,
                        }
                    )
    return pd.DataFrame(rows)


def test_compare_reports_seed_means_and_ratio() -> None:
    from epiforecast.evaluation.ablation_results import compare, summary, summary_frame

    cfg = _cfg()
    fc = _scored(cfg, worse_by=1.5)
    r = compare(fc, cfg, "direct", "covid", draws=50)  # type: ignore[arg-type]
    assert r is not None and r.seeds == 2 and r.worse == 2
    assert r.ratio == pytest.approx(1.5)
    assert r.lo == pytest.approx(1.5) and r.hi == pytest.approx(1.5)  # constant ratio
    assert 0.5 < r.full_mean < 0.6
    full = compare(fc, cfg, "full", "covid", draws=50)  # type: ignore[arg-type]
    assert full is not None and full.ratio == 1.0
    assert compare(fc, cfg, "noinputs", "covid") is None  # type: ignore[arg-type]  # not run
    frame = summary_frame(summary(fc, cfg, draws=20))  # type: ignore[arg-type]
    assert set(frame["ablation"]) == {"full", "direct"}

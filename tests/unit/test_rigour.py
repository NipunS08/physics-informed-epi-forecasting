"""Rigour fixes (docs/decisions.md "Rigour fixes"): the dev/test boundary, dev runs that read
no test-period weeks of any disease, test-only runs that reproduce the full run's forecasts,
and reporting lags (no week after cutoff - lag reaches any trained model)."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_physics_informed import BT_CFG, LOCS, WEEK, _corrupt_from, _covariates, _panel

from epiforecast.evaluation.backtest import GlobalJob, plan_jobs, run_global_job, with_covariates
from epiforecast.evaluation.config import load_backtest_config, parse_backtest_config
from epiforecast.evaluation.periods import (
    dev_panel,
    first_test_origin,
    period_labels,
    with_period,
)
from epiforecast.fitting.config import load_fitting_config

# ---------------------------------------------------------------- dev / test boundary


def test_period_labels_split_dev_boundary_test() -> None:
    end = date(2021, 7, 1)  # a Thursday, as COVID's dev_end
    origin = pd.to_datetime(["2021-06-21", "2021-06-21", "2021-06-28", "2021-07-05"])
    target = pd.to_datetime(["2021-06-21", "2021-06-28", "2021-07-19", "2021-07-05"])
    lab = period_labels(pd.Series(origin), pd.Series(target), end)
    # a target week ending 2021-07-04 (after dev_end) is no longer dev
    assert list(lab) == ["dev", "boundary", "boundary", "test"]
    assert list(period_labels(pd.Series(origin), pd.Series(target), None)) == ["test"] * 4


def test_covid_boundary_is_the_overlap_found_in_review() -> None:
    """Under the old rule (dev = origin before dev_end) 27 COVID location-target-week pairs
    were scored in both periods; under the new rule no target week is in both."""
    cfg = load_backtest_config()
    dc = cfg.diseases["covid"]
    cutoffs = dc.origins.cutoffs()
    rows = [
        {"disease": "covid", "location": loc, "origin": c, "target_week": c + WEEK * k}
        for c in cutoffs
        for k in range(cfg.horizons)
        for loc in dc.countries
    ]
    fc = with_period(pd.DataFrame(rows), cfg)
    old_dev = fc[fc["origin"] < pd.Timestamp(dc.dev_end)]
    test = fc[fc["period"] == "test"]
    pairs = ["location", "target_week"]
    shared_old = old_dev[pairs].drop_duplicates().merge(test[pairs].drop_duplicates())
    assert len(shared_old) == 27
    new_dev = fc[fc["period"] == "dev"]
    assert new_dev[pairs].drop_duplicates().merge(test[pairs].drop_duplicates()).empty
    assert (new_dev["target_week"] + WEEK <= pd.Timestamp(dc.dev_end)).all()


def test_dev_panel_drops_every_disease_after_its_own_dev_end() -> None:
    cfg = load_backtest_config()
    weeks = pd.date_range("2014-06-02", "2021-12-27", freq="7D")
    panel = pd.DataFrame(
        [{"disease": d, "location": "BRA", "week_start": w} for d in cfg.diseases for w in weeks]
    )
    out = dev_panel(panel, cfg)
    for d, dc in cfg.diseases.items():
        g = out[out["disease"] == d]
        assert dc.dev_end is not None
        assert (g["week_start"] + WEEK <= pd.Timestamp(dc.dev_end)).all()
        assert g["week_start"].max() + WEEK > pd.Timestamp(dc.dev_end) - WEEK


# ---------------------------------------------------------------- test-only runs


def test_test_only_jobs_keep_the_full_runs_training_origins() -> None:
    cfg = load_backtest_config()
    models = ["naive", "neural_ode_tuned", "xd_lodo", "chronos"]
    full = plan_jobs(cfg, models=models)
    start = {d: t for d in cfg.diseases if (t := first_test_origin(cfg, d)) is not None}
    test = plan_jobs(cfg, models=models, origins_from=start)
    train_at = {
        (j.disease, j.model, o): j.train_cutoff
        for j in full
        if isinstance(j, GlobalJob)
        for o in j.origins
    }
    n = 0
    for j in test:
        assert min(j.origins) >= start[j.disease]
        if isinstance(j, GlobalJob) and j.model != "chronos":  # zero-shot: never trained
            for o in j.origins:
                assert j.train_cutoff == train_at[(j.disease, j.model, o)]
                n += 1
    assert n > 0
    # every test origin of the full run is still planned, nothing else
    full_test = {(j.disease, j.label, o) for j in full for o in j.origins if o >= start[j.disease]}
    planned = {(j.disease, j.label, o) for j in test for o in j.origins}
    assert planned == full_test


@pytest.mark.torch
def test_test_only_job_reproduces_the_full_job() -> None:
    """A block cut to its later origins, trained at the block's first origin, gives exactly
    the full job's forecasts at those origins."""
    cfg = parse_backtest_config(BT_CFG)
    fit_cfg = load_fitting_config()
    panel = with_covariates(_panel(), _covariates())
    origins = tuple(pd.date_range("2020-09-07", periods=3, freq="14D"))
    locs = tuple(loc for loc, _, _ in LOCS)
    full = run_global_job(
        GlobalJob("covid", "neural_ode", origins, locs), panel, cfg, fit_cfg=fit_cfg
    )
    cut = GlobalJob("covid", "neural_ode", origins[1:], locs, train_at=origins[0])
    part = run_global_job(cut, panel, cfg, fit_cfg=fit_cfg)
    expected = full[full["origin"] >= origins[1]].reset_index(drop=True)
    pd.testing.assert_frame_equal(part.reset_index(drop=True), expected)


# ---------------------------------------------------------------- reporting lag


@pytest.mark.torch
@pytest.mark.parametrize("lag", [1, 2])
def test_lagged_neural_ode_never_reads_the_withheld_weeks(lag: int) -> None:
    """With a reporting lag of `lag` weeks, corrupting every week that ended after
    cutoff - lag weeks (targets and covariates) leaves the forecasts bit-identical, and
    horizon 1 is still the week starting at the origin."""
    cfg = parse_backtest_config({**BT_CFG, "reporting_lag_weeks": lag})
    fit_cfg = load_fitting_config()
    panel = with_covariates(_panel(), _covariates())
    origin = pd.Timestamp("2020-09-07")
    job = GlobalJob("covid", "neural_ode", (origin,), tuple(loc for loc, _, _ in LOCS))
    a = run_global_job(job, panel, cfg, fit_cfg=fit_cfg)
    assert a["point"].notna().all()
    assert (a.loc[a["horizon"] == 1, "target_week"] == origin).all()
    b = run_global_job(job, _corrupt_from(panel, origin - WEEK * lag), cfg, fit_cfg=fit_cfg)
    pd.testing.assert_frame_equal(a, b)
    # ...while the unlagged model does read the week before the origin
    cfg0 = parse_backtest_config(BT_CFG)
    c = run_global_job(job, panel, cfg0, fit_cfg=fit_cfg)
    d = run_global_job(job, _corrupt_from(panel, origin - WEEK * lag), cfg0, fit_cfg=fit_cfg)
    assert not np.allclose(c["point"], d["point"])

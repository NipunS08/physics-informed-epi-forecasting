"""Physics-baseline fitting: observation model, solver, fitter, forecast (T-FIT-*).

The legacy-audit items fixed here (docs/legacy_audit.md):
- L6 (incidence treated as prevalence, negative S): T-FIT-2.
- L7 (index-misaligned finite differences, input mutated): T-FIT-6, T-FIT-7.
- L11 (forward Euler with a 1-week step): T-FIT-3.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from fitting_helpers import problem_for, synthetic_panel

from epiforecast.config.loader import ConfigError
from epiforecast.fitting.config import (
    FitDefaults,
    FixedWindow,
    RollingWindows,
    SolverConfig,
    load_fitting_config,
    parse_fitting_config,
)
from epiforecast.fitting.fit import (
    basic_reproduction_number,
    expand_windows,
    fit_metrics,
    fit_window,
    forecast,
    window_data,
)
from epiforecast.fitting.loss import LOSSES, get_loss
from epiforecast.fitting.problem import FitProblem, SolverError

COVID_TRUTH = {"beta": 0.32, "rho": 0.1, "y0_infected": 2e-4, "y0_immune": 0.1}
FAST = FitDefaults(n_starts=2, max_nfev=200, seed=1)


@pytest.fixture(scope="module")
def covid() -> FitProblem:
    return problem_for("covid")


# --- observation model and solver -------------------------------------------------------


def test_fit_1_weekly_counts_are_rho_n_delta_counter(covid: FitProblem) -> None:
    """T-FIT-1: predicted[w] = rho * N * (C(t_w+1) - C(t_w)), summing to rho*N*C(T)."""
    vals = {**covid.spec.defaults(), **COVID_TRUTH}
    pred, states = covid.simulate(vals, t0=0.0, n_weeks=20, population=1e7)
    c = states[:, covid.model.index("C")]
    np.testing.assert_allclose(pred, 0.1 * 1e7 * np.diff(c), rtol=1e-12)
    assert pred.sum() == pytest.approx(0.1 * 1e7 * (c[-1] - c[0]))
    assert states.shape == (21, covid.model.n_states)


def test_fit_2_states_stay_valid_fractions(covid: FitProblem) -> None:
    """T-FIT-2 (L6): compartments never go negative and the human group sums to 1,
    even for a large fast epidemic (the legacy S = N - cases - recovered went negative)."""
    vals = {**covid.spec.defaults(), "beta": 2.5, "y0_infected": 0.01, "y0_immune": 0.0}
    pred, states = covid.simulate(vals, t0=0.0, n_weeks=52, population=1e7)
    comps = [covid.model.index(n) for n in covid.model.compartment_names]
    assert states[:, comps].min() > -1e-10
    np.testing.assert_allclose(states[:, comps].sum(axis=1), 1.0, atol=1e-8)
    assert np.all(pred >= 0)
    # cumulative incidence is bounded by the population (no double counting)
    assert pred.sum() <= vals["rho"] * 1e7 * 52 * 7 * vals["sigma"]


def test_fit_3_solver_accuracy_vs_tight_reference(covid: FitProblem) -> None:
    """T-FIT-3 (L11): default LSODA settings agree with a tight-tolerance Radau solve
    to 1e-4 relative; a forward-Euler step of one week (the legacy scheme) does not."""
    vals = {**covid.spec.defaults(), **COVID_TRUTH}
    pred, _ = covid.simulate(vals, t0=0.0, n_weeks=30, population=1e7)
    tight = FitProblem(
        covid.disease,
        covid.model,
        covid.spec,
        covid.initial,
        SolverConfig(method="Radau", rtol=1e-11, atol=1e-14),
    )
    ref, _ = tight.simulate(vals, t0=0.0, n_weeks=30, population=1e7)
    np.testing.assert_allclose(pred, ref, rtol=1e-4)
    # legacy-style Euler with dt = 7 days on the same RHS
    f = covid.model.rhs_numpy({n: vals[n] for n in covid.model_parameter_names})
    y = covid.initial.build(vals)
    c = [y[covid.model.index("C")]]
    for k in range(30):
        y = y + 7.0 * f(7.0 * k, y)
        c.append(y[covid.model.index("C")])
    euler = vals["rho"] * 1e7 * np.diff(c)
    assert np.max(np.abs(euler - ref) / ref.max()) > 0.05


def test_fit_4_seasonal_time_origin(covid: FitProblem) -> None:
    """T-FIT-4: t0 is days since data.start and the phase is relative to data.start, not
    to the window: starting 52 weeks (364 d) later equals moving the phase by 364 - 365.25."""
    flu = problem_for("flu")
    vals = {**flu.spec.defaults(), "beta1": 0.5, "phi": 30.0}
    a, _ = flu.simulate(vals, t0=0.0, n_weeks=10, population=1e7)
    b, _ = flu.simulate({**vals, "phi": 30.0 + 364 - 365.25}, t0=364.0, n_weeks=10, population=1e7)
    c, _ = flu.simulate(vals, t0=7.0 * 26, n_weeks=10, population=1e7)
    np.testing.assert_allclose(a, b, rtol=1e-4)
    assert not np.allclose(a, c, rtol=0.05)


def test_fit_5_solver_failure(covid: FitProblem, monkeypatch: pytest.MonkeyPatch) -> None:
    """T-FIT-5: a failed solve raises SolverError; inside the fitter it becomes a large
    residual so least_squares backs off instead of crashing."""
    import epiforecast.fitting.problem as problem_mod

    class Failed:
        status, message = -1, "step size too small"
        y = np.zeros((covid.model.n_states, 1))

    panel, _ = synthetic_panel(covid, COVID_TRUTH, n_weeks=10)
    wd = window_data(panel, covid, "AAA", panel.week_start.min(), panel.week_start.max())
    monkeypatch.setattr(problem_mod, "solve_ivp", lambda *a, **k: Failed())
    with pytest.raises(SolverError, match="step size"):
        covid.simulate(covid.spec.defaults(), t0=0.0, n_weeks=4, population=1e7)
    from epiforecast.fitting.fit import _Objective

    r = _Objective(covid, wd, "sqrt")(covid.spec.pack())
    assert r.shape == (10,) and np.all(r == 1e4)
    with pytest.raises(ValueError, match="n_weeks"):
        covid.simulate(covid.spec.defaults(), t0=0.0, n_weeks=0, population=1e7)


# --- window data ---------------------------------------------------------------------------


def test_fit_6_window_data_slices_without_mutation(covid: FitProblem) -> None:
    """T-FIT-6 (L7): window_data does not modify the panel; non-ok weeks become NaN;
    t0 counts days from data.start."""
    panel, _ = synthetic_panel(covid, COVID_TRUTH, n_weeks=30, missing=(12,))
    before = panel.copy(deep=True)
    start = pd.Timestamp(covid.disease.data.start) + pd.Timedelta(weeks=10)
    wd = window_data(panel, covid, "AAA", start, start + pd.Timedelta(weeks=9), name="w")
    pd.testing.assert_frame_equal(panel, before)
    assert wd.n_weeks == 10 and wd.n_ok == 9
    assert np.isnan(wd.observed[2])
    assert wd.t0 == 70.0
    with pytest.raises(ValueError, match="whole number of weeks"):
        window_data(
            panel, covid, "AAA", start + pd.Timedelta(days=1), start + pd.Timedelta(weeks=5)
        )
    with pytest.raises(ValueError, match="no covid rows"):
        window_data(panel, covid, "ZZZ", start, start + pd.Timedelta(weeks=5))


def test_fit_7_fit_does_not_mutate_inputs(covid: FitProblem) -> None:
    """T-FIT-7 (L7): fitting leaves the window data untouched."""
    panel, _ = synthetic_panel(covid, COVID_TRUTH, n_weeks=12)
    wd = window_data(panel, covid, "AAA", panel.week_start.min(), panel.week_start.max())
    obs = wd.observed.copy()
    fit_window(covid, wd, FitDefaults(n_starts=1, max_nfev=20))
    np.testing.assert_array_equal(wd.observed, obs)


# --- fitter --------------------------------------------------------------------------------


def test_fit_8_recovers_known_covid_parameters(covid: FitProblem) -> None:
    """T-FIT-8: Poisson-noised synthetic COVID data (12 weeks) -> the fitted curve is within
    5% of the noiseless truth at every week, and the effective transmission beta * S(0)
    within 5% (beta alone trades off against the immune share in 12 weeks)."""
    panel, truth_pred = synthetic_panel(covid, COVID_TRUTH, n_weeks=12)
    wd = window_data(panel, covid, "AAA", panel.week_start.min(), panel.week_start.max())
    res = fit_window(covid, wd, FAST)
    assert res.success

    def beta_s0(p: dict) -> float:
        return p["beta"] * (1 - p["y0_infected"] - p["y0_immune"])

    assert beta_s0(res.params) == pytest.approx(beta_s0(COVID_TRUTH), rel=0.05)
    np.testing.assert_allclose(res.fitted["predicted"], truth_pred, rtol=0.05)
    assert res.metrics["r2_log"] > 0.99
    assert set(res.std_err) == set(res.free)
    assert res.summary()["window"] == ""


@pytest.mark.parametrize("loss", sorted(LOSSES))
def test_fit_9_every_loss_fits_noiseless_data(covid: FitProblem, loss: str) -> None:
    """T-FIT-9: each loss option reproduces noiseless data."""
    panel, truth_pred = synthetic_panel(covid, COVID_TRUTH, n_weeks=12, noise_seed=None)
    wd = window_data(panel, covid, "AAA", panel.week_start.min(), panel.week_start.max())
    res = fit_window(covid, wd, FAST, loss=loss)
    assert res.loss == loss
    np.testing.assert_allclose(res.fitted["predicted"], truth_pred, rtol=0.02)


def test_fit_10_flu_seasonal_phase_recovered() -> None:
    """T-FIT-10: a two-year seasonal flu series (with missing weeks) -> the start grid and
    the fit find the peak timing within 10 days, and the fit tracks the data."""
    flu = problem_for("flu")
    truth = {
        "beta0": 0.35,
        "beta1": 0.4,
        "phi": 60.0,
        "omega": 0.006,
        "rho": 0.002,
        "y0_infected": 1e-4,
        "y0_immune": 0.3,
    }
    panel, _ = synthetic_panel(flu, truth, n_weeks=104, missing=(5, 6, 50))
    wd = window_data(panel, flu, "AAA", panel.week_start.min(), panel.week_start.max())
    res = fit_window(flu, wd, FitDefaults(n_starts=3, max_nfev=200, seed=3), start_grid={"phi": 12})
    assert res.params["phi"] == pytest.approx(60.0, abs=10.0)
    assert res.metrics["r2_log"] > 0.95
    assert res.n_ok == 101
    r0 = basic_reproduction_number(flu, res.params)
    assert r0 == pytest.approx(res.params["beta0"] / res.params["gamma"])


def test_fit_11_dengue_host_vector_fit_runs() -> None:
    """T-FIT-11: the 7-compartment host-vector model fits its own synthetic year."""
    dengue = problem_for("dengue")
    truth = {"rho": 0.05, "y0_infected": 1e-5, "y0_immune": 0.3, "y0_vector_infected": 1e-4}
    panel, _ = synthetic_panel(dengue, truth, n_weeks=52, noise_seed=None)
    wd = window_data(panel, dengue, "AAA", panel.week_start.min(), panel.week_start.max())
    res = fit_window(dengue, wd, FitDefaults(n_starts=1, max_nfev=60))
    assert res.metrics["r2_log"] > 0.9
    assert basic_reproduction_number(dengue, res.params) is None


def test_fit_12_too_little_data_is_refused(covid: FitProblem) -> None:
    panel, _ = synthetic_panel(covid, COVID_TRUTH, n_weeks=12, missing=tuple(range(6)))
    wd = window_data(panel, covid, "AAA", panel.week_start.min(), panel.week_start.max())
    with pytest.raises(ValueError, match="min_ok_weeks"):
        fit_window(covid, wd, FitDefaults(min_ok_weeks=8))
    zeros = panel.assign(target=np.where(panel.target.notna(), 0.0, np.nan))
    wd0 = window_data(zeros, covid, "AAA", panel.week_start.min(), panel.week_start.max())
    with pytest.raises(ValueError, match="reporting has likely stopped"):
        fit_window(covid, wd0, FitDefaults(min_ok_weeks=4))
    with pytest.raises(KeyError, match="start_grid"):
        fit_window(covid, wd, FitDefaults(min_ok_weeks=4), start_grid={"nope": 3})


def test_fit_13_fit_ignores_data_after_window(covid: FitProblem) -> None:
    """T-FIT-13 (leakage): changing weeks after the window does not change the fit."""
    panel, _ = synthetic_panel(covid, COVID_TRUTH, n_weeks=16)
    end = panel.week_start.min() + pd.Timedelta(weeks=11)
    altered = panel.copy()
    altered.loc[altered.week_start > end, "target"] *= 10
    a = fit_window(covid, window_data(panel, covid, "AAA", panel.week_start.min(), end), FAST)
    b = fit_window(covid, window_data(altered, covid, "AAA", panel.week_start.min(), end), FAST)
    assert a.params == b.params


def test_fit_14_forecast_continues_the_fitted_trajectory(covid: FitProblem) -> None:
    """T-FIT-14: forecast(h) equals simulating the fitted parameters h weeks further."""
    panel, _ = synthetic_panel(covid, COVID_TRUTH, n_weeks=12)
    wd = window_data(panel, covid, "AAA", panel.week_start.min(), panel.week_start.max())
    res = fit_window(covid, wd, FAST)
    fc = forecast(covid, res, 4)
    full, _ = covid.simulate(res.params, t0=res.t0, n_weeks=16, population=res.population)
    np.testing.assert_allclose(fc["predicted"], full[12:], rtol=1e-9)
    assert list(fc["horizon"]) == [1, 2, 3, 4]
    assert fc["week_start"].iloc[0] == pd.Timestamp(res.end) + pd.Timedelta(weeks=1)
    # the longer solve takes different adaptive steps: agreement to solver tolerance
    np.testing.assert_allclose(full[:12], res.fitted["predicted"], rtol=1e-5)


def test_fit_15_multistart_is_deterministic(covid: FitProblem) -> None:
    panel, _ = synthetic_panel(covid, COVID_TRUTH, n_weeks=12)
    wd = window_data(panel, covid, "AAA", panel.week_start.min(), panel.week_start.max())
    a, b = fit_window(covid, wd, FAST), fit_window(covid, wd, FAST)
    assert a.params == b.params and a.start_costs == b.start_costs
    assert len(a.start_costs) == 2


# --- losses, metrics, windows --------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(LOSSES))
def test_losses_zero_at_truth_and_signed(name: str) -> None:
    res = get_loss(name)
    obs = np.array([0.0, 3.0, 100.0])
    np.testing.assert_allclose(res(obs.copy(), obs), 0.0, atol=1e-12)
    assert np.all(res(obs + 5.0, obs) > 0)
    assert np.all(res(obs[1:] - 2.0, obs[1:]) < 0)
    assert np.all(np.isfinite(res(np.array([-1e-9, 0.0, 1.0]), obs)))


def test_unknown_loss() -> None:
    with pytest.raises(KeyError, match="unknown loss"):
        get_loss("mse")


def test_fit_metrics() -> None:
    m = fit_metrics(np.array([1.0, np.nan, 3.0]), np.array([1.0, 5.0, 3.0]))
    assert m["mae"] == 0 and m["rmse"] == 0 and m["r2_log"] == 1.0
    assert fit_metrics(np.array([np.nan]), np.array([1.0])) == {}


def test_expand_windows() -> None:
    fixed = [FixedWindow(name="a", start=date(2020, 1, 6), end=date(2020, 6, 1))]
    roll = RollingWindows(start=date(2020, 1, 6), end=date(2020, 4, 27), weeks=8, step=4)
    ws = expand_windows(fixed, roll)
    assert [w.name for w in ws] == ["a", "r2020-01-06", "r2020-02-03", "r2020-03-02"]
    assert ws[1].end == date(2020, 2, 24)
    assert ws[-1].end <= date(2020, 4, 27)


# --- config ----------------------------------------------------------------------------------


def test_default_fitting_config_builds_every_problem() -> None:
    cfg = load_fitting_config()
    assert set(cfg.diseases) == {"covid", "flu", "dengue"}
    for d in cfg.diseases:
        p = problem_for(d, cfg)
        assert {f"y0_{n}" for n in cfg.diseases[d].initial_state} <= set(p.spec.free_names) | set(
            p.spec.names
        )
        y0 = p.initial.build(p.spec.defaults())
        for idxs in p.model.groups.values():
            assert y0[list(idxs)].sum() == pytest.approx(1.0)
    # COVID holds omega fixed in its short windows
    assert "omega" not in problem_for("covid", cfg).spec.free_names


def _cfg(**covid: object) -> dict:
    base = {
        "countries": ["BRA"],
        "initial_state": {
            "inf": {"weights": {"I": 1.0}, "init": 1e-4, "lower": 1e-8, "upper": 0.01}
        },
        "windows": [{"name": "w", "start": "2020-03-02", "end": "2020-06-01"}],
    }
    base.update(covid)
    return {"schema_version": 1, "diseases": {"covid": base}}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"windows": []}, "at least one"),
        (
            {
                "initial_state": {
                    "x": {
                        "weights": {"I": 0.5},
                        "init": 0.1,
                        "lower": 0.0,
                        "upper": 0.2,
                        "log_scale": False,
                    }
                }
            },
            "sum to 1",
        ),
        (
            {
                "initial_state": {
                    "x": {"weights": {"I": 1.0}, "init": 0.1, "lower": 0.0, "upper": 0.2}
                }
            },
            "log_scale requires",
        ),
        (
            {
                "initial_state": {
                    "x": {"weights": {"I": 1.0}, "init": 0.1, "lower": 0.01, "upper": 2.0}
                }
            },
            "upper must be <= 1",
        ),
        ({"windows": [{"name": "w", "start": "2020-06-01", "end": "2020-03-02"}]}, "before end"),
    ],
)
def test_fitting_config_rejects(change: dict, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        parse_fitting_config(_cfg(**change))


@pytest.mark.parametrize(
    ("seeds", "match"),
    [
        ({"x": {"weights": {"S": 1.0}, "init": 0.1, "lower": 0.01, "upper": 0.2}}, "fill"),
        ({"x": {"weights": {"Q": 1.0}, "init": 0.1, "lower": 0.01, "upper": 0.2}}, "not a comp"),
        (
            {
                "a": {"weights": {"I": 1.0}, "init": 0.1, "lower": 0.01, "upper": 0.6},
                "b": {"weights": {"R": 1.0}, "init": 0.1, "lower": 0.01, "upper": 0.6},
            },
            "sum to",
        ),
    ],
)
def test_initial_state_rejects(seeds: dict, match: str) -> None:
    cfg = parse_fitting_config(_cfg(initial_state=seeds))
    with pytest.raises(ConfigError, match=match):
        problem_for("covid", cfg)


def test_seed_spanning_groups_rejected() -> None:
    from epiforecast.config.loader import load_disease_config

    cfg = parse_fitting_config(
        {
            "diseases": {
                "dengue": {
                    "countries": ["BRA"],
                    "windows": [{"name": "w", "start": "2014-01-06", "end": "2014-06-02"}],
                    "initial_state": {
                        "x": {
                            "weights": {"Ih": 0.5, "Iv": 0.5},
                            "init": 1e-4,
                            "lower": 1e-8,
                            "upper": 0.01,
                        }
                    },
                }
            }
        }
    )
    with pytest.raises(ConfigError, match="span groups"):
        FitProblem.from_configs(load_disease_config("dengue"), cfg.diseases["dengue"])


def test_unknown_override_rejected() -> None:
    cfg = parse_fitting_config(_cfg(parameter_overrides={"nope": {"fixed": True}}))
    with pytest.raises(ConfigError, match="unknown parameters"):
        problem_for("covid", cfg)

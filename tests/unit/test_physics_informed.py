"""Step 5 physics-informed models: covariate windows, the ODE spec, the neural ODE (solver
parity, adjoint, leakage T-EVAL-2 with covariates) and the PINN reference (T-PI-*)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

from epiforecast.config.loader import load_disease_config
from epiforecast.data.schema import coerce_observations
from epiforecast.evaluation.backtest import (
    GlobalJob,
    make_forecasters,
    make_global_model,
    ode_inputs_of,
    run_backtest,
    run_global_job,
    with_covariates,
)
from epiforecast.evaluation.config import (
    NeuralODEConfig,
    PINNConfig,
    load_backtest_config,
    parse_backtest_config,
)
from epiforecast.evaluation.windows import (
    covariate_matrix,
    forecast_context,
    stack_contexts,
    training_windows,
)
from epiforecast.fitting.config import load_fitting_config, parse_fitting_config
from epiforecast.physics_informed.spec import ode_spec, weekly_change

WEEK = pd.Timedelta(days=7)
START = pd.Timestamp("2020-03-02")  # a Monday
LOCS = (("AAA", 2e4, 1e7), ("BBB", 3e3, 5e6), ("CCC", 8e4, 4e7))
TINY = {"epochs": 2, "batch_size": 32, "min_steps": 5, "max_steps": 15, "hidden": 8}
BT_CFG = {
    "schema_version": 1,
    "horizons": 3,
    "intervals": {"levels": [0.5], "calibration_weeks": 52, "min_errors": 3},
    "trained": {"min_train_samples": 5, "neural_ode": TINY},
    "pinn": {"steps": 20, "hidden": 8, "layers": 1},
    "diseases": {
        "covid": {
            "countries": [loc for loc, _, _ in LOCS],
            "fit_weeks": 12,
            "context_weeks": 8,
            "refit_weeks": 6,
            "origins": {"start": "2020-09-07", "end": "2020-10-19", "step": 2},
            "models": ["naive", "neural_ode", "pinn", "pinn_extrap"],
            "ode_inputs": ["stringency_index", "people_vaccinated_per_100"],
            "ode_calendar": False,
        }
    },
}


def _panel(n_weeks: int = 60) -> pd.DataFrame:
    rows = []
    weeks = pd.date_range(START, periods=n_weeks, freq="7D")
    for j, (loc, scale, pop) in enumerate(LOCS):
        t = np.arange(n_weeks)
        y = scale * np.exp(1.5 * np.sin(2 * np.pi * t / 26 + j))
        for w, v in zip(weeks, y, strict=True):
            rows.append(
                {
                    "disease": "covid",
                    "location": loc,
                    "week_start": w,
                    "target": float(round(v)),
                    "quality_flag": "ok",
                    "population": pop,
                    "iso_year": w.isocalendar().year,
                    "iso_week": w.isocalendar().week,
                    "target_name": "cases",
                    "denominator": np.nan,
                    "source": "synthetic",
                    "source_version": "test",
                }
            )
    return coerce_observations(pd.DataFrame(rows))


def _covariates(n_weeks: int = 60) -> pd.DataFrame:
    weeks = pd.date_range(START, periods=n_weeks, freq="7D")
    out = []
    for j, (loc, _, _) in enumerate(LOCS):
        vac = np.where(np.arange(n_weeks) < 30, np.nan, np.linspace(0, 60, n_weeks))
        out.append(
            pd.DataFrame(
                {
                    "location": loc,
                    "week_start": weeks,
                    "stringency_index": 50 + 30 * np.sin(np.arange(n_weeks) / 5 + j),
                    "people_vaccinated_per_100": vac,
                }
            )
        )
    return pd.concat(out, ignore_index=True)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return with_covariates(_panel(), _covariates())


def _corrupt_from(panel: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = panel.copy()
    future = out["week_start"] + WEEK > cutoff
    out.loc[future, "target"] = out.loc[future, "target"] * 50 + 13
    out.loc[future, "stringency_index"] = -999.0
    out.loc[future, "people_vaccinated_per_100"] = 1e6
    return out


# ---------------------------------------------------------------- data and windows


def test_with_covariates_keeps_rows_and_order() -> None:
    p = _panel()
    j = with_covariates(p, _covariates())
    assert len(j) == len(p) and (j.index == p.index).all()
    assert list(j.columns[: len(p.columns)]) == list(p.columns)
    assert j["location"].dtype == p["location"].dtype
    with pytest.raises(ValueError, match="clash"):
        with_covariates(p, _covariates().rename(columns={"stringency_index": "target"}))


def test_covariate_matrix_only_borrows_earlier_weeks(panel: pd.DataFrame) -> None:
    g = panel[panel["location"] == "AAA"].copy()
    g.loc[g.index[10:13], "stringency_index"] = np.nan
    idx = pd.DatetimeIndex(g["week_start"])
    z = covariate_matrix(g, idx, ["stringency_index", "people_vaccinated_per_100"])
    assert z.shape == (len(g), 2)
    assert (z[10:13, 0] == z[9, 0]).all()  # forward-filled from week 9
    assert (z[:30, 1] == 0).all()  # vaccination not reported yet -> 0
    with pytest.raises(KeyError):
        covariate_matrix(g, idx, ["nope"])


def test_windows_carry_covariates_and_cut_at_the_cutoff(panel: pd.DataFrame) -> None:
    last_week = START + 40 * WEEK
    asof = panel[panel["week_start"] <= last_week]
    covs = ("stringency_index", "people_vaccinated_per_100")
    w = training_windows(asof, last_week, 8, (1, 2, 3), covariates=covs)
    assert w.z is not None and w.z.shape == (len(w), 8, 2)
    assert w.log_pop is not None and np.isclose(np.exp(w.log_pop).max(), 4e7)
    later = training_windows(
        _corrupt_from(panel, last_week + WEEK)[lambda d: d["week_start"] <= last_week],
        last_week,
        8,
        (1, 2, 3),
        covariates=covs,
    )
    np.testing.assert_array_equal(w.z, later.z)
    plain = training_windows(asof, last_week, 8, (1, 2, 3))
    assert plain.z is None and np.array_equal(plain.x, w.x)
    hist = panel[panel["location"] == "BBB"]
    cutoff = START + 41 * WEEK
    c = forecast_context(
        hist, cutoff, pd.date_range(cutoff, periods=3, freq="7D"), 8, covariates=covs
    )
    assert c.z is not None and c.z.shape == (8, 2) and np.isclose(c.log_pop, np.log(5e6))
    batch = stack_contexts([c, c], 8)
    assert batch.z is not None and batch.z.shape == (2, 8, 2)


def test_ode_inputs_default_to_the_disease_covariates() -> None:
    cfg = load_backtest_config()
    assert ode_inputs_of("covid", cfg) == ("stringency_index", "people_vaccinated_per_100")
    assert ode_inputs_of("flu", cfg) == ("temperature_c",)  # week of year enters as calendar
    assert ode_inputs_of("dengue", cfg) == ("temperature_c", "rainfall_mm")
    assert not cfg.diseases["covid"].ode_calendar and cfg.diseases["flu"].ode_calendar


# ---------------------------------------------------------------- spec


@pytest.mark.parametrize("disease", ["covid", "flu", "dengue"])
def test_spec_flat_start_and_prior(disease: str) -> None:
    fit = load_fitting_config()
    spec = ode_spec(load_disease_config(disease), fit.diseases[disease].initial_state)
    assert set(spec.model.transmission_kinds.values()) == {"neural"}
    for g in spec.groups:
        assert spec.prior_state[list(g)].sum() == pytest.approx(1.0)
    assert (spec.prior_state > 0).all()
    p = dict(spec.params)
    p.update(dict(zip(spec.channels, spec.beta_init, strict=True)))
    y0 = np.zeros(spec.model.n_states)
    y0[: spec.n_compartments] = spec.prior_state
    assert abs(weekly_change(spec.model, p, y0, spec.counter)) < 1e-6
    lo, hi = np.array(spec.beta_lower), np.array(spec.beta_upper)
    assert ((lo <= spec.beta_init) & (np.array(spec.beta_init) <= hi)).all()


# ---------------------------------------------------------------- neural ODE


@pytest.mark.torch
def test_neural_ode_solver_matches_scipy() -> None:
    """With the networks silenced the model is the config ODE from the prior state with the
    flat-start beta: its weekly log changes match an LSODA reference."""
    import torch

    from epiforecast.physics_informed.neural_ode import make_ode_net

    fit = load_fitting_config()
    for disease in ("covid", "dengue"):
        spec = ode_spec(load_disease_config(disease), fit.diseases[disease].initial_state)
        cfg = NeuralODEConfig(hidden=4, step_days=0.25)
        net = make_ode_net(spec, 1 + 4, (1, 2, 3, 4), cfg, use_calendar=False)
        with torch.no_grad():
            net.init_head.weight.zero_()
            net.dynamics.beta_net[-1].weight.zero_()
            out = net(torch.zeros(2, 6, 5)).numpy()
        p = dict(spec.params)
        p.update(dict(zip(spec.channels, spec.beta_init, strict=True)))
        y0 = np.zeros(spec.model.n_states)
        y0[: spec.n_compartments] = spec.prior_state
        sol = solve_ivp(
            spec.model.rhs_numpy(p),
            (0, 35),
            y0,
            t_eval=7.0 * np.arange(6),
            method="LSODA",
            rtol=1e-10,
            atol=1e-16,
        )
        weekly = np.diff(sol.y[spec.counter])
        ref = np.log(weekly[1:] / weekly[0])
        np.testing.assert_allclose(out[0], ref, atol=2e-4)
        np.testing.assert_allclose(out[0], out[1])


@pytest.mark.torch
def test_adjoint_gradients_match_backprop() -> None:
    import torch

    from epiforecast.physics_informed.neural_ode import make_ode_net

    spec = ode_spec(load_disease_config("flu"), load_fitting_config().diseases["flu"].initial_state)
    x = torch.randn(3, 6, 1 + 2 + 4, dtype=torch.float64)
    grads = []
    for adjoint in (False, True):
        torch.manual_seed(0)
        net = make_ode_net(
            spec, x.shape[-1], (1, 2), NeuralODEConfig(hidden=4, adjoint=adjoint), use_calendar=True
        )
        net(x).sum().backward()
        grads.append(torch.cat([p.grad.flatten() for p in net.parameters()]))
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-4, atol=1e-6)


@pytest.mark.torch
def test_eval2_future_data_cannot_change_the_neural_ode(panel: pd.DataFrame) -> None:
    """T-EVAL-2 with covariates: corrupting targets AND covariates after the training cutoff
    leaves the first origin's forecasts bit-identical."""
    cfg = parse_backtest_config(BT_CFG)
    fit_cfg = load_fitting_config()
    origins = tuple(pd.date_range("2020-09-07", periods=3, freq="14D"))
    job = GlobalJob("covid", "neural_ode", origins, tuple(loc for loc, _, _ in LOCS))
    a = run_global_job(job, panel, cfg, fit_cfg=fit_cfg)
    first = a[a["origin"] == origins[0]]
    assert first["point"].notna().all() and (a["point"] >= 0).all()
    b = run_global_job(job, _corrupt_from(panel, origins[0]), cfg, fit_cfg=fit_cfg)
    pd.testing.assert_frame_equal(first, b[b["origin"] == origins[0]])
    c = run_global_job(job, _corrupt_from(panel, origins[-1]), cfg, fit_cfg=fit_cfg)
    pd.testing.assert_frame_equal(a, c)


@pytest.mark.torch
def test_neural_ode_reads_its_covariates(panel: pd.DataFrame) -> None:
    """Changing a covariate BEFORE the training cutoff changes the forecasts (it is used)."""
    cfg = parse_backtest_config(BT_CFG)
    fit_cfg = load_fitting_config()
    origins = (pd.Timestamp("2020-09-07"),)
    job = GlobalJob("covid", "neural_ode", origins, tuple(loc for loc, _, _ in LOCS))
    a = run_global_job(job, panel, cfg, fit_cfg=fit_cfg)
    changed = panel.copy()
    changed["stringency_index"] = 100 - changed["stringency_index"]
    b = run_global_job(job, changed, cfg, fit_cfg=fit_cfg)
    assert not np.allclose(a["point"], b["point"])


# ---------------------------------------------------------------- PINN


@pytest.mark.torch
def test_pinn_recovers_a_synthetic_epidemic() -> None:
    """T-PI-1: SEIR with beta falling mid-window, Poisson noise: the fit is close in the window,
    beta at the end is recovered, and the rollout tracks the next 4 weeks."""
    from epiforecast.physics_informed.pinn import fit_pinn, rollout

    spec = ode_spec(
        load_disease_config("covid"), load_fitting_config().diseases["covid"].initial_state
    )
    n, rho = 1e7, 0.3
    b0 = 1.6 * spec.beta_init[0]

    def beta(t: float) -> float:
        return b0 * (1 - 0.45 / (1 + np.exp(-(t - 50) / 5)))

    def f(t: float, y: np.ndarray) -> np.ndarray:
        return spec.model.rhs_numpy({**spec.params, "beta": beta(t)})(t, y)

    y0 = np.zeros(spec.model.n_states)
    y0[: spec.n_compartments] = spec.prior_state
    sol = solve_ivp(
        f, (0, 112), y0, t_eval=7.0 * np.arange(17), method="LSODA", rtol=1e-9, atol=1e-14
    )
    cases = np.diff(sol.y[spec.counter]) * rho * n
    obs = np.random.default_rng(0).poisson(cases[:12]).astype(float)
    fit = fit_pinn(spec, obs, n, PINNConfig(steps=600, physics_weight=10.0), 4)
    assert fit.r2_log > 0.9
    assert fit.beta_end[0] == pytest.approx(beta(84.0), rel=0.15)
    roll = rollout(spec, fit, n, 4)
    assert np.all(np.abs(np.log(roll / cases[12:])) < 0.25)
    assert fit.extrap_weekly.shape == (4,)


@pytest.mark.torch
def test_pinn_forecasters_share_one_fit_and_ignore_the_future(panel: pd.DataFrame) -> None:
    cfg = parse_backtest_config(BT_CFG)
    fit_cfg = parse_fitting_config({"schema_version": 1, "diseases": {}})
    fc = make_forecasters("covid", cfg, fit_cfg)
    assert set(fc) == {"naive", "pinn", "pinn_extrap"}
    hist = panel[panel["location"] == "AAA"]
    cutoff = pd.Timestamp("2020-09-07")
    targets = pd.date_range(cutoff, periods=3, freq="7D")
    asof = hist[hist["week_start"] + WEEK <= cutoff]
    roll, extrap = fc["pinn"](asof, cutoff, targets), fc["pinn_extrap"](asof, cutoff, targets)
    assert np.isfinite(roll.point).all() and np.isfinite(extrap.point).all()
    assert not np.allclose(roll.point, extrap.point)
    # a fresh fit of the same as-of data is identical (deterministic), whatever came later
    from epiforecast.physics_informed import pinn

    pinn._CACHE.clear()
    again = fc["pinn"](asof, cutoff, targets)
    np.testing.assert_array_equal(roll.point, again.point)
    early = fc["pinn"](asof[asof["week_start"] < START + 5 * WEEK], cutoff, targets)
    assert np.isnan(early.point).all()


@pytest.mark.torch
def test_backtest_runs_every_step5_model(panel: pd.DataFrame) -> None:
    cfg = parse_backtest_config(BT_CFG)
    fit_cfg = load_fitting_config()
    base = _panel()
    fc = run_backtest(base, cfg, fit_cfg, covariates=_covariates(), workers=1)
    n_origins = len(cfg.diseases["covid"].origins.cutoffs())
    assert len(fc) == 4 * len(LOCS) * n_origins * cfg.horizons
    for m in ("neural_ode", "pinn", "pinn_extrap"):
        assert fc.loc[fc["model"] == m, "point"].notna().all(), m


def test_make_global_model_neural_ode() -> None:
    from epiforecast.physics_informed.neural_ode import NeuralODEModel

    cfg = parse_backtest_config(BT_CFG)
    m = make_global_model("covid", "neural_ode", cfg, load_fitting_config())
    assert isinstance(m, NeuralODEModel)
    assert m.inputs == ("stringency_index", "people_vaccinated_per_100")
    assert m.input_covariates == m.inputs and not m.use_calendar

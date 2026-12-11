"""T-DYN-1..7: epidemiological behaviour of configs + builder (solve_ivp, LSODA)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.signal import find_peaks

from epiforecast.config import load_disease_config
from epiforecast.models import build_model

YEAR = 365.0


def _model(name: str):
    return build_model(load_disease_config(name).model)


def _solve(model, params, y0, t_end, t_eval=None):
    sol = solve_ivp(
        model.rhs_numpy(params),
        (0.0, t_end),
        y0,
        method="LSODA",
        rtol=1e-8,
        atol=1e-10,
        t_eval=t_eval,
        dense_output=t_eval is None,
    )
    assert sol.success, sol.message
    return sol


def test_dyn1_sir_final_size() -> None:
    m = _model("covid")
    spec = m.parameters.with_overrides(
        omega={"init": 0.0, "lower": 0.0, "log_scale": False, "fixed": True}
    )
    p = spec.defaults()
    p["beta"] = 2.0 * p["gamma"]  # R0 = 2
    y0 = m.initial_state({"I": 1e-6})
    sol = _solve(m, p, y0, 3 * YEAR)
    z = sol.y[m.index("R"), -1] + sol.y[m.index("I"), -1] + sol.y[m.index("E"), -1]
    z_star = brentq(lambda z: z - (1 - np.exp(-2.0 * z)), 0.1, 1.0)
    assert z_star == pytest.approx(0.7968, abs=1e-4)
    assert z == pytest.approx(z_star, abs=1e-3)


def test_dyn2_sirs_endemic_equilibrium() -> None:
    m = _model("flu")
    p = m.parameters.defaults() | {"beta1": 0.0, "iota": 0.0}  # analytic result: no importation
    r0 = p["beta0"] / p["gamma"]
    assert r0 == pytest.approx(1.6)
    y0 = m.initial_state({"I": 1e-3})
    sol = _solve(m, p, y0, 20 * YEAR)
    s_end, i_end = sol.y[m.index("S"), -1], sol.y[m.index("I"), -1]
    i_star = p["omega"] * (1 - 1 / r0) / (p["gamma"] + p["omega"])
    assert s_end == pytest.approx(1 / r0, abs=1e-3)
    assert i_end == pytest.approx(i_star, rel=1e-4)


def _dengue_r0(p: dict[str, float]) -> float:
    r0_sq = (p["beta_hv"] * p["beta_vh"] * p["sigma_v"]) / (
        p["gamma_h"] * p["mu_v"] * (p["sigma_v"] + p["mu_v"])
    )
    return float(np.sqrt(r0_sq))


def test_dyn3_dengue_below_threshold() -> None:
    m = _model("dengue")
    p = m.parameters.defaults() | {"season_amp": 0.0, "beta_hv": 0.05, "beta_vh": 0.05}
    assert _dengue_r0(p) < 1
    y0 = m.initial_state({"Ih": 1e-4})
    t = np.linspace(0, 5 * YEAR, 5 * 365 + 1)
    ih = _solve(m, p, y0, 5 * YEAR, t_eval=t).y[m.index("Ih")]
    # Monotone while Ih is above the solver's absolute tolerance (atol=1e-10); below that the
    # trajectory is integration noise around 0 (see docs/decisions.md, T-DYN-3).
    resolved = ih > 1e-10
    assert np.all(np.diff(ih)[resolved[:-1]] <= 0)
    assert abs(ih[-1]) < 1e-9
    assert np.argmax(ih < 1e-9) < len(t) - 1


def test_dyn4_dengue_above_threshold() -> None:
    m = _model("dengue")
    p = m.parameters.defaults() | {"season_amp": 0.0}
    assert _dengue_r0(p) > 1
    y0 = m.initial_state({"Ih": 1e-4})
    t = np.linspace(0, 2 * YEAR, 2 * 365 + 1)
    ih = _solve(m, p, y0, 2 * YEAR, t_eval=t).y[m.index("Ih")]
    assert ih.max() > ih[0]


def test_dyn5_counter_consistency() -> None:
    m = _model("covid")
    p = m.parameters.defaults() | {"beta": 0.45}
    y0 = m.initial_state({"E": 1e-4, "I": 1e-4})
    sol = _solve(m, p, y0, 400.0)
    t = np.linspace(0, 400.0, 400_001)
    ys = sol.sol(t)
    integral = np.trapezoid(p["sigma"] * ys[m.index("E")], t)
    dc = ys[m.index("C"), -1] - ys[m.index("C"), 0]
    assert dc == pytest.approx(integral, rel=1e-6)


@pytest.mark.parametrize("disease", ["covid", "flu", "dengue"])
def test_dyn6_positivity_and_bounds(disease: str) -> None:
    m = _model(disease)
    seeds = {m.compartment_names[2]: 1e-4}
    y0 = m.initial_state(seeds)
    t = np.linspace(0, 3 * YEAR, 3 * 365 + 1)
    ys = _solve(m, None, y0, 3 * YEAR, t_eval=t).y
    comps = ys[: len(m.compartment_names)]
    assert comps.min() >= -1e-9 and comps.max() <= 1 + 1e-9
    for idxs in m.groups.values():
        np.testing.assert_allclose(ys[list(idxs)].sum(axis=0), 1.0, atol=1e-8)


def test_dyn7_flu_seasonal_entrainment() -> None:
    # The YAML default omega (1/370 d) gives irregular multi-annual cycles; with immunity of
    # ~200 days the model locks to the annual forcing (see docs/decisions.md, T-DYN-7).
    m = _model("flu")
    p = m.parameters.defaults() | {"omega": 0.005, "iota": 0.0}
    y0 = m.initial_state({"I": 1e-4})
    t = np.arange(0, 10 * YEAR + 1, 1.0)
    i = _solve(m, p, y0, t[-1], t_eval=t).y[m.index("I")]
    burn = int(3 * YEAR)
    peaks, _ = find_peaks(i[burn:], distance=200)
    gaps = np.diff(t[burn:][peaks])
    assert len(gaps) >= 5
    assert np.all(np.abs(gaps - 365.25) <= 14)

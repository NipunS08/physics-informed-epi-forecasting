"""T-BLD-1..7, T-BLD-9: compartment builder (NumPy backend)."""

from __future__ import annotations

import timeit
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from model_reference import REFERENCES

from epiforecast.config import ConfigError, load_disease_config, parse_disease_config
from epiforecast.models import CompartmentModel, build_model, register_transmission
from epiforecast.models.transmission import TRANSMISSION_REGISTRY, TRANSMISSION_ROLES

MODELS = {n: build_model(load_disease_config(n).model) for n in ("covid", "flu", "dengue")}


@st.composite
def random_state(draw, model: CompartmentModel) -> np.ndarray:
    y = np.zeros(model.n_states)
    for idxs in model.groups.values():
        w = np.array(
            [draw(st.floats(min_value=1e-6, max_value=1.0, allow_nan=False)) for _ in idxs]
        )
        y[list(idxs)] = w / w.sum()
    for c in model.counter_names:
        y[model.index(c)] = draw(st.floats(min_value=0.0, max_value=5.0))
    return y


@st.composite
def random_params(draw, model: CompartmentModel) -> dict[str, float]:
    spec = model.parameters
    return {
        n: draw(st.floats(min_value=float(lo), max_value=float(hi), allow_nan=False))
        for n, lo, hi in zip(spec.names, spec.lower, spec.upper, strict=True)
    }


@pytest.mark.parametrize("disease", sorted(MODELS))
@settings(max_examples=100, deadline=None)
@given(data=st.data(), t=st.floats(min_value=0.0, max_value=2000.0))
def test_bld1_matches_reference(disease: str, data, t: float) -> None:
    model = MODELS[disease]
    y = data.draw(random_state(model))
    p = data.draw(random_params(model))
    np.testing.assert_allclose(
        model.rhs(t, y, p), REFERENCES[disease](t, y, p), rtol=1e-12, atol=1e-15
    )


@pytest.mark.parametrize("disease", sorted(MODELS))
@settings(max_examples=50, deadline=None)
@given(data=st.data(), t=st.floats(min_value=0.0, max_value=2000.0))
def test_bld2_conservation(disease: str, data, t: float) -> None:
    model = MODELS[disease]
    y = data.draw(random_state(model))
    # break the group sums on purpose: births must still balance deaths for any state
    y[: len(model.compartment_names)] *= data.draw(st.floats(min_value=0.5, max_value=2.0))
    dy = model.rhs(t, y)
    for idxs in model.groups.values():
        assert abs(dy[list(idxs)].sum()) < 1e-15


@pytest.mark.parametrize("disease", sorted(MODELS))
def test_bld3_batch_equivalence(disease: str) -> None:
    model = MODELS[disease]
    rng = np.random.default_rng(1)
    ys = rng.uniform(0.01, 1.0, size=(7, model.n_states))
    batch = model.rhs(3.0, ys)
    single = np.stack([model.rhs(3.0, y) for y in ys])
    assert batch.shape == (7, model.n_states)
    np.testing.assert_allclose(batch, single, rtol=1e-14)
    assert model.flows(3.0, ys).shape == (7, model.n_transitions)
    ys3 = rng.uniform(0.01, 1.0, size=(2, 3, model.n_states))
    assert model.rhs(0.0, ys3).shape == (2, 3, model.n_states)


def test_bld4_covid_stoichiometry() -> None:
    m = MODELS["covid"]
    expected = np.array(
        [
            # inf prog rec wan
            [-1, 0, 0, 1],  # S
            [1, -1, 0, 0],  # E
            [0, 1, -1, 0],  # I
            [0, 0, 1, -1],  # R
            [0, 1, 0, 0],  # C
        ],
        dtype=np.int8,
    )
    np.testing.assert_array_equal(m.stoichiometry, expected)
    assert m.stoichiometry.dtype == np.int8
    assert m.state_names == ("S", "E", "I", "R", "C")
    assert m.transition_names == ("infection", "progression", "recovery", "waning")


def test_covid_worked_example() -> None:
    m = MODELS["covid"]
    y0 = m.initial_state({"E": 1e-4, "I": 1e-4})
    np.testing.assert_allclose(y0, [0.9998, 1e-4, 1e-4, 0.0, 0.0])
    dy = m.rhs(0.0, y0)
    np.testing.assert_allclose(
        dy, [-2.9994e-05, 1.0794e-05, 4.9e-06, 1.43e-05, 1.92e-05], rtol=1e-10
    )
    assert abs(dy[:4].sum()) < 1e-15


def test_bld5_initial_state_errors_and_fill() -> None:
    m = MODELS["dengue"]
    y0 = m.initial_state({"Ih": 1e-3, "Iv": 1e-2})
    assert y0[m.index("Sh")] == pytest.approx(0.999)
    assert y0[m.index("Sv")] == pytest.approx(0.99)
    assert y0[m.index("C")] == 0.0
    with pytest.raises(ValueError, match="negative"):
        m.initial_state({"Ih": -0.1})
    with pytest.raises(ValueError, match="sum to"):
        m.initial_state({"Ih": 0.7, "Eh": 0.5})
    with pytest.raises(ValueError, match="cannot seed counter"):
        m.initial_state({"C": 0.1})
    with pytest.raises(ValueError, match="not in group"):
        m.initial_state({}, fill={"humans": "Sv"})
    y1 = m.initial_state({"Sh": 0.5, "Ih": 0.1}, fill={"humans": "Rh"})
    assert y1[m.index("Rh")] == pytest.approx(0.4)
    y2 = m.initial_state({"Sh": 0.9, "Ih": 0.1})
    assert y2[m.index("Sh")] == pytest.approx(0.9)


def test_bld6_rate_errors(raw_config) -> None:
    d = raw_config()
    d["model"]["transitions"][1]["rate"] = "quadratic"
    with pytest.raises(ConfigError, match=r"transition 'progression': unknown rate 'quadratic'"):
        build_model(parse_disease_config(d).model)
    d = raw_config()
    del d["model"]["transitions"][0]["args"]["normalize_by"]
    with pytest.raises(
        ConfigError,
        match=(
            r"transition 'infection': rate 'force_of_infection' requires args "
            r"\['transmission', 'infectious', 'normalize_by'\]; missing \['normalize_by'\]"
        ),
    ):
        build_model(parse_disease_config(d).model)
    d = raw_config()
    d["model"]["transitions"][0]["args"]["transmission"] = "nope"
    with pytest.raises(ConfigError, match="unknown transmission channel"):
        build_model(parse_disease_config(d).model)
    d = raw_config()
    d["model"]["transitions"][0]["args"]["infectious"] = ["Q"]
    with pytest.raises(ConfigError, match="unknown infectious compartments"):
        build_model(parse_disease_config(d).model)
    d = raw_config()
    d["model"]["transitions"][0]["args"]["normalize_by"] = "aliens"
    with pytest.raises(ConfigError, match="must name a group"):
        build_model(parse_disease_config(d).model)
    d = raw_config()
    d["model"]["transitions"][1]["args"]["extra"] = 1.0
    with pytest.raises(ConfigError, match="unexpected args"):
        build_model(parse_disease_config(d).model)
    d = raw_config()
    d["model"]["transitions"][1]["source"] = None
    with pytest.raises(ConfigError, match="requires a source"):
        build_model(parse_disease_config(d).model)
    d = raw_config()
    d["model"]["transmission"]["main"]["kind"] = "warp"
    with pytest.raises(ConfigError, match="unknown transmission kind 'warp'"):
        build_model(parse_disease_config(d).model)


def test_bld7_neural_contract_callable_in_params(raw_config) -> None:
    kind = "_test_callable"

    @register_transmission(kind, roles=("scale",))
    def make(cfg):
        scale = cfg.params["scale"]

        def beta(t, params, backend):
            return params[scale] * params["__covariates__"](t)

        return beta

    try:
        d = raw_config()
        d["model"]["transmission"]["main"] = {"kind": kind, "params": {"scale": "beta"}}
        m = build_model(parse_disease_config(d).model)
        y = m.initial_state({"I": 0.01})
        dy = m.rhs(2.0, y, {"beta": 0.5, "__covariates__": lambda t: 0.1 * t})
        expected = 0.5 * 0.2 * y[0] * y[2]
        assert dy[0] == pytest.approx(-expected, rel=1e-12)
    finally:
        TRANSMISSION_REGISTRY.pop(kind)
        TRANSMISSION_ROLES.pop(kind)


def test_bld9_toy_fourth_disease(fixtures_dir: Path) -> None:
    cfg = load_disease_config(fixtures_dir / "toy_disease.yaml")
    m = build_model(cfg.model)
    assert m.state_names == ("S", "I", "C")
    rng = np.random.default_rng(2)
    for _ in range(20):
        y = rng.uniform(0.01, 1, size=3)
        assert abs(m.rhs(0.0, y)[:2].sum()) < 1e-15
    assert "dI/dt = + infection - recovery" in m.describe()


def test_describe_and_shapes() -> None:
    assert "dS/dt = - infection + waning" in MODELS["covid"].describe()
    assert "t = 0 corresponds to data.start" in MODELS["flu"].describe()
    d = MODELS["dengue"]
    assert len(d.compartment_names) == 7 and len(d.counter_names) == 1
    assert d.n_transitions == 10


def test_wrong_shape_and_integer_input() -> None:
    m = MODELS["covid"]
    with pytest.raises(ValueError, match=r"expected y.shape\[-1\] == 5 \(S,E,I,R,C\), got 4"):
        m.rhs(0.0, np.ones(4))
    with pytest.raises(ValueError, match=r"expected y\.shape"):
        m.rhs_numpy()(0.0, np.ones(4))
    out = m.rhs(0.0, np.array([1, 0, 0, 0, 0]))
    assert out.dtype == np.float64
    with pytest.raises(KeyError, match="unknown state"):
        m.index("Z")


def test_rhs_numpy_matches_rhs() -> None:
    m = MODELS["dengue"]
    y = m.initial_state({"Ih": 1e-3, "Iv": 1e-3})
    p = {"beta_hv": 0.7}
    np.testing.assert_allclose(m.rhs_numpy(p)(5.0, y), m.rhs(5.0, y, p), rtol=1e-15)


@pytest.mark.slow
def test_nfr5_rhs_numpy_speed() -> None:
    m = MODELS["covid"]
    f = m.rhs_numpy()
    y = m.initial_state({"E": 1e-4, "I": 1e-4})
    per_call = np.median(timeit.repeat(lambda: f(0.0, y), number=1000, repeat=10)) / 1000
    assert per_call < 50e-6, f"{per_call * 1e6:.1f} us"

"""T-PAR-1/2: ParameterSpec."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from epiforecast.config import load_disease_config
from epiforecast.models import ParameterSpec

SPECS = {
    n: ParameterSpec.from_config(load_disease_config(n).model.parameters)
    for n in ("covid", "flu", "dengue")
}


@st.composite
def values_within_bounds(draw, spec: ParameterSpec) -> dict[str, float]:
    out = {}
    for n, lo, hi in zip(spec.names, spec.lower, spec.upper, strict=True):
        out[n] = draw(st.floats(min_value=float(lo), max_value=float(hi), allow_nan=False))
    return out


@pytest.mark.parametrize("disease", sorted(SPECS))
@settings(max_examples=50, deadline=None)
@given(data=st.data())
def test_par1_round_trip(disease: str, data) -> None:
    spec = SPECS[disease]
    values = data.draw(values_within_bounds(spec))
    back = spec.unpack(spec.pack(values))
    for n in spec.free_names:
        assert back[n] == pytest.approx(values[n], rel=1e-12, abs=1e-300)
    lo, hi = spec.bounds()
    theta = spec.pack(values)
    assert np.all(lo < hi)
    assert np.all(theta >= lo - 1e-12) and np.all(theta <= hi + 1e-12)


def test_par2_all_fixed() -> None:
    spec = SPECS["covid"]
    fixed = spec.with_overrides(**{n: {"fixed": True} for n in spec.names})
    assert fixed.pack().shape == (0,)
    lo, hi = fixed.bounds()
    assert lo.shape == (0,) and hi.shape == (0,)
    assert fixed.unpack(np.zeros(0)) == spec.defaults()


def test_pack_layout_and_logs() -> None:
    spec = SPECS["covid"]
    assert spec.names == ("beta", "sigma", "gamma", "omega", "rho")
    assert spec.free_names == ("beta", "omega", "rho")
    np.testing.assert_allclose(spec.pack(), np.log([0.30, 0.0056, 0.20]))
    flu = SPECS["flu"]
    # beta1 and phi are linear-scale
    theta = flu.pack({"phi": -10.0})
    assert theta[flu.free_names.index("phi")] == -10.0


def test_pack_unknown_key_and_unpack_wrong_length() -> None:
    spec = SPECS["covid"]
    with pytest.raises(KeyError, match="zeta"):
        spec.pack({"zeta": 1.0})
    with pytest.raises(ValueError, match=r"expected theta of shape \(3,\)"):
        spec.unpack(np.zeros(2))


def test_unpack_base_for_fixed() -> None:
    spec = SPECS["covid"]
    out = spec.unpack(spec.pack(), base={"sigma": 0.25})
    assert out["sigma"] == 0.25


def test_with_overrides() -> None:
    spec = SPECS["covid"]
    s2 = spec.with_overrides(sigma={"fixed": False})
    assert "sigma" in s2.free_names
    s3 = spec.with_overrides(omega={"init": 0.0, "lower": 0.0, "log_scale": False, "fixed": True})
    assert s3.defaults()["omega"] == 0.0
    with pytest.raises(ValueError, match="log_scale requires lower > 0"):
        spec.with_overrides(omega={"init": 0.0, "lower": 0.0})
    with pytest.raises(KeyError):
        spec.with_overrides(zeta={"fixed": True})
    with pytest.raises(KeyError, match="unknown fields"):
        spec.with_overrides(beta={"colour": "red"})

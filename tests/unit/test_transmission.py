"""T-TR-1..3: transmission functions."""

from __future__ import annotations

import numpy as np
import pytest

from epiforecast.config import ConfigError, TransmissionConfig
from epiforecast.models import get_backend, make_transmission, register_transmission

NB = get_backend(name="numpy")
SEAS = TransmissionConfig(
    kind="seasonal",
    params={"beta0": "b0", "amplitude": "a", "phase": "p"},
    options={"period_days": 365.25},
)
P = {"b0": 0.4, "a": 0.3, "p": 40.0}


def test_tr1_zero_amplitude_equals_constant() -> None:
    seas = make_transmission(SEAS)
    const = make_transmission(TransmissionConfig(kind="constant", params={"beta": "b0"}))
    t = np.linspace(0, 1000, 101)
    np.testing.assert_array_equal(seas(t, {**P, "a": 0.0}, NB), np.full_like(t, 0.4))
    assert const(t, P, NB) == 0.4


def test_tr2_periodic() -> None:
    f = make_transmission(SEAS)
    t = np.linspace(0, 400, 77)
    np.testing.assert_allclose(f(t, P, NB), f(t + 365.25, P, NB), rtol=1e-12)


def test_tr3_peak_at_phase() -> None:
    f = make_transmission(SEAS)
    t = np.arange(0, 365.25, 0.1)
    assert abs(t[np.argmax(f(t, P, NB))] - 40.0) <= 0.5


def test_unknown_kind_and_missing_role() -> None:
    with pytest.raises(ConfigError, match=r"unknown transmission kind 'bogus'.*constant"):
        make_transmission(TransmissionConfig(kind="bogus", params={}))
    with pytest.raises(ConfigError, match=r"missing \['beta'\]"):
        make_transmission(TransmissionConfig(kind="neural", params={}))
    with pytest.raises(ConfigError, match=r"missing \['amplitude'\]"):
        make_transmission(TransmissionConfig(kind="seasonal", params={"beta0": "b", "phase": "p"}))


def test_register_duplicate_rejected() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_transmission("constant")(lambda cfg: None)  # type: ignore[arg-type,return-value]


def test_neural_kind_calls_the_supplied_function() -> None:
    f = make_transmission(TransmissionConfig(kind="neural", params={"beta": "b"}))
    assert f(3.0, {"b": lambda t: 2 * t}, NB) == 6.0
    assert f(3.0, {"b": 0.4}, NB) == 0.4

"""T-CFG2M-1: every disease YAML builds and integrates."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from epiforecast.config import load_disease_config
from epiforecast.models import build_model
from epiforecast.paths import CONFIGS_DIR

YAMLS = sorted((CONFIGS_DIR / "diseases").glob("*.yaml"))


@pytest.mark.parametrize("path", YAMLS, ids=[p.stem for p in YAMLS])
def test_cfg2m1_every_yaml_builds(path) -> None:
    m = build_model(load_disease_config(path).model)
    assert m.describe()
    y0 = m.initial_state({m.compartment_names[1]: 1e-4})
    sol = solve_ivp(m.rhs_numpy(), (0, 100), y0, method="LSODA")
    assert sol.success and np.all(np.isfinite(sol.y))

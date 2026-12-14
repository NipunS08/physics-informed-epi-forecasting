"""Generation-time-aware transfer (rigour check): the network's output means the same weekly
growth for every disease, and the cross-disease model is unchanged without it."""

from __future__ import annotations

import pytest

from epiforecast.config.loader import load_disease_config
from epiforecast.evaluation.config import CrossDiseaseModel
from epiforecast.fitting.config import load_fitting_config
from epiforecast.physics_informed.generation import LITERATURE_DAYS, generation_weeks
from epiforecast.physics_informed.spec import ode_spec

DISEASES = ("covid", "flu", "dengue")


def test_generation_weeks() -> None:
    lit = generation_weeks("literature")
    assert lit == {d: v / 7 for d, v in LITERATURE_DAYS.items()}
    mod = generation_weeks("model")
    assert set(mod) == set(DISEASES) and all(0.3 < t < 10 for t in mod.values())
    assert mod["dengue"] > mod["covid"]  # the mosquito cycle is slow
    with pytest.raises(ValueError, match="unknown"):
        generation_weeks("guess")


def test_generation_time_needs_the_ode() -> None:
    with pytest.raises(ValueError, match="kind must be ode"):
        CrossDiseaseModel(kind="direct", generation_time="model")


@pytest.mark.torch
@pytest.mark.parametrize("source", ["model", "literature"])
def test_same_output_same_growth_with_model_generation_times(source: str) -> None:
    """A constant output r gives every disease about r per week of growth when T is the one
    its own model implies; with published T the growth differs by disease (what the model
    source corrects)."""
    import torch

    from epiforecast.physics_informed.cross_disease import make_xd_net

    fit = load_fitting_config()
    specs = {
        i + 1: ode_spec(load_disease_config(d), fit.diseases[d].initial_state)
        for i, d in enumerate(DISEASES)
    }
    gen = {i + 1: t for i, t in enumerate(generation_weeks(source)[d] for d in DISEASES)}
    net = make_xd_net(specs, 4, (1, 2, 3, 4), 8, generation_weeks=gen)  # type: ignore[arg-type]
    plain = make_xd_net(specs, 4, (1, 2, 3, 4), 8)  # type: ignore[arg-type]
    r = 0.05
    growth = {}
    with torch.no_grad():
        for n in (net, plain):
            n.state_head.weight.zero_()
            n.beta_net[-1].weight.zero_()
            n.beta_net[-1].bias.fill_(r)
        for k in specs:
            x = torch.zeros(3, 6, 7, dtype=torch.float64)
            x[:, :, -1] = k
            growth[k] = float(net(x)[:, 3].mean()) / 4  # per week, over 4 weeks
            g_plain = float(plain(x)[:, 3].mean()) / 4
            # with T > 1 week the same output moves the ODE more than the plain model's g
            assert (growth[k] > g_plain) == (gen[k] > 1)
    if source == "model":
        for k in specs:
            assert growth[k] == pytest.approx(r, rel=0.3), (k, growth)
    else:
        assert max(growth.values()) / min(growth.values()) > 1.5

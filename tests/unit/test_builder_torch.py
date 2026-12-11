"""T-BLD-8 and torch parity of the builder."""

from __future__ import annotations

import numpy as np
import pytest

from epiforecast.config import load_disease_config
from epiforecast.models import build_model

pytestmark = pytest.mark.torch

DISEASES = ("covid", "flu", "dengue")


@pytest.mark.parametrize("disease", DISEASES)
def test_torch_parity(disease: str) -> None:
    import torch

    m = build_model(load_disease_config(disease).model)
    rng = np.random.default_rng(3)
    ys = rng.uniform(0.01, 1.0, size=(16, m.n_states))
    out_t = m.rhs(7.5, torch.tensor(ys, dtype=torch.float64))
    assert out_t.dtype == torch.float64
    np.testing.assert_allclose(out_t.numpy(), m.rhs(7.5, ys), rtol=1e-12, atol=1e-15)
    t_tensor = m.rhs(torch.tensor(7.5, dtype=torch.float64), torch.tensor(ys))
    np.testing.assert_allclose(t_tensor.numpy(), m.rhs(7.5, ys), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("disease", DISEASES)
def test_bld8_gradcheck(disease: str) -> None:
    import torch

    cfg = load_disease_config(disease)
    m = build_model(cfg.model)
    beta_name = next(iter(cfg.model.transmission.values())).params.get(
        "beta", next(iter(cfg.model.transmission.values())).params.get("beta0")
    )
    y = torch.tensor(
        np.random.default_rng(4).uniform(0.05, 1.0, size=(3, m.n_states)),
        dtype=torch.float64,
        requires_grad=True,
    )
    beta = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)

    def f(y_: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return m.rhs(11.0, y_, {beta_name: b})

    assert torch.autograd.gradcheck(f, (y, beta))


def test_torch_float32_and_integer() -> None:
    import torch

    m = build_model(load_disease_config("covid").model)
    y = torch.tensor([0.99, 0.005, 0.005, 0.0, 0.0], dtype=torch.float32)
    assert m.rhs(0.0, y).dtype == torch.float32
    assert m.rhs(0.0, torch.tensor([1, 0, 0, 0, 0])).dtype == torch.float64

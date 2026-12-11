"""T-BK-1/2: backend shim."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from epiforecast.models.backend import NumpyBackend, get_backend


def test_bk2_import_without_torch() -> None:
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import epiforecast.models as m\n"
        "from epiforecast.config import load_disease_config\n"
        "mod = m.build_model(load_disease_config('dengue').model)\n"
        "y = mod.initial_state({'Ih': 1e-3})\n"
        "print(mod.rhs(0.0, y).shape)\n"
        "try:\n"
        "    m.get_backend(name='torch')\n"
        "except ImportError as e:\n"
        "    assert 'uv sync --extra torch' in str(e)\n"
        "else:\n"
        "    raise SystemExit('expected ImportError')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert "(8,)" in out.stdout


def test_numpy_default_and_unknown() -> None:
    assert get_backend().name == "numpy"
    assert get_backend(np.zeros(3)).name == "numpy"
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend(name="jax")


def test_numpy_methods() -> None:
    b = NumpyBackend()
    x = b.asarray([1, 2, 3])
    assert x.dtype == np.float64
    assert b.stack([x, x], axis=-1).shape == (3, 2)
    assert b.sum(np.ones((2, 3)), axis=-1).tolist() == [3.0, 3.0]
    assert b.cos(0.0) == 1.0
    assert b.matmul(np.eye(2), np.ones(2)).tolist() == [1.0, 1.0]


@pytest.mark.torch
def test_bk1_numpy_torch_parity() -> None:
    import torch

    tb, nb = get_backend(name="torch"), get_backend(name="numpy")
    assert get_backend(torch.zeros(1)).name == "torch"
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 5))
    b = rng.normal(size=(5, 3))
    ta, tbm = torch.tensor(a), torch.tensor(b)
    np.testing.assert_allclose(tb.sum(ta, axis=-1).numpy(), nb.sum(a, axis=-1), rtol=1e-12)
    np.testing.assert_allclose(tb.cos(ta).numpy(), nb.cos(a), rtol=1e-12)
    np.testing.assert_allclose(tb.matmul(ta, tbm).numpy(), nb.matmul(a, b), rtol=1e-12)
    np.testing.assert_allclose(
        tb.stack([ta, ta], axis=-1).numpy(), nb.stack([a, a], axis=-1), rtol=1e-12
    )
    assert float(tb.cos(0.0)) == 1.0
    assert tb.asarray([1, 2]).dtype == torch.float64
    like = torch.zeros(1, dtype=torch.float32)
    assert tb.asarray([1.0], like=like).dtype == torch.float32

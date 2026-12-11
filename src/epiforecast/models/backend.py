"""Minimal NumPy / Torch backend shim (subtask 1.4, AD-4). Torch is imported lazily."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

Array = Any  # numpy.ndarray | torch.Tensor; Any so torch isn't imported for typing

_TORCH_HINT = "torch is not installed; run `uv sync --extra torch` (or pip install '.[torch]')"


class Backend(Protocol):
    name: str

    def asarray(self, x: Any, like: Array | None = None) -> Array: ...
    def stack(self, xs: Sequence[Array], axis: int = -1) -> Array: ...
    def sum(self, x: Array, axis: int = -1) -> Array: ...
    def cos(self, x: Array) -> Array: ...
    def matmul(self, a: Array, b: Array) -> Array: ...


class NumpyBackend:
    name = "numpy"

    def asarray(self, x: Any, like: Array | None = None) -> Array:
        return np.asarray(x, dtype=np.float64)

    def stack(self, xs: Sequence[Array], axis: int = -1) -> Array:
        return np.stack(list(xs), axis=axis)

    def sum(self, x: Array, axis: int = -1) -> Array:
        return np.sum(x, axis=axis)

    def cos(self, x: Array) -> Array:
        return np.cos(x)

    def matmul(self, a: Array, b: Array) -> Array:
        return np.matmul(a, b)


class TorchBackend:
    name = "torch"

    def __init__(self) -> None:
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:  # pragma: no cover - exercised only without torch
            raise ImportError(_TORCH_HINT) from exc
        self._torch: Any = torch

    def asarray(self, x: Any, like: Array | None = None) -> Array:
        t = self._torch
        if like is not None and isinstance(like, t.Tensor):
            return t.as_tensor(x, dtype=like.dtype, device=like.device)
        return t.as_tensor(x, dtype=t.float64)

    def stack(self, xs: Sequence[Array], axis: int = -1) -> Array:
        t = self._torch
        ref = next((x for x in xs if isinstance(x, t.Tensor)), None)
        return t.stack([self.asarray(x, like=ref) for x in xs], dim=axis)

    def sum(self, x: Array, axis: int = -1) -> Array:
        return self._torch.sum(x, dim=axis)

    def cos(self, x: Array) -> Array:
        t = self._torch
        if not isinstance(x, t.Tensor):
            x = self.asarray(x)
        return t.cos(x)

    def matmul(self, a: Array, b: Array) -> Array:
        return self._torch.matmul(a, b)


_NUMPY = NumpyBackend()
_TORCH: TorchBackend | None = None


def get_backend(x: Array | None = None, name: str | None = None) -> Backend:
    """Resolve the backend from an explicit name, or by inspecting `x`
    (type(x).__module__ starts with 'torch' -> TorchBackend), defaulting to NumpyBackend.
    Raises ImportError with an install hint if torch is requested but missing."""
    global _TORCH
    if name is None:
        name = "torch" if x is not None and type(x).__module__.startswith("torch") else "numpy"
    if name == "numpy":
        return _NUMPY
    if name == "torch":
        if _TORCH is None:
            _TORCH = TorchBackend()
        return _TORCH
    raise ValueError(f"unknown backend '{name}' (expected 'numpy' or 'torch')")

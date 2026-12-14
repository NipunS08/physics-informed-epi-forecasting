"""Residual functions for least_squares (open decision of the physics baselines: loss function).

All take predicted and observed weekly counts (same shape, no NaN) and return residuals
whose sum of squares is the loss. Weekly counts span 0 to 10^6, so raw squared error would
fit only the largest peak; each option below compresses the scale differently:

- ``sqrt``: sqrt(pred) - sqrt(obs). Variance-stabilizing for Poisson counts; peaks and
  troughs both count. Default.
- ``log1p``: log1p(pred) - log1p(obs). Relative error; weighs small counts more.
- ``poisson``: signed Poisson deviance residuals.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
Residuals = Callable[[FloatArray, FloatArray], FloatArray]


def sqrt_residuals(pred: FloatArray, obs: FloatArray) -> FloatArray:
    out: FloatArray = np.sqrt(np.clip(pred, 0.0, None)) - np.sqrt(obs)
    return out


def log1p_residuals(pred: FloatArray, obs: FloatArray) -> FloatArray:
    out: FloatArray = np.log1p(np.clip(pred, 0.0, None)) - np.log1p(obs)
    return out


def poisson_residuals(pred: FloatArray, obs: FloatArray) -> FloatArray:
    mu = np.clip(pred, 0.0, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(obs > 0, obs * np.log(obs / np.clip(mu, 1e-9, None)), 0.0)
    dev = 2.0 * (term - (obs - mu))
    out: FloatArray = np.sign(mu - obs) * np.sqrt(np.clip(dev, 0.0, None))
    return out


LOSSES: dict[str, Residuals] = {
    "sqrt": sqrt_residuals,
    "log1p": log1p_residuals,
    "poisson": poisson_residuals,
}


def get_loss(name: str) -> Residuals:
    try:
        return LOSSES[name]
    except KeyError:
        raise KeyError(f"unknown loss '{name}'; available: {sorted(LOSSES)}") from None

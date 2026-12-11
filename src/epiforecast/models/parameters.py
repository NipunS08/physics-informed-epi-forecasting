"""Named parameters <-> flat optimizer vectors (subtask 1.5)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from epiforecast.config.schema import ParameterConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

_FIELDS = ("init", "lower", "upper", "fixed", "log_scale")


@dataclass(frozen=True)
class ParameterSpec:
    names: tuple[str, ...]  # all parameters, config order
    init: FloatArray  # natural scale, shape (P,)
    lower: FloatArray
    upper: FloatArray
    free_mask: BoolArray  # True = optimized
    log_mask: BoolArray  # True = optimizer works in log space

    @classmethod
    def from_config(cls, params: Mapping[str, ParameterConfig]) -> ParameterSpec:
        names = tuple(params)
        cfgs = [params[n] for n in names]
        return cls(
            names=names,
            init=np.array([c.init for c in cfgs], dtype=np.float64),
            lower=np.array([c.lower for c in cfgs], dtype=np.float64),
            upper=np.array([c.upper for c in cfgs], dtype=np.float64),
            free_mask=np.array([not c.fixed for c in cfgs], dtype=bool),
            log_mask=np.array([c.log_scale for c in cfgs], dtype=bool),
        )

    @property
    def free_names(self) -> tuple[str, ...]:
        return tuple(n for n, f in zip(self.names, self.free_mask, strict=True) if f)

    def defaults(self) -> dict[str, float]:
        """Natural-scale init values for all parameters."""
        return {n: float(v) for n, v in zip(self.names, self.init, strict=True)}

    @staticmethod
    def _to_opt(values: FloatArray, log: BoolArray) -> FloatArray:
        out = values.astype(np.float64, copy=True)
        out[log] = np.log(out[log])
        return out

    def pack(self, values: Mapping[str, float] | None = None) -> FloatArray:
        """Free parameters only, in optimizer space (log applied where log_mask).
        Missing keys fall back to init. Unknown keys raise KeyError."""
        values = values or {}
        unknown = sorted(set(values) - set(self.names))
        if unknown:
            raise KeyError(f"unknown parameters {unknown}")
        natural = np.array(
            [float(values.get(n, d)) for n, d in zip(self.names, self.init, strict=True)],
            dtype=np.float64,
        )
        fm = self.free_mask
        return self._to_opt(natural[fm], self.log_mask[fm])

    def unpack(
        self, theta: FloatArray, base: Mapping[str, float] | None = None
    ) -> dict[str, float]:
        """Inverse of pack: returns ALL parameters on natural scale (fixed ones from `base`
        or init). Raises ValueError if theta has the wrong length."""
        theta = np.asarray(theta, dtype=np.float64)
        n_free = int(self.free_mask.sum())
        if theta.shape != (n_free,):
            raise ValueError(f"expected theta of shape ({n_free},), got {theta.shape}")
        out = {n: float(v) for n, v in zip(self.names, self.init, strict=True)}
        if base:
            out.update({k: float(v) for k, v in base.items() if k in out})
        free_log = self.log_mask[self.free_mask]
        for name, value, is_log in zip(self.free_names, theta, free_log, strict=True):
            out[name] = float(np.exp(value)) if is_log else float(value)
        return out

    def bounds(self) -> tuple[FloatArray, FloatArray]:
        """(lo, hi) for the free parameters in optimizer space, as
        scipy.optimize.least_squares(bounds=...) expects."""
        fm = self.free_mask
        log = self.log_mask[fm]
        return self._to_opt(self.lower[fm], log), self._to_opt(self.upper[fm], log)

    def with_overrides(self, **changes: dict[str, Any]) -> ParameterSpec:
        """E.g. spec.with_overrides(sigma={'fixed': False}) for ablations (week 12).
        Keys per parameter: init, lower, upper, fixed, log_scale. The result is re-validated
        with the ParameterConfig rules (bounds; log_scale requires lower > 0)."""
        unknown = sorted(set(changes) - set(self.names))
        if unknown:
            raise KeyError(f"unknown parameters {unknown}")
        cfgs: dict[str, ParameterConfig] = {}
        for i, n in enumerate(self.names):
            current: dict[str, Any] = {
                "init": float(self.init[i]),
                "lower": float(self.lower[i]),
                "upper": float(self.upper[i]),
                "fixed": not bool(self.free_mask[i]),
                "log_scale": bool(self.log_mask[i]),
            }
            change = changes.get(n, {})
            bad = sorted(set(change) - set(_FIELDS))
            if bad:
                raise KeyError(f"parameter '{n}': unknown fields {bad}")
            current.update(change)
            cfg = ParameterConfig(**current)
            if cfg.log_scale and cfg.lower <= 0:
                raise ValueError(f"parameter '{n}': log_scale requires lower > 0 (got {cfg.lower})")
            cfgs[n] = cfg
        return ParameterSpec.from_config(cfgs)

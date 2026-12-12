"""Pluggable transmission functions beta(t) (subtask 1.6.a, AD-3)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from epiforecast.config.loader import ConfigError
from epiforecast.config.schema import TransmissionConfig
from epiforecast.models.backend import Array, Backend


class TransmissionFunction(Protocol):
    def __call__(self, t: Array | float, params: Mapping[str, Any], backend: Backend) -> Array: ...


TransmissionFactory = Callable[[TransmissionConfig], TransmissionFunction]

TRANSMISSION_REGISTRY: dict[str, TransmissionFactory] = {}
TRANSMISSION_ROLES: dict[str, tuple[str, ...]] = {}


def register_transmission(
    kind: str, roles: tuple[str, ...] = ()
) -> Callable[[TransmissionFactory], TransmissionFactory]:
    """Decorator registering a factory under `kind`; raises if already registered.
    `roles` lists the required keys of TransmissionConfig.params."""

    def deco(factory: TransmissionFactory) -> TransmissionFactory:
        if kind in TRANSMISSION_REGISTRY:
            raise ValueError(f"transmission kind '{kind}' already registered")
        TRANSMISSION_REGISTRY[kind] = factory
        TRANSMISSION_ROLES[kind] = roles
        return factory

    return deco


def make_transmission(cfg: TransmissionConfig) -> TransmissionFunction:
    """Build the closure for `cfg`, checking kind and required roles."""
    if cfg.kind not in TRANSMISSION_REGISTRY:
        raise ConfigError(
            f"unknown transmission kind '{cfg.kind}'; registered: {sorted(TRANSMISSION_REGISTRY)}"
        )
    missing = [r for r in TRANSMISSION_ROLES[cfg.kind] if r not in cfg.params]
    if missing:
        raise ConfigError(
            f"transmission kind '{cfg.kind}' requires params roles "
            f"{list(TRANSMISSION_ROLES[cfg.kind])}; missing {missing}"
        )
    return TRANSMISSION_REGISTRY[cfg.kind](cfg)


@register_transmission("constant", roles=("beta",))
def make_constant(cfg: TransmissionConfig) -> TransmissionFunction:
    p = cfg.params["beta"]

    def beta(t: Array | float, params: Mapping[str, Any], backend: Backend) -> Array:
        return params[p]

    return beta


@register_transmission("seasonal", roles=("beta0", "amplitude", "phase"))
def make_seasonal(cfg: TransmissionConfig) -> TransmissionFunction:
    b0, amp, ph = cfg.params["beta0"], cfg.params["amplitude"], cfg.params["phase"]
    period = float(cfg.options.get("period_days", 365.25))
    two_pi_over_p = 2.0 * math.pi / period

    def beta(t: Array | float, params: Mapping[str, Any], backend: Backend) -> Array:
        return params[b0] * (1.0 + params[amp] * backend.cos(two_pi_over_p * (t - params[ph])))

    return beta


@register_transmission("neural", roles=("beta",))
def make_neural(cfg: TransmissionConfig) -> TransmissionFunction:
    """Step 5: beta(t) supplied at run time. ``params[<beta>]`` is a callable t -> beta(t)
    (e.g. a network output, one value per batch row), or a number for a constant."""
    p = cfg.params["beta"]

    def beta(t: Array | float, params: Mapping[str, Any], backend: Backend) -> Array:
        b = params[p]
        return b(t) if callable(b) else b

    return beta

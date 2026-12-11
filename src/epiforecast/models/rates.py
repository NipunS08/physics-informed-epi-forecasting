"""Per-transition flow functions and their registry (subtask 1.6.b)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from epiforecast.models.backend import Array, Backend
from epiforecast.models.transmission import TransmissionFunction


@dataclass(frozen=True)
class RateContext:
    """Resolved, index-based view of one transition's config, built once by build_model."""

    source_idx: int | None
    infectious_idx: tuple[int, ...] = ()
    normalize_idx: tuple[int, ...] = ()
    param: str | None = None
    group_idx: tuple[int, ...] = ()
    transmission: TransmissionFunction | None = None


class RateFunction(Protocol):
    def __call__(
        self,
        ctx: RateContext,
        t: Array | float,
        y: Array,
        params: Mapping[str, Any],
        backend: Backend,
    ) -> Array: ...


@dataclass(frozen=True)
class RateSpec:
    """Which `args` keys a rate requires, and whether it needs a source compartment."""

    required: tuple[str, ...]
    optional: tuple[str, ...] = ()
    needs_source: bool = True


RATE_REGISTRY: dict[str, RateFunction] = {}
RATE_SPECS: dict[str, RateSpec] = {}


def register_rate(
    name: str,
    *,
    required: tuple[str, ...],
    optional: tuple[str, ...] = (),
    needs_source: bool = True,
) -> Callable[[RateFunction], RateFunction]:
    """Decorator registering a rate function and its argument contract."""

    def deco(fn: RateFunction) -> RateFunction:
        if name in RATE_REGISTRY:
            raise ValueError(f"rate '{name}' already registered")
        RATE_REGISTRY[name] = fn
        RATE_SPECS[name] = RateSpec(required, optional, needs_source)
        return fn

    return deco


@register_rate("linear", required=("param",))
def linear(
    ctx: RateContext, t: Array | float, y: Array, params: Mapping[str, Any], backend: Backend
) -> Array:
    """flow = k * y[source]"""
    return params[ctx.param] * y[..., ctx.source_idx]  # type: ignore[index]


@register_rate("force_of_infection", required=("transmission", "infectious", "normalize_by"))
def force_of_infection(
    ctx: RateContext, t: Array | float, y: Array, params: Mapping[str, Any], backend: Backend
) -> Array:
    """flow = beta(t) * y[source] * sum(y[infectious]) / sum(y[normalize_by])"""
    assert ctx.transmission is not None
    infectious = backend.sum(y[..., list(ctx.infectious_idx)], axis=-1)
    denom = backend.sum(y[..., list(ctx.normalize_idx)], axis=-1)
    return ctx.transmission(t, params, backend) * y[..., ctx.source_idx] * infectious / denom


@register_rate("group_inflow", required=("param", "group"), needs_source=False)
def group_inflow(
    ctx: RateContext, t: Array | float, y: Array, params: Mapping[str, Any], backend: Backend
) -> Array:
    """flow = k * sum(y[group]) into target (births balancing deaths)"""
    return params[ctx.param] * backend.sum(y[..., list(ctx.group_idx)], axis=-1)  # type: ignore[index]

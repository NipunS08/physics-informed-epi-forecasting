"""Declarative compartment builder (subtask 1.6.c, AD-1, AD-2)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from epiforecast.config.loader import ConfigError
from epiforecast.config.schema import ModelConfig, TransitionConfig
from epiforecast.models.backend import Array, Backend, get_backend
from epiforecast.models.parameters import ParameterSpec
from epiforecast.models.rates import RATE_REGISTRY, RATE_SPECS, RateContext, RateFunction
from epiforecast.models.transmission import TransmissionFunction, make_transmission

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CompartmentModel:
    name: str
    state_names: tuple[str, ...]  # compartments in group order, then counters
    compartment_names: tuple[str, ...]  # excludes counters
    counter_names: tuple[str, ...]
    transition_names: tuple[str, ...]
    groups: dict[str, tuple[int, ...]]  # group name -> state indices
    stoichiometry: NDArray[np.int8]  # (n_states, n_transitions), entries in {-1, 0, 1}
    parameters: ParameterSpec
    _rates: tuple[tuple[RateFunction, RateContext], ...]
    time_unit: str = "day"
    transmission_kinds: dict[str, str] = field(default_factory=dict)
    _cache: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def n_states(self) -> int:
        return len(self.state_names)

    @property
    def n_transitions(self) -> int:
        return len(self.transition_names)

    def index(self, name: str) -> int:
        try:
            return self.state_names.index(name)
        except ValueError:
            raise KeyError(f"unknown state '{name}'; states: {list(self.state_names)}") from None

    def _merged_params(self, params: Mapping[str, Any] | None) -> Mapping[str, Any]:
        defaults: dict[str, float] | None = self._cache.get("defaults")
        if defaults is None:
            defaults = self.parameters.defaults()
            self._cache["defaults"] = defaults
        if not params:
            return defaults
        merged: dict[str, Any] = dict(defaults)
        merged.update(params)
        return merged

    def _prepare(self, y: Array, backend: Backend | None) -> tuple[Array, Backend]:
        backend = backend or get_backend(y)
        if backend.name == "numpy":
            y = np.asarray(y, dtype=np.float64)
        elif not y.is_floating_point():
            y = backend.asarray(y)
        if y.shape[-1] != self.n_states:
            raise ValueError(
                f"expected y.shape[-1] == {self.n_states} ({','.join(self.state_names)}), "
                f"got {y.shape[-1]}"
            )
        return y, backend

    def _stoich_t(self, backend: Backend, y: Array) -> Array:
        key = (backend.name, str(getattr(y, "dtype", "")), str(getattr(y, "device", "")))
        s_t = self._cache.get(key)
        if s_t is None:
            s_t = backend.asarray(self.stoichiometry.T.astype(np.float64), like=y)
            self._cache[key] = s_t
        return s_t

    def flows(
        self,
        t: Array | float,
        y: Array,
        params: Mapping[str, Any] | None = None,
        backend: Backend | None = None,
    ) -> Array:
        """Shape y.shape[:-1] + (n_transitions,). params=None -> parameters.defaults()."""
        y, backend = self._prepare(y, backend)
        p = self._merged_params(params)
        return backend.stack([rate(ctx, t, y, p, backend) for rate, ctx in self._rates], axis=-1)

    def rhs(
        self,
        t: Array | float,
        y: Array,
        params: Mapping[str, Any] | None = None,
        backend: Backend | None = None,
    ) -> Array:
        """dy/dt, same shape as y. Equals flows(t, y) @ stoichiometry.T.
        Backend is inferred from y when not given (get_backend(y))."""
        y, backend = self._prepare(y, backend)
        p = self._merged_params(params)
        f = backend.stack([rate(ctx, t, y, p, backend) for rate, ctx in self._rates], axis=-1)
        return backend.matmul(f, self._stoich_t(backend, y))

    def rhs_numpy(
        self, params: Mapping[str, float] | None = None
    ) -> Callable[[float, FloatArray], FloatArray]:
        """Closure f(t, y) for scipy.integrate.solve_ivp. Resolves defaults once."""
        p = dict(self._merged_params(params))
        backend = get_backend(name="numpy")
        rates = self._rates
        s_t = self.stoichiometry.T.astype(np.float64)
        n = self.n_states

        def f(t: float, y: FloatArray) -> FloatArray:
            y = np.asarray(y, dtype=np.float64)
            if y.shape[-1] != n:
                raise ValueError(f"expected y.shape[-1] == {n}, got {y.shape[-1]}")
            flows = np.stack([rate(ctx, t, y, p, backend) for rate, ctx in rates], axis=-1)
            out: FloatArray = flows @ s_t
            return out

        return f

    def initial_state(
        self, seeds: Mapping[str, float], fill: Mapping[str, str] | None = None
    ) -> FloatArray:
        """Build y0 (float64, shape (n_states,)). `seeds` gives fractions for named
        compartments. For each group, the remainder 1 - sum(seeded) goes to the group's 'fill'
        compartment (default: the first compartment listed in the group). Counters start at 0.
        Raises ValueError if a seed is negative, or a group's seeds sum to more than 1."""
        fill = dict(fill or {})
        y0 = np.zeros(self.n_states, dtype=np.float64)
        for name, value in seeds.items():
            idx = self.index(name)
            if name in self.counter_names:
                raise ValueError(f"cannot seed counter '{name}'")
            if value < 0:
                raise ValueError(f"seed for '{name}' is negative ({value})")
            y0[idx] = float(value)
        for group, idxs in self.groups.items():
            fill_name = fill.get(group, self.state_names[idxs[0]])
            fill_idx = self.index(fill_name)
            if fill_idx not in idxs:
                raise ValueError(f"fill compartment '{fill_name}' is not in group '{group}'")
            seeded = sum(float(y0[i]) for i in idxs if self.state_names[i] in seeds)
            if seeded > 1.0 + 1e-12:
                raise ValueError(f"seeds for group '{group}' sum to {seeded} > 1")
            if fill_name not in seeds:
                y0[fill_idx] = 1.0 - seeded
        return y0

    def describe(self) -> str:
        """Human-readable equations, one line per state, plus the time-origin note."""
        lines = [f"model: {self.name} (time unit: {self.time_unit})"]
        for g, idxs in self.groups.items():
            lines.append(f"group {g}: {', '.join(self.state_names[i] for i in idxs)}")
        if self.counter_names:
            lines.append(f"counters: {', '.join(self.counter_names)}")
        lines.append("")
        for i, s in enumerate(self.state_names):
            terms = []
            for j, tr in enumerate(self.transition_names):
                v = int(self.stoichiometry[i, j])
                if v:
                    terms.append(f"{'+' if v > 0 else '-'} {tr}")
            lines.append(f"d{s}/dt = {' '.join(terms) if terms else '0'}")
        if any(k != "constant" for k in self.transmission_kinds.values()):
            lines.append("")
            lines.append(
                "note: t = 0 corresponds to data.start of the series being modelled; "
                "seasonal phase parameters are relative to that date."
            )
        return "\n".join(lines)


def _as_list(value: Any, *, tr: str, key: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return list(value)
    raise ConfigError(f"transition '{tr}': args.{key} must be a name or list of names")


def _resolve_context(
    tr: TransitionConfig,
    cfg: ModelConfig,
    name_to_idx: Mapping[str, int],
    group_idx: Mapping[str, tuple[int, ...]],
    channels: Mapping[str, TransmissionFunction],
) -> RateContext:
    if tr.rate not in RATE_REGISTRY:
        raise ConfigError(
            f"transition '{tr.name}': unknown rate '{tr.rate}'; registered: {sorted(RATE_REGISTRY)}"
        )
    spec = RATE_SPECS[tr.rate]
    missing = [k for k in spec.required if k not in tr.args]
    if missing:
        raise ConfigError(
            f"transition '{tr.name}': rate '{tr.rate}' requires args {list(spec.required)}; "
            f"missing {missing}"
        )
    extra = sorted(set(tr.args) - set(spec.required) - set(spec.optional))
    if extra:
        raise ConfigError(f"transition '{tr.name}': rate '{tr.rate}' got unexpected args {extra}")
    if spec.needs_source and tr.source is None:
        raise ConfigError(f"transition '{tr.name}': rate '{tr.rate}' requires a source")

    def group_of(key: str) -> tuple[int, ...]:
        g = tr.args[key]
        if not isinstance(g, str) or g not in group_idx:
            raise ConfigError(f"transition '{tr.name}': args.{key} must name a group; got {g!r}")
        return group_idx[g]

    param = tr.args.get("param")
    if param is not None and (not isinstance(param, str) or param not in cfg.parameters):
        raise ConfigError(f"transition '{tr.name}': unknown parameter {param!r}")
    transmission = None
    if "transmission" in tr.args:
        ch = tr.args["transmission"]
        if not isinstance(ch, str) or ch not in channels:
            raise ConfigError(
                f"transition '{tr.name}': unknown transmission channel {ch!r}; "
                f"declared: {sorted(channels)}"
            )
        transmission = channels[ch]
    infectious: tuple[int, ...] = ()
    if "infectious" in tr.args:
        names = _as_list(tr.args["infectious"], tr=tr.name, key="infectious")
        unknown = [n for n in names if n not in name_to_idx]
        if unknown:
            raise ConfigError(f"transition '{tr.name}': unknown infectious compartments {unknown}")
        infectious = tuple(name_to_idx[n] for n in names)
    return RateContext(
        source_idx=name_to_idx[tr.source] if tr.source is not None else None,
        infectious_idx=infectious,
        normalize_idx=group_of("normalize_by") if "normalize_by" in tr.args else (),
        param=param if isinstance(param, str) else None,
        group_idx=group_of("group") if "group" in tr.args else (),
        transmission=transmission,
    )


def build_model(cfg: ModelConfig) -> CompartmentModel:
    """Assemble a CompartmentModel from any valid ModelConfig (no disease-specific code)."""
    compartments = tuple(c for comps in cfg.groups.values() for c in comps)
    counters = tuple(cfg.counters)
    state_names = compartments + counters
    name_to_idx = {n: i for i, n in enumerate(state_names)}
    group_idx = {g: tuple(name_to_idx[c] for c in comps) for g, comps in cfg.groups.items()}
    transition_names = tuple(t.name for t in cfg.transitions)
    t_idx = {n: j for j, n in enumerate(transition_names)}

    stoich = np.zeros((len(state_names), len(transition_names)), dtype=np.int8)
    for j, tr in enumerate(cfg.transitions):
        if tr.source is not None:
            stoich[name_to_idx[tr.source], j] = -1
        if tr.target is not None:
            stoich[name_to_idx[tr.target], j] = 1
    for c, tname in cfg.counters.items():
        stoich[name_to_idx[c], t_idx[tname]] = 1

    channels = {ch: make_transmission(tc) for ch, tc in cfg.transmission.items()}
    contexts = [
        _resolve_context(tr, cfg, name_to_idx, group_idx, channels) for tr in cfg.transitions
    ]
    rates = tuple(
        (RATE_REGISTRY[tr.rate], ctx) for tr, ctx in zip(cfg.transitions, contexts, strict=True)
    )
    return CompartmentModel(
        name=cfg.name,
        state_names=state_names,
        compartment_names=compartments,
        counter_names=counters,
        transition_names=transition_names,
        groups=group_idx,
        stoichiometry=stoich,
        parameters=ParameterSpec.from_config(cfg.parameters),
        _rates=rates,
        time_unit=cfg.time_unit,
        transmission_kinds={ch: tc.kind for ch, tc in cfg.transmission.items()},
    )

"""What the physics-informed models take from a disease config: the compartment model with every
transmission channel switched to ``kind: neural`` (beta supplied at run time), the fixed values
of the other parameters, the beta bounds, and a prior initial state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from epiforecast.config.schema import DiseaseConfig, TransmissionConfig
from epiforecast.fitting.config import SeedConfig
from epiforecast.models.builder import CompartmentModel, build_model

FloatArray = NDArray[np.float64]
_MIN_FRACTION = 1e-8  # floor of the prior state, so every compartment can be reached


@dataclass(frozen=True)
class ODESpec:
    disease: str
    model: CompartmentModel  # transmission channels of kind "neural"
    params: dict[str, float]  # every parameter at its config init value (beta ones unused)
    channels: tuple[str, ...]  # beta parameter of each transmission channel
    beta_lower: tuple[float, ...]
    beta_upper: tuple[float, ...]
    beta_init: tuple[float, ...]  # flat start: weekly incidence neither grows nor falls
    prior_state: FloatArray  # (n_compartments,) fractions per group (counters excluded)
    groups: tuple[tuple[int, ...], ...]  # compartment indices of each group
    counter: int  # state index of the observation counter
    counter_transition: int  # transition index that feeds the counter
    reporting_rate: str  # name of rho in params

    @property
    def n_compartments(self) -> int:
        return len(self.model.compartment_names)


def _base_beta(tc: TransmissionConfig) -> str:
    """The parameter giving a channel's transmission level (``beta`` or ``beta0``)."""
    for role in ("beta", "beta0"):
        if role in tc.params:
            return tc.params[role]
    raise ValueError(f"transmission kind '{tc.kind}' has no beta or beta0 role")


def weekly_change(
    model: CompartmentModel,
    params: Mapping[str, float],
    y0: FloatArray,
    counter: int,
    weeks: int = 4,
) -> float:
    """log(incidence in week `weeks` / incidence in week 0) from state `y0` (counters 0)."""
    sol = solve_ivp(
        model.rhs_numpy(dict(params)),
        (0.0, 7.0 * (weeks + 1)),
        y0,
        t_eval=7.0 * np.arange(weeks + 2),
        method="LSODA",
        rtol=1e-8,
        atol=1e-14,
    )
    c = sol.y[counter]
    return float(np.log(max(c[-1] - c[-2], 1e-300)) - np.log(max(c[1] - c[0], 1e-300)))


def _flat_scale(
    model: CompartmentModel,
    params: dict[str, float],
    names: tuple[str, ...],
    y0: FloatArray,
    counter: int,
) -> float:
    """Common factor on every channel's beta that makes the 4-week incidence change zero from
    the prior state: bisection in log space from 1/100 up to the first factor (1, 2, 4, ...)
    at which incidence grows (a much larger beta burns the epidemic out within the 4 weeks,
    so the change is not monotone on the whole range)."""
    base = {n: params[n] for n in names}

    def change(log_m: float) -> float:
        p = dict(params)
        p.update({n: v * float(np.exp(log_m)) for n, v in base.items()})
        return weekly_change(model, p, y0, counter)

    lo, hi = np.log(1e-2), 0.0
    while change(hi) < 0 and hi < np.log(1e2):
        hi += np.log(2.0)
    if change(lo) > 0 or change(hi) < 0:
        return 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if change(mid) < 0 else (lo, mid)
    return float(np.exp(0.5 * (lo + hi)))


def ode_spec(cfg: DiseaseConfig, seeds: Mapping[str, SeedConfig] | None = None) -> ODESpec:
    """`seeds`: the disease's physics-fit ``initial_state`` (fitting.yaml); their init values give
    the prior state. Without them every non-fill compartment starts at the floor."""
    channels = {ch: _base_beta(tc) for ch, tc in cfg.model.transmission.items()}
    neural = {
        ch: TransmissionConfig(kind="neural", params={"beta": p}) for ch, p in channels.items()
    }
    model = build_model(cfg.model.model_copy(update={"transmission": neural}))
    spec = model.parameters
    params = spec.defaults()
    names = tuple(channels.values())
    idx = [spec.names.index(n) for n in names]
    fractions: dict[str, float] = {}
    for seed in (seeds or {}).values():
        total = sum(seed.weights.values())
        for comp, w in seed.weights.items():
            fractions[comp] = fractions.get(comp, 0.0) + seed.init * w / total
    y0 = model.initial_state(fractions)
    n_comp = len(model.compartment_names)
    prior = np.maximum(y0[:n_comp], _MIN_FRACTION)
    groups = tuple(tuple(i for i in g if i < n_comp) for g in model.groups.values())
    for g in groups:
        prior[list(g)] /= prior[list(g)].sum()
    counter = model.index(cfg.observation.counter)
    feed = cfg.model.counters[cfg.observation.counter]
    y_prior = np.zeros(model.n_states)
    y_prior[:n_comp] = prior
    m = _flat_scale(model, params, names, y_prior, counter)
    lo = np.array([spec.lower[i] for i in idx])
    hi = np.array([spec.upper[i] for i in idx])
    flat = np.clip(np.array([params[n] for n in names]) * m, lo, hi)
    return ODESpec(
        disease=cfg.disease,
        model=model,
        params=params,
        channels=names,
        beta_lower=tuple(float(spec.lower[i]) for i in idx),
        beta_upper=tuple(float(spec.upper[i]) for i in idx),
        beta_init=tuple(float(v) for v in flat),
        prior_state=prior.astype(np.float64),
        groups=groups,
        counter=counter,
        counter_transition=model.transition_names.index(feed),
        reporting_rate=cfg.observation.reporting_rate,
    )

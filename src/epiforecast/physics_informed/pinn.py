"""PINN reference: a physics-informed neural network (PINN), fitted per location and origin.

On the last `fit_weeks` complete weeks before an origin, one small network u(t) = NN(t) gives
the compartment fractions (softmax per group, centred on the physics-fit prior state) and beta(t) of
every transmission channel (within the config bounds); the reporting rate rho is a free scalar.
The loss is

    mean over observed weeks of (log1p(rho N int_week counter_flow) - log1p(observed))^2
  + physics_weight * mean over collocation points of (d log u / dt - f(u, beta) / u)^2,

with f the disease's compartment ODE (``models.builder``) and daily collocation points (and
their midpoints) over the window. The counter flow (e.g. sigma E for COVID) is integrated over
each week with the trapezoid rule on the daily points.

Two forecasts come from one fit:

- ``pinn``: the ODE run forward from the network's state at the end of the window with beta held
  at its last value (the usual "identify with a PINN, then simulate" use);
- ``pinn_extrap``: the network itself evaluated after the window, the textbook PINN
  extrapolation, which is known to be poor (it is kept to show how poor).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from epiforecast.evaluation.config import PINNConfig
from epiforecast.evaluation.forecasters import FloatArray, Forecast, ok_series
from epiforecast.physics_informed.spec import ODESpec

_WEEK = pd.Timedelta(days=7)
_CACHE: dict[tuple[Any, ...], tuple[Forecast, Forecast]] = {}
_CACHE_SIZE = 64


@dataclass(frozen=True)
class PINNFit:
    """What a forecast needs from a fitted PINN (natural scale, numpy)."""

    state_end: FloatArray  # (n_states,) fractions at the window end, counters 0
    beta_end: FloatArray  # (channels,)
    rho: float
    extrap_weekly: FloatArray  # network-integrated weekly cases for the weeks after the window
    loss_data: float
    loss_physics: float
    r2_log: float


def _torch() -> Any:
    import torch

    torch.set_num_threads(1)
    return torch


def fit_pinn(
    spec: ODESpec,
    observed: FloatArray,
    population: float,
    cfg: PINNConfig,
    extra_weeks: int,
) -> PINNFit:
    """Fit on `observed` weekly counts (NaN = missing week), the window being weeks 0..W-1 with
    t = 0 at the start of week 0 (days). `extra_weeks` weeks after the window are integrated
    with the network for ``pinn_extrap``."""
    torch = _torch()
    nn = torch.nn
    torch.manual_seed(cfg.seed)
    n_weeks = len(observed)
    t_end = 7.0 * n_weeks
    n_states = spec.model.n_states
    n_comp = spec.n_compartments
    n_ch = len(spec.channels)
    f64 = torch.float64

    layers: list[Any] = []
    width = 1
    for _ in range(cfg.layers):
        layers += [nn.Linear(width, cfg.hidden), nn.Tanh()]
        width = cfg.hidden
    layers.append(nn.Linear(width, n_comp + n_ch))
    net = nn.Sequential(*layers).to(f64)
    with torch.no_grad():
        net[-1].weight.mul_(0.1)
        net[-1].bias.zero_()
    prior_logit = torch.as_tensor(np.log(spec.prior_state), dtype=f64)
    lower = torch.tensor(spec.beta_lower, dtype=f64)
    span = torch.tensor(spec.beta_upper, dtype=f64) - lower
    init = (np.asarray(spec.beta_init) - spec.beta_lower) / span.numpy()
    init = np.clip(init, 1e-3, 1 - 1e-3)
    beta_logit = torch.as_tensor(np.log(init / (1 - init)), dtype=f64)
    pspec = spec.model.parameters
    i_rho = pspec.names.index(spec.reporting_rate)
    rho_lo, rho_hi = math.log(pspec.lower[i_rho]), math.log(pspec.upper[i_rho])
    rho0 = (math.log(spec.params[spec.reporting_rate]) - rho_lo) / (rho_hi - rho_lo)
    rho0 = min(max(rho0, 1e-3), 1 - 1e-3)
    rho_raw = nn.Parameter(torch.tensor(math.log(rho0 / (1 - rho0)), dtype=f64))
    params = {k: v for k, v in spec.params.items() if k not in spec.channels}
    from epiforecast.models.backend import get_backend

    backend = get_backend(name="torch")
    model = spec.model

    def rho() -> Any:
        return torch.exp(rho_lo + (rho_hi - rho_lo) * torch.sigmoid(rho_raw))

    def evaluate(t: Any) -> tuple[Any, Any, Any]:
        """(log fractions (P, n_comp), state (P, n_states), beta (P, channels)) at days t."""
        out = net((2.0 * t / t_end - 1.0)[:, None])
        logits = out[:, :n_comp] + prior_logit
        logu = torch.empty_like(logits)
        for g in spec.groups:
            logu[:, list(g)] = torch.log_softmax(logits[:, list(g)], dim=-1)
        state = torch.cat([torch.exp(logu), torch.zeros(len(t), n_states - n_comp, dtype=f64)], -1)
        beta = lower + span * torch.sigmoid(out[:, n_comp:] + beta_logit)
        return logu, state, beta

    def flows(state: Any, beta: Any, t: Any) -> Any:
        p: dict[str, Any] = dict(params)
        for k, name in enumerate(spec.channels):
            p[name] = beta[:, k]
        return model.flows(t, state, p, backend=backend)

    def weekly_cases(t_days: Any) -> Any:
        """rho N int_week counter_flow on daily points t_days (7 per week + 1)."""
        _, state, beta = evaluate(t_days)
        f = flows(state, beta, t_days)[:, spec.counter_transition]
        trap = 0.5 * (f[1:] + f[:-1])  # one-day intervals
        return rho() * population * trap.reshape(-1, 7).sum(dim=1)

    days = torch.arange(0.0, t_end + 1.0, 1.0, dtype=f64)
    colloc = torch.arange(0.0, t_end + 0.25, 0.5, dtype=f64).requires_grad_(True)
    obs = torch.as_tensor(observed, dtype=f64)
    mask = torch.isfinite(obs)
    target = torch.log1p(obs[mask].clamp(min=0.0))
    stoich = torch.as_tensor(model.stoichiometry[:n_comp].T.astype(np.float64), dtype=f64)

    def losses() -> tuple[Any, Any]:
        pred = weekly_cases(days)
        data = ((torch.log1p(pred[mask]) - target) ** 2).mean()
        logu, state, beta = evaluate(colloc)
        rhs = flows(state, beta, colloc) @ stoich  # (P, n_comp) d u / dt from the ODE
        dlogu = torch.stack(  # noqa: PD013 (torch, not pandas)
            [
                torch.autograd.grad(logu[:, c].sum(), colloc, create_graph=True)[0]
                for c in range(n_comp)
            ],
            dim=-1,
        )
        phys = ((dlogu - rhs / torch.exp(logu)) ** 2).mean()
        return data, phys

    opt = torch.optim.Adam([*net.parameters(), rho_raw], lr=cfg.lr)
    for _ in range(cfg.steps):
        data, phys = losses()
        loss = data + cfg.physics_weight * phys
        opt.zero_grad()
        loss.backward()
        opt.step()
    data, phys = losses()
    with torch.no_grad():
        _, state_end, beta_end = evaluate(torch.tensor([t_end], dtype=f64))
        fit = torch.log1p(weekly_cases(days)[mask])
        ss_res = float(((fit - target) ** 2).sum())
        ss_tot = float(((target - target.mean()) ** 2).sum())
        future = torch.arange(t_end, t_end + 7.0 * extra_weeks + 1.0, 1.0, dtype=f64)
        extrap = weekly_cases(future).numpy() if extra_weeks > 0 else np.zeros(0)
        r = float(rho())
    return PINNFit(
        state_end=state_end[0].numpy().astype(np.float64),
        beta_end=beta_end[0].numpy().astype(np.float64),
        rho=r,
        extrap_weekly=np.asarray(extrap, dtype=np.float64),
        loss_data=float(data.detach()),
        loss_physics=float(phys.detach()),
        r2_log=1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    )


def rollout(spec: ODESpec, fit: PINNFit, population: float, weeks: int) -> FloatArray:
    """Weekly cases of the ODE run forward `weeks` weeks from the fit's end state with beta
    held at its end value."""
    p = dict(spec.params)
    p.update({n: float(b) for n, b in zip(spec.channels, fit.beta_end, strict=True)})
    sol = solve_ivp(
        spec.model.rhs_numpy(p),
        (0.0, 7.0 * weeks),
        fit.state_end,
        t_eval=7.0 * np.arange(weeks + 1),
        method="LSODA",
        rtol=1e-6,
        atol=1e-12,
    )
    if not sol.success or sol.y.shape[1] != weeks + 1:
        return np.full(weeks, np.nan)
    weekly: FloatArray = np.clip(np.diff(sol.y[spec.counter]), 0.0, None) * fit.rho * population
    return weekly


@dataclass(frozen=True)
class PINNForecaster:
    """Local forecaster for ``pinn`` or ``pinn_extrap`` (``extrapolate``). Both share one fit
    per (location, origin) through a small in-process cache."""

    spec: ODESpec
    settings: PINNConfig
    fit_weeks: int
    data_start: pd.Timestamp
    extrapolate: bool = False
    lag_weeks: int = 0
    min_ok_weeks: int = 8
    min_nonzero_weeks: int = 4

    def _window(
        self, history: pd.DataFrame, cutoff: pd.Timestamp
    ) -> tuple[FloatArray, float, pd.Timestamp, str]:
        """(weekly counts of the fit window, population, last week, reason it is unusable)."""
        end = cutoff - _WEEK * (1 + self.lag_weeks)
        if history.empty:
            return np.zeros(0), float("nan"), end, "no observations"
        start = end - _WEEK * (self.fit_weeks - 1)
        if start < self.data_start:
            return (
                np.zeros(0),
                float("nan"),
                end,
                (f"fit window starts before data.start ({start.date()})"),
            )
        obs = ok_series(history).reindex(pd.date_range(start, end, freq="7D"))
        v = obs.to_numpy(dtype=np.float64).copy()
        ok = np.isfinite(v)
        pop = float(pd.to_numeric(history["population"]).iloc[0])
        if ok.sum() < self.min_ok_weeks:
            return v, pop, end, f"only {int(ok.sum())} usable weeks in the fit window"
        if (v[ok] > 0).sum() < self.min_nonzero_weeks:
            return v, pop, end, "fewer than min_nonzero_weeks positive weeks in the fit window"
        return v, pop, end, ""

    def _both(
        self, obs: FloatArray, pop: float, end: pd.Timestamp, targets: pd.DatetimeIndex
    ) -> tuple[Forecast, Forecast]:
        n = len(targets)
        steps = int((targets[-1] - end) / _WEEK)
        fit = fit_pinn(self.spec, obs, pop, self.settings, steps)
        idx = ((targets - end) / _WEEK).astype(int).to_numpy() - 1
        out = []
        for v in (rollout(self.spec, fit, pop, steps)[idx], fit.extrap_weekly[idx]):
            if np.isfinite(v).all():
                out.append(Forecast(v, f"physics residual {fit.loss_physics:.2g}", fit.r2_log))
            else:
                out.append(Forecast(np.full(n, np.nan), "diverged", fit.r2_log))
        return out[0], out[1]

    def __call__(
        self, history: pd.DataFrame, cutoff: pd.Timestamp, targets: pd.DatetimeIndex
    ) -> Forecast:
        obs, pop, end, note = self._window(history, cutoff)
        if note:
            return Forecast(np.full(len(targets), np.nan), note)
        loc = str(history["location"].iloc[0])
        key = (self.spec.disease, loc, obs.tobytes(), pop, end, tuple(targets), self.settings)
        if key not in _CACHE:
            if len(_CACHE) >= _CACHE_SIZE:
                _CACHE.clear()
            _CACHE[key] = self._both(obs, pop, end, targets)
        roll, extrap = _CACHE[key]
        return extrap if self.extrapolate else roll

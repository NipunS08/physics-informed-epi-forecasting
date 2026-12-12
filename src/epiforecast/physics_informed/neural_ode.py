"""Step 5 main model: a neural ODE whose transmission rate is a network of the inputs.

For one forecast window (a location, the weeks up to its last visible week):

1. an encoder (GRU) reads the window: log1p counts relative to the last value, the covariates
   of the disease (e.g. stringency and vaccination for COVID, temperature and rainfall for
   dengue; standardized with statistics of the training windows), the time of year (if
   ``ode_calendar``), the per-capita level and the anchor level. It returns a latent vector h;
2. h gives the compartment fractions at the start of the last visible week (softmax per group,
   centred on the Step 2 prior state) and, through a second network, beta(t) = NN(h, t, time of
   year of t) for every transmission channel, bounded by the config's beta bounds;
3. the disease's own compartment ODE (``models.builder``, channels of kind ``neural``) runs over
   that week and the forecast weeks with torchdiffeq; all other rates keep their config values;
4. the forecast is the change of weekly incidence (the observation counter's weekly increase)
   relative to the last visible week: offset_k = log(dC_k / dC_0), so the reporting rate rho
   cancels. Like the Step 4 models it predicts log1p changes from the anchor and is trained on
   the L1 loss, global per disease, from scratch at the first origin of every block.

Future covariates are never used: covariates enter only through the encoder (weeks up to the
cutoff); beta over the forecast weeks depends on h, on time since the cutoff and on the calendar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from epiforecast.evaluation.config import NeuralODEConfig
from epiforecast.evaluation.forecasters import FloatArray
from epiforecast.evaluation.learned import (
    _net_regressor,
    _Regressor,
    _torch,
    _Trained,
    train_net,
)
from epiforecast.evaluation.windows import Windows, calendar
from epiforecast.physics_informed.spec import ODESpec

_N_STATIC = 4  # per-capita level, anchor level, sin and cos of the time of year of week 0
_FIXED_GRID = {"rk4", "euler", "midpoint"}


def covariate_stats(z: FloatArray | None) -> tuple[FloatArray, FloatArray]:
    """Mean and standard deviation of every covariate over all weeks of all windows."""
    if z is None or z.shape[-1] == 0:
        return np.zeros(0), np.ones(0)
    flat = z.reshape(-1, z.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    return mean, np.where(std > 1e-9, std, 1.0)


def ode_inputs(w: Windows, mean: FloatArray, std: FloatArray, use_calendar: bool) -> FloatArray:
    """(N, L, F) encoder inputs: per week [relative log value, standardized covariates,
    (time of year)], then the static features repeated on every week."""
    n, length = w.x.shape
    parts = [w.x[:, :, None]]
    if w.z is not None and w.z.shape[-1]:
        parts.append((w.z - mean) / std)
    if use_calendar:
        parts.append(w.context_calendar())
    log_pop = w.log_pop if w.log_pop is not None else np.full(n, np.log(1e7))
    static = np.column_stack(
        [(w.anchor - log_pop + 10.0) / 5.0, w.anchor / 10.0, calendar(w.end_week)]
    )
    parts.append(np.repeat(static[:, None, :], length, axis=1))
    return np.concatenate(parts, axis=-1).astype(np.float64)


def make_ode_net(
    spec: ODESpec,
    n_inputs: int,
    offsets: tuple[int, ...],
    cfg: NeuralODEConfig,
    use_calendar: bool,
) -> Any:
    """The torch module: (N, L, F) inputs -> (N, len(offsets)) predicted log changes."""
    torch = _torch()
    from torchdiffeq import odeint, odeint_adjoint

    nn = torch.nn
    n_seq = n_inputs - _N_STATIC
    hid = cfg.hidden
    n_states = spec.model.n_states
    n_ch = len(spec.channels)
    lower = torch.tensor(spec.beta_lower, dtype=torch.float64)
    width = torch.tensor(spec.beta_upper, dtype=torch.float64) - lower
    init = (np.asarray(spec.beta_init) - spec.beta_lower) / np.asarray(width.numpy())
    init_logit = np.log(np.clip(init, 1e-3, 1 - 1e-3) / (1 - np.clip(init, 1e-3, 1 - 1e-3)))
    horizon_days = 7.0 * (max(offsets) + 1)
    params = {k: v for k, v in spec.params.items() if k not in spec.channels}
    from epiforecast.models.backend import get_backend

    backend = get_backend(name="torch")
    model = spec.model

    class Dynamics(nn.Module):  # type: ignore[misc,name-defined]
        """d/dt of [compartments + counters, h, sin/cos of week 0's time of year]; h and the
        calendar ride along as constant states so the adjoint method sees them."""

        def __init__(self) -> None:
            super().__init__()
            n_in = hid + 1 + (2 if use_calendar else 0)
            self.beta_net = nn.Sequential(nn.Linear(n_in, hid), nn.Tanh(), nn.Linear(hid, n_ch))
            with torch.no_grad():
                self.beta_net[-1].weight.mul_(0.1)
                self.beta_net[-1].bias.copy_(torch.as_tensor(init_logit))

        def beta(self, t: Any, state: Any) -> Any:
            h = state[:, n_states : n_states + hid]
            feats = [h, (t / horizon_days).expand(len(state), 1)]
            if use_calendar:
                s0, c0 = state[:, -2], state[:, -1]
                d = 2 * math.pi * t / 365.25
                cos_d, sin_d = torch.cos(d), torch.sin(d)
                rotated = [s0 * cos_d + c0 * sin_d, c0 * cos_d - s0 * sin_d]  # time of year of t
                feats.append(torch.stack(rotated, dim=-1))
            return lower + width * torch.sigmoid(self.beta_net(torch.cat(feats, dim=-1)))

        def forward(self, t: Any, state: Any) -> Any:
            y = state[:, :n_states].clamp(min=0.0)
            b = self.beta(t, state)
            p: dict[str, Any] = dict(params)
            for k, name in enumerate(spec.channels):
                p[name] = b[:, k]
            dy = model.rhs(t, y, p, backend=backend)
            return torch.cat([dy, torch.zeros_like(state[:, n_states:])], dim=-1)

    class NeuralODE(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(n_seq, hid, batch_first=True)
            self.enc = nn.Sequential(nn.Linear(hid + _N_STATIC, hid), nn.Tanh())
            self.init_head = nn.Linear(hid, spec.n_compartments)
            with torch.no_grad():
                self.init_head.weight.mul_(0.1)
                self.init_head.bias.zero_()
            self.register_buffer("prior_logit", torch.as_tensor(np.log(spec.prior_state)))
            self.dynamics = Dynamics()
            self.register_buffer("t_grid", torch.arange(0.0, horizon_days + 1.0, 7.0))

        def initial(self, x: Any) -> tuple[Any, Any]:
            _, h_n = self.gru(x[..., :n_seq])
            static = x[:, -1, n_seq:]
            h = self.enc(torch.cat([h_n[-1], static], dim=-1))
            logits = self.init_head(h) + self.prior_logit
            parts = torch.zeros(len(x), n_states, dtype=x.dtype)
            for g in spec.groups:
                parts[:, list(g)] = torch.softmax(logits[:, list(g)], dim=-1)
            extra = [h]
            if use_calendar:
                extra.append(static[:, 2:4])
            return torch.cat([parts, *extra], dim=-1), h

        def forward(self, x: Any) -> Any:
            x = x.to(torch.float64)
            state0, _ = self.initial(x)
            kwargs: dict[str, Any] = {"method": cfg.solver}
            if cfg.solver in _FIXED_GRID:
                kwargs["options"] = {"step_size": cfg.step_days}
            else:
                kwargs.update(rtol=1e-6, atol=1e-10)
            if cfg.adjoint:
                sol = odeint_adjoint(
                    self.dynamics,
                    state0,
                    self.t_grid,
                    adjoint_params=tuple(self.dynamics.parameters()),
                    **kwargs,
                )
            else:
                sol = odeint(self.dynamics, state0, self.t_grid, **kwargs)
            weekly = (sol[1:, :, spec.counter] - sol[:-1, :, spec.counter]).clamp(min=1e-30)
            change = torch.log(weekly[1:]) - torch.log(weekly[0:1])  # (weeks after 0, N)
            cols = [k - 1 for k in offsets]
            return change[cols].T

        def beta_path(self, x: Any, days: Any) -> Any:
            """(N, len(days), channels) beta at the given days after week 0 starts (plots)."""
            x = x.to(torch.float64)
            state0, _ = self.initial(x)
            return torch.stack([self.dynamics.beta(d, state0) for d in days], dim=1)

    net = NeuralODE().to(torch.float64)
    return net


@dataclass(frozen=True, kw_only=True)
class NeuralODEModel(_Trained):
    spec: ODESpec
    inputs: tuple[str, ...] = ()
    use_calendar: bool = True

    @property
    def input_covariates(self) -> tuple[str, ...] | None:
        return self.inputs

    def _fit(self, w: Windows) -> _Regressor:
        cfg = self.settings.neural_ode
        torch = _torch()
        torch.manual_seed(self.settings.seed)
        mean, std = covariate_stats(w.z)
        inputs = partial(ode_inputs, mean=mean, std=std, use_calendar=self.use_calendar)
        x = inputs(w)
        net = make_ode_net(self.spec, x.shape[-1], self.offsets, cfg, self.use_calendar)
        net = train_net(net, x, w.y, cfg, self.settings.seed, clip_grad=cfg.clip_grad)
        return _net_regressor(net, inputs)

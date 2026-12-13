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

Step 6 options: a learned vector per location (``location_embedding``) joins the encoder's
static inputs, the only country-specific parameters (the beta network and the ODE stay shared);
``PerLocationNeuralODE`` trains one model per location instead of one for all.

Step 8 ablation ``kind="direct"``: the no-physics control. The same encoder (GRU, static
inputs, location vector) and training; h goes through a two-layer head that outputs the log
changes directly, with no beta, no compartments and no ODE (as the Step 7 control).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.evaluation.config import NeuralODEConfig
from epiforecast.evaluation.forecasters import FloatArray, Forecast
from epiforecast.evaluation.learned import (
    Predictor,
    Request,
    _net_regressor,
    _Regressor,
    _torch,
    _Trained,
    train_net,
)
from epiforecast.evaluation.windows import (
    Windows,
    calendar,
    last_complete_week,
    training_windows,
)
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


def ode_inputs(
    w: Windows,
    mean: FloatArray,
    std: FloatArray,
    use_calendar: bool,
    vocab: dict[str, int] | None = None,
) -> FloatArray:
    """(N, L, F) encoder inputs: per week [relative log value, standardized covariates,
    (time of year)], then the static features repeated on every week. With `vocab` (location
    -> index from 1; unknown locations get 0) the location index is the last static column."""
    n, length = w.x.shape
    parts = [w.x[:, :, None]]
    if w.z is not None and w.z.shape[-1]:
        parts.append((w.z - mean) / std)
    if use_calendar:
        parts.append(w.context_calendar())
    log_pop = w.log_pop if w.log_pop is not None else np.full(n, np.log(1e7))
    cols = [(w.anchor - log_pop + 10.0) / 5.0, w.anchor / 10.0, calendar(w.end_week)]
    if vocab is not None:
        locs = w.location if w.location is not None else np.full(n, "")
        cols.append(np.array([vocab.get(str(c), 0) for c in locs], dtype=np.float64))
    static = np.column_stack(cols)
    parts.append(np.repeat(static[:, None, :], length, axis=1))
    return np.concatenate(parts, axis=-1).astype(np.float64)


def make_ode_net(
    spec: ODESpec,
    n_inputs: int,
    offsets: tuple[int, ...],
    cfg: NeuralODEConfig,
    use_calendar: bool,
    n_locations: int = 0,
    embedding: int = 0,
    kind: str = "ode",
) -> Any:
    """The torch module: (N, L, F) inputs -> (N, len(offsets)) predicted log changes. With
    `embedding` > 0 the last input column is a location index (0 = unknown, 1..n_locations).
    `kind` ``direct``: a plain head instead of beta(t) and the ODE (Step 8 control)."""
    torch = _torch()
    from torchdiffeq import odeint, odeint_adjoint

    nn = torch.nn
    use_emb = embedding > 0
    n_seq = n_inputs - _N_STATIC - (1 if use_emb else 0)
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
                feats.append(torch.stack(rotated, dim=-1))  # noqa: PD013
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
            self.enc = nn.Sequential(nn.Linear(hid + _N_STATIC + embedding, hid), nn.Tanh())
            if use_emb:  # index 0 (a location not seen in training) stays the zero vector
                self.loc_emb = nn.Embedding(n_locations + 1, embedding, padding_idx=0)
                with torch.no_grad():
                    self.loc_emb.weight.mul_(0.1)
            if kind == "direct":
                self.head = nn.Sequential(
                    nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, len(offsets))
                )
                with torch.no_grad():  # starts at "no change", like the ODE's flat start
                    self.head[-1].weight.mul_(0.1)
                    self.head[-1].bias.zero_()
                return
            self.init_head = nn.Linear(hid, spec.n_compartments)
            with torch.no_grad():
                self.init_head.weight.mul_(0.1)
                self.init_head.bias.zero_()
            self.register_buffer("prior_logit", torch.as_tensor(np.log(spec.prior_state)))
            self.dynamics = Dynamics()
            self.register_buffer("t_grid", torch.arange(0.0, horizon_days + 1.0, 7.0))

        def encode(self, x: Any) -> tuple[Any, Any]:
            """(h, static inputs) for a batch of windows."""
            _, h_n = self.gru(x[..., :n_seq])
            static = x[:, -1, n_seq : n_seq + _N_STATIC]
            enc_in = [h_n[-1], static]
            if use_emb:
                enc_in.append(self.loc_emb(x[:, -1, -1].round().long()))
            return self.enc(torch.cat(enc_in, dim=-1)), static

        def initial(self, x: Any) -> tuple[Any, Any]:
            h, static = self.encode(x)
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
            if kind == "direct":
                return self.head(self.encode(x)[0])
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
            return torch.stack([self.dynamics.beta(d, state0) for d in days], dim=1)  # noqa: PD013

    net = NeuralODE().to(torch.float64)
    return net


@dataclass(frozen=True, kw_only=True)
class NeuralODEModel(_Trained):
    spec: ODESpec
    inputs: tuple[str, ...] = ()
    use_calendar: bool = True
    location_embedding: int = 0  # Step 6b: size of the per-location vector (0 = none)
    n_seeds: int = 1  # Step 6d: average the predictions of nets trained from seeds seed..+n-1
    kind: str = "ode"  # Step 8: "direct" = the same network without the ODE (no physics)

    @property
    def input_covariates(self) -> tuple[str, ...] | None:
        return self.inputs

    def fit_net(self, w: Windows, seed: int | None = None) -> tuple[Any, Any]:
        """(trained module, function mapping Windows to its input array). `seed` defaults to
        the settings' seed."""
        cfg = self.settings.neural_ode
        seed = self.settings.seed if seed is None else seed
        torch = _torch()
        torch.manual_seed(seed)
        mean, std = covariate_stats(w.z)
        vocab = None
        if self.location_embedding > 0:
            seen = sorted({str(c) for c in (w.location if w.location is not None else [])})
            vocab = {c: i + 1 for i, c in enumerate(seen)}
        inputs = partial(
            ode_inputs, mean=mean, std=std, use_calendar=self.use_calendar, vocab=vocab
        )
        x = inputs(w)
        net = make_ode_net(
            self.spec,
            x.shape[-1],
            self.offsets,
            cfg,
            self.use_calendar,
            n_locations=len(vocab or {}),
            embedding=self.location_embedding,
            kind=self.kind,
        )
        net = train_net(net, x, w.y, cfg, seed, clip_grad=cfg.clip_grad)
        return net, inputs

    def _fit(self, w: Windows) -> _Regressor:
        if self.n_seeds == 1:
            net, inputs = self.fit_net(w)
            return _net_regressor(net, inputs)
        regs = [
            _net_regressor(*self.fit_net(w, self.settings.seed + k)) for k in range(self.n_seeds)
        ]

        def regress(cw: Windows) -> FloatArray:  # mean predicted log change
            return np.asarray(np.mean([r(cw) for r in regs], axis=0), dtype=np.float64)

        return regress


@dataclass(frozen=True, kw_only=True)
class PerLocationNeuralODE(NeuralODEModel):
    """Step 6b: one neural ODE per location, each trained only on its own location's windows
    (same architecture and training settings as the global model). A location with fewer
    than `min_samples` windows at the training origin gets no forecast in that block."""

    min_samples: int = 4

    def train(self, asof: pd.DataFrame, cutoff: pd.Timestamp) -> Predictor:
        predictors: dict[str, Predictor] = {}
        for loc, g in asof.groupby("location", observed=True, sort=True):
            w = training_windows(
                g,
                last_complete_week(cutoff, self.lag_weeks),
                self.context_weeks,
                self.offsets,
                min_obs=self.settings.min_context_obs,
                covariates=self.input_covariates,
            )
            if len(w) < self.min_samples:
                note = f"only {len(w)} training windows for {loc} before {cutoff.date()}"
                predictors[str(loc)] = self._predictor(None, note)
            else:
                predictors[str(loc)] = self._predictor(self._fit(w))
        return _ByLocation(predictors)


@dataclass(frozen=True)
class _ByLocation:
    predictors: dict[str, Predictor]

    def predict(self, requests: Sequence[Request]) -> list[Forecast]:
        out: list[Forecast | None] = [None] * len(requests)
        by_loc: dict[str, list[int]] = {}
        for i, (hist, _, _) in enumerate(requests):
            by_loc.setdefault(str(hist["location"].iloc[0]) if len(hist) else "", []).append(i)
        for loc, idx in by_loc.items():
            p = self.predictors.get(loc)
            if p is None:
                for i in idx:
                    n = len(requests[i][2])
                    out[i] = Forecast(np.full(n, np.nan), f"no model for {loc or 'location'}")
                continue
            for i, fc in zip(idx, p.predict([requests[i] for i in idx]), strict=True):
                out[i] = fc
        return [f if f is not None else Forecast(np.zeros(0), "") for f in out]

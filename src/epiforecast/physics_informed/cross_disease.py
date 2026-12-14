"""Cross-disease transfer: one neural ODE for several diseases.

The base neural ODE has disease-specific learned parts: its state head has one output per
compartment and its beta network one output per transmission channel, so a net trained on COVID
(SEIRS, one channel) cannot even be run on dengue (host SEIR + mosquito SEI, two channels). The
cross-disease model replaces those parts with outputs that mean the same thing for every
compartmental disease, so that all learned weights are shared and the disease enters only
through its own ODE (from its config, as before):

- transmission: one number g(t) = log(R(t) / R_flat), how much faster or slower transmission is
  than the level at which weekly incidence stays flat (``spec.beta_init``, found per disease by
  bisection). A channel's beta is beta_flat * exp(g / n_channels), so the product of the channel
  multipliers (which scales R for a vector-borne disease) is exp(g) for every disease. g is
  bounded by +-`max_log_multiplier` and beta by the config's bounds;
- state: four role offsets (S, E, I, R) added to the log of the disease's prior state for every
  compartment of that role (the first letter of its name: dengue's Sh and Sv are both S), then a
  softmax per group as before. A disease without an E compartment ignores that offset.

Inputs are the same for every disease: the case window relative to its last value (as before),
weather (temperature, specific humidity, rainfall: physically meaningful for respiratory and
mosquito-borne transmission alike) and optionally the time of year. The absolute level and
per-capita level of the base model are left out because their units differ by disease (reported
cases, lab positives). Optional learned vectors per country (shared across diseases, keyed by ISO
code) and per disease (a disease not trained on gets the zero vector).

`kind: direct` is the no-physics control: the same encoder and training, with a two-layer head
that outputs the log changes directly instead of running an ODE.

Training mixes diseases with equal weight: every gradient step uses a batch of one disease, in
a random order that visits each training disease once per round, so the disease with the most
windows (flu) does not dominate. The data rule is the backtest's: every disease's history is cut
as of the training origin, so no week after the origin is read, whatever the disease.

Few-shot (`few_shot`): the target's history is cut to its last `history_weeks` weeks before every
origin; at every origin the model pretrained on the other diseases is fine-tuned on the windows
that fit in those weeks (or a model is trained on them from scratch, the control).
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.evaluation.config import FewShotConfig, NetTraining
from epiforecast.evaluation.forecasters import FloatArray, Forecast
from epiforecast.evaluation.learned import (
    Predictor,
    Request,
    ZeroShot,
    _torch,
    _Trained,
)
from epiforecast.evaluation.windows import (
    Windows,
    calendar,
    last_complete_week,
    training_windows,
)
from epiforecast.physics_informed.neural_ode import covariate_stats
from epiforecast.physics_informed.spec import ODESpec, _flat_scale

ROLES = ("S", "E", "I", "R")
_N_INDEX = 3  # last input columns: location index, disease-embedding index, ODE index
_FIXED_GRID = {"rk4", "euler", "midpoint"}
_WEEK = pd.Timedelta(days=7)


def compartment_roles(spec: ODESpec) -> FloatArray:
    """(n_compartments, 4) one-hot role of every compartment (S, E, I, R by the first letter
    of its name; other names get no role)."""
    names = spec.model.compartment_names
    out = np.zeros((len(names), len(ROLES)))
    for i, name in enumerate(names):
        letter = name[:1].upper()
        if letter in ROLES:
            out[i, ROLES.index(letter)] = 1.0
    return out


def flat_state(spec: ODESpec) -> tuple[FloatArray, FloatArray]:
    """(compartment fractions, beta per channel) at which weekly incidence stays flat at EVERY
    horizon, not only after 4 weeks: beta (a common factor on the channels' config values) puts
    the dominant growth rate of the infected compartments (roles E and I), linearized at the
    prior's S and R, near zero, and the infected compartments sit on that mode's eigenvector,
    with the prior's total infected mass; beta is then set, as in the base model, so that weekly
    incidence 4 weeks later equals week 0's. Needed because the role offsets are shared:
    dengue's prior (exposed and infectious hosts at the floor) would otherwise start with a
    transient jump of weekly incidence that the shared outputs cannot remove for one disease
    alone."""
    roles = compartment_roles(spec)
    n_comp = spec.n_compartments
    inf = [i for i in range(n_comp) if roles[i, 1] or roles[i, 2]]
    y0 = np.zeros(spec.model.n_states)
    y0[:n_comp] = spec.prior_state
    mass = float(y0[inf].sum())
    y0[inf] = 0.0
    base = np.array([spec.params[c] for c in spec.channels])
    lo, hi = np.array(spec.beta_lower), np.array(spec.beta_upper)

    def linear(m: float) -> tuple[FloatArray, FloatArray]:
        """d(infected)/dt = J x + c near the prior: J and the inflow c (e.g. importation)."""
        p = dict(spec.params)
        p.update(dict(zip(spec.channels, np.clip(base * m, lo, hi), strict=True)))
        f = spec.model.rhs_numpy(p)
        f0 = f(0.0, y0)[inf]
        eps = 1e-7
        out = np.zeros((len(inf), len(inf)))
        for j, idx in enumerate(inf):
            y = y0.copy()
            y[idx] = eps
            out[:, j] = (f(0.0, y)[inf] - f0) / eps
        return out, f0

    def growth(log_m: float) -> float:
        return float(np.max(np.linalg.eigvals(linear(float(np.exp(log_m)))[0]).real))

    a, b = np.log(1e-3), np.log(1e3)
    if growth(a) > 0 or growth(b) < 0:  # no zero-growth beta within reach: keep the base model's
        return spec.prior_state.copy(), np.asarray(spec.beta_init, dtype=np.float64)
    for _ in range(60):
        mid = 0.5 * (a + b)
        a, b = (mid, b) if growth(mid) < 0 else (a, mid)
    m = float(np.exp(0.5 * (a + b)))
    vals, vecs = np.linalg.eig(linear(m)[0])
    v = np.abs(vecs[:, int(np.argmax(vals.real))].real)
    state = spec.prior_state.copy()
    state[inf] = np.maximum(mass * v / v.sum(), 1e-8)
    for g in spec.groups:
        others = [i for i in g if i not in inf]
        share = 1.0 - state[[i for i in g if i in inf]].sum()
        state[others] *= share / state[others].sum()
    # final level as in the base model: no change of weekly incidence after 4 weeks from this state
    # (absorbs slow drifts the linearization leaves out: waning refilling S, importation)
    y = np.zeros(spec.model.n_states)
    y[:n_comp] = state
    params = dict(spec.params)
    params.update(dict(zip(spec.channels, np.clip(base * m, lo, hi), strict=True)))
    scale = _flat_scale(spec.model, params, spec.channels, y, spec.counter)
    return state, np.clip(base * m * scale, lo, hi)


def concat_windows(parts: Sequence[Windows]) -> Windows:
    """One Windows of several (same length and offsets; covariates and populations present)."""
    parts = [p for p in parts if len(p)]
    if not parts:
        raise ValueError("no windows to concatenate")
    z = [p.z for p in parts if p.z is not None]
    pops = [p.log_pop for p in parts if p.log_pop is not None]
    locs = [p.location for p in parts if p.location is not None]
    n = len(parts)
    return Windows(
        x=np.concatenate([p.x for p in parts]),
        anchor=np.concatenate([p.anchor for p in parts]),
        y=np.concatenate([p.y for p in parts]),
        end_week=pd.DatetimeIndex(np.concatenate([p.end_week.to_numpy() for p in parts])),
        offsets=parts[0].offsets,
        z=np.concatenate(z) if len(z) == n else None,
        log_pop=np.concatenate(pops) if len(pops) == n else None,
        location=np.concatenate(locs) if len(locs) == n else None,
    )


@dataclass(frozen=True)
class InputMap:
    """Turns windows of one disease into the network's (N, L, F) input array: per week
    [relative log value, standardized inputs, (time of year)], the static time of year of the
    last week (if `use_calendar`), then the three index columns."""

    mean: FloatArray
    std: FloatArray
    use_calendar: bool
    ode_index: dict[str, int]  # disease -> ODE index (from 1)
    disease_vocab: dict[str, int]  # disease -> embedding index (0 = not trained on)
    location_vocab: dict[str, int]  # location -> embedding index (0 = not trained on)

    def __call__(self, w: Windows, disease: str | Sequence[str] | np.ndarray) -> FloatArray:
        n, length = w.x.shape
        dis = np.full(n, disease, dtype=object) if isinstance(disease, str) else np.asarray(disease)
        parts = [w.x[:, :, None]]
        if w.z is not None and w.z.shape[-1]:
            parts.append((w.z - self.mean) / self.std)
        if self.use_calendar:
            parts.append(w.context_calendar())
        locs = w.location if w.location is not None else np.full(n, "")
        cols = [calendar(w.end_week)] if self.use_calendar else []
        cols.append(
            np.column_stack(
                [
                    [self.location_vocab.get(str(c), 0) for c in locs],
                    [self.disease_vocab.get(str(d), 0) for d in dis],
                    [self.ode_index[str(d)] for d in dis],
                ]
            ).astype(np.float64)
        )
        static = np.column_stack(cols)
        parts.append(np.repeat(static[:, None, :], length, axis=1))
        return np.concatenate(parts, axis=-1).astype(np.float64)


def make_xd_net(
    specs: dict[int, ODESpec],
    n_seq: int,
    offsets: tuple[int, ...],
    hidden: int,
    *,
    kind: str = "ode",
    use_calendar: bool = False,
    solver: str = "rk4",
    step_days: float = 1.0,
    n_locations: int = 0,
    location_embedding: int = 0,
    n_diseases: int = 0,
    disease_embedding: int = 0,
    max_log_multiplier: float = 3.0,
    generation_weeks: dict[int, float] | None = None,
) -> Any:
    """The torch module: (N, L, F) inputs -> (N, len(offsets)) predicted log changes of weekly
    incidence. `specs`: ODE index -> spec of every disease the net may be run on.
    `generation_weeks` (ODE index -> T): the network's output is weekly growth r and the ODE of
    disease k gets g = T_k * r (rigour check); None: the output is g itself (the plain model)."""
    torch = _torch()
    from torchdiffeq import odeint

    from epiforecast.models.backend import get_backend

    nn = torch.nn
    backend = get_backend(name="torch")
    n_static = 2 if use_calendar else 0
    horizon_days = 7.0 * (max(offsets) + 1)
    cols = [k - 1 for k in offsets]
    bound = float(max_log_multiplier)

    class XDNet(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(n_seq, hidden, batch_first=True)
            n_enc = hidden + n_static + location_embedding + disease_embedding
            self.enc = nn.Sequential(nn.Linear(n_enc, hidden), nn.Tanh())
            if location_embedding:
                self.loc_emb = nn.Embedding(n_locations + 1, location_embedding, padding_idx=0)
                with torch.no_grad():
                    self.loc_emb.weight.mul_(0.1)
            if disease_embedding:
                self.dis_emb = nn.Embedding(n_diseases + 1, disease_embedding, padding_idx=0)
                with torch.no_grad():
                    self.dis_emb.weight.mul_(0.1)
            if kind == "direct":
                self.head = nn.Sequential(
                    nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, len(offsets))
                )
                with torch.no_grad():  # starts at "no change", like the ODE's flat start
                    self.head[-1].weight.mul_(0.1)
                    self.head[-1].bias.zero_()
                return
            self.state_head = nn.Linear(hidden, len(ROLES))
            n_in = hidden + 1 + (2 if use_calendar else 0)
            self.beta_net = nn.Sequential(nn.Linear(n_in, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            with torch.no_grad():  # g = 0 at the start: beta at the flat-start level
                self.state_head.weight.mul_(0.1)
                self.state_head.bias.zero_()
                self.beta_net[-1].weight.mul_(0.1)
                self.beta_net[-1].bias.zero_()
            for k, sp in specs.items():
                state, beta = flat_state(sp)
                self.register_buffer(f"prior_{k}", torch.as_tensor(np.log(state)))
                self.register_buffer(f"roles_{k}", torch.as_tensor(compartment_roles(sp)))
                self.register_buffer(f"flat_{k}", torch.as_tensor(beta))
                self.register_buffer(f"lo_{k}", torch.as_tensor(np.asarray(sp.beta_lower)))
                self.register_buffer(f"hi_{k}", torch.as_tensor(np.asarray(sp.beta_upper)))
                if generation_weeks is not None:
                    self.register_buffer(
                        f"gen_{k}", torch.as_tensor(float(generation_weeks[k]), dtype=torch.float64)
                    )
            self.register_buffer("t_grid", torch.arange(0.0, horizon_days + 1.0, 7.0))

        def encode(self, x: Any) -> tuple[Any, Any, Any]:
            n_seq_cols = x.shape[-1] - n_static - _N_INDEX
            _, h_n = self.gru(x[..., :n_seq_cols])
            last = x[:, -1, :]
            static = last[:, n_seq_cols : n_seq_cols + n_static]
            enc_in = [h_n[-1], static]
            if location_embedding:
                enc_in.append(self.loc_emb(last[:, -3].round().long()))
            if disease_embedding:
                enc_in.append(self.dis_emb(last[:, -2].round().long()))
            return self.enc(torch.cat(enc_in, dim=-1)), static, last[:, -1].round().long()

        def log_multiplier(self, t: Any, h: Any, cal: Any, scale: Any = None) -> Any:
            """g(t) = log(R(t) / R_flat) for each row, given the latent h and the calendar of
            week 0 (rotated to day t). `scale`: the disease's generation time (the network's
            output is then weekly growth), or None."""
            feats = [h, (t / horizon_days).expand(len(h), 1)]
            if use_calendar:
                d = 2 * math.pi * t / 365.25
                cos_d, sin_d = torch.cos(d), torch.sin(d)
                s0, c0 = cal[:, 0], cal[:, 1]
                rotated = [s0 * cos_d + c0 * sin_d, c0 * cos_d - s0 * sin_d]
                feats.append(torch.stack(rotated, dim=-1))  # noqa: PD013
            raw = self.beta_net(torch.cat(feats, dim=-1)).squeeze(-1)
            if scale is not None:
                raw = raw * scale
            return bound * torch.tanh(raw / bound)

        def solve(self, k: int, h: Any, static: Any) -> Any:
            sp = specs[k]
            n_states = sp.model.n_states
            roles = getattr(self, f"roles_{k}")
            logits = getattr(self, f"prior_{k}") + self.state_head(h) @ roles.T
            parts = torch.zeros(len(h), n_states, dtype=h.dtype)
            for g in sp.groups:
                parts[:, list(g)] = torch.softmax(logits[:, list(g)], dim=-1)
            cal = static[:, 0:2] if use_calendar else None
            flat, lo, hi = (getattr(self, f"{n}_{k}") for n in ("flat", "lo", "hi"))
            n_ch = len(sp.channels)
            params = {p: v for p, v in sp.params.items() if p not in sp.channels}
            hid = h.shape[-1]
            gen = getattr(self, f"gen_{k}") if generation_weeks is not None else None

            def rhs(t: Any, state: Any) -> Any:
                y = state[:, :n_states].clamp(min=0.0)
                hh = state[:, n_states : n_states + hid]
                g = self.log_multiplier(t, hh, cal, gen)
                b = flat[None, :] * torch.exp(g / n_ch)[:, None]
                b = torch.maximum(torch.minimum(b, hi), lo)
                p: dict[str, Any] = dict(params)
                for c, name in enumerate(sp.channels):
                    p[name] = b[:, c]
                dy = sp.model.rhs(t, y, p, backend=backend)
                return torch.cat([dy, torch.zeros_like(state[:, n_states:])], dim=-1)

            kwargs: dict[str, Any] = {"method": solver}
            if solver in _FIXED_GRID:
                kwargs["options"] = {"step_size": step_days}
            else:
                kwargs.update(rtol=1e-6, atol=1e-10)
            state0 = torch.cat([parts, h], dim=-1)
            sol = odeint(rhs, state0, self.t_grid, **kwargs)
            weekly = (sol[1:, :, sp.counter] - sol[:-1, :, sp.counter]).clamp(min=1e-30)
            change = torch.log(weekly[1:]) - torch.log(weekly[0:1])
            return change[cols].T

        def forward(self, x: Any) -> Any:
            x = x.to(torch.float64)
            h, static, ode = self.encode(x)
            if kind == "direct":
                return self.head(h)
            keys = torch.unique(ode).tolist()
            if len(keys) == 1:
                return self.solve(int(keys[0]), h, static)
            out = torch.zeros(len(x), len(offsets), dtype=h.dtype)
            for k in keys:
                rows = (ode == k).nonzero().squeeze(1)
                out = out.index_copy(0, rows, self.solve(int(k), h[rows], static[rows]))
            return out

        def log_multiplier_path(self, x: Any, days: Any) -> Any:
            """(N, len(days)) g at the given days after week 0 starts (plots)."""
            x = x.to(torch.float64)
            h, static, _ = self.encode(x)
            cal = static[:, 0:2] if use_calendar else None
            return torch.stack([self.log_multiplier(d, h, cal) for d in days], dim=1)  # noqa: PD013

    return XDNet().to(torch.float64)


def train_mixed(
    net: Any,
    x: FloatArray,
    y: FloatArray,
    groups: FloatArray,
    cfg: NetTraining,
    seed: int,
    *,
    clip_grad: float | None = 1.0,
    steps: int | None = None,
    lr: float | None = None,
) -> Any:
    """AdamW on the masked L1 loss, each step on a batch of one group (disease); groups take
    turns in a random order every round, so each gets the same number of steps. `steps`
    defaults to the baselines' rule (epochs over all windows, within min_steps..max_steps)."""
    torch = _torch()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(np.nan_to_num(y, nan=0.0), dtype=torch.float32)
    mt = torch.as_tensor(np.isfinite(y), dtype=torch.float32)
    n = len(xt)
    batch = min(cfg.batch_size, n)
    if steps is None:
        per_epoch = max(1, n // batch)
        steps = int(np.clip(cfg.epochs * per_epoch, cfg.min_steps, cfg.max_steps))
    keys = sorted({int(g) for g in groups})
    members = {g: torch.as_tensor(np.flatnonzero(groups == g)) for g in keys}
    order = {g: torch.randperm(len(members[g]), generator=gen) for g in keys}
    pos = dict.fromkeys(keys, 0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr or cfg.lr, weight_decay=cfg.weight_decay)
    net.train()
    step = 0
    while step < steps:
        for j in torch.randperm(len(keys), generator=gen).tolist():
            g = keys[j]
            ids = members[g]
            b = min(batch, len(ids))
            if pos[g] + b > len(ids):
                order[g] = torch.randperm(len(ids), generator=gen)
                pos[g] = 0
            idx = ids[order[g][pos[g] : pos[g] + b]]
            pos[g] += b
            m = mt[idx]
            loss = (torch.abs(net(xt[idx]) - yt[idx]) * m).sum() / m.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip_grad)
            opt.step()
            step += 1
            if step >= steps:
                break
    net.eval()
    return net


@dataclass(frozen=True)
class _Fitted:
    net: Any
    inputs: InputMap

    def regress(self, w: Windows, disease: str) -> FloatArray:
        torch = _torch()
        with torch.no_grad():
            x = torch.as_tensor(self.inputs(w, disease), dtype=torch.float32)
            return np.asarray(self.net(x).numpy(), dtype=np.float64)


def _mean_regressor(fits: Sequence[_Fitted], disease: str) -> Callable[[Windows], FloatArray]:
    def regress(w: Windows) -> FloatArray:
        return np.asarray(np.mean([f.regress(w, disease) for f in fits], axis=0), np.float64)

    return regress


def truncate_history(
    history: pd.DataFrame, cutoff: pd.Timestamp, weeks: int, lag_weeks: int = 0
) -> pd.DataFrame:
    """Rows of the last `weeks` weeks visible at `cutoff` (the disease "has only been recorded
    for this long")."""
    first = last_complete_week(cutoff, lag_weeks) - _WEEK * (weeks - 1)
    return history[pd.to_datetime(history["week_start"]) >= first]


@dataclass(frozen=True, kw_only=True)
class CrossDiseaseODE(_Trained):
    """A cross-disease model for one target disease. `train_on`: diseases whose as-of windows
    train it; `specs`: the ODE of every disease (the order gives the ODE index)."""

    target: str
    train_on: tuple[str, ...]
    specs: dict[str, ODESpec]
    kind: str = "ode"
    inputs: tuple[str, ...] = ()
    use_calendar: bool = False
    location_embedding: int = 0
    disease_embedding: int = 0
    n_seeds: int = 1
    max_log_multiplier: float = 3.0
    few_shot: FewShotConfig | None = None
    cache_dir: str | None = None
    generation_weeks: dict[str, float] | None = None
    ode_index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.ode_index:
            object.__setattr__(self, "ode_index", {d: i + 1 for i, d in enumerate(self.specs)})

    @property
    def input_covariates(self) -> tuple[str, ...] | None:
        return self.inputs

    # ------------------------------------------------------------ training

    def disease_windows(self, asof: pd.DataFrame, cutoff: pd.Timestamp, disease: str) -> Windows:
        return training_windows(
            asof[asof["disease"].astype(str) == disease],
            last_complete_week(cutoff, self.lag_weeks),
            self.context_weeks,
            self.offsets,
            min_obs=self.settings.min_context_obs,
            covariates=self.inputs,
        )

    def _net(self, n_seq: int, inputs: InputMap) -> Any:
        cfg = self.settings.neural_ode
        return make_xd_net(
            {self.ode_index[d]: sp for d, sp in self.specs.items()},
            n_seq,
            self.offsets,
            cfg.hidden,
            kind=self.kind,
            use_calendar=self.use_calendar,
            solver=cfg.solver,
            step_days=cfg.step_days,
            n_locations=len(inputs.location_vocab),
            location_embedding=self.location_embedding,
            n_diseases=len(inputs.disease_vocab),
            disease_embedding=self.disease_embedding,
            max_log_multiplier=self.max_log_multiplier,
            generation_weeks=(
                None
                if self.generation_weeks is None
                else {self.ode_index[d]: t for d, t in self.generation_weeks.items()}
            ),
        )

    def fit_mixed(self, parts: dict[str, Windows], seed: int) -> _Fitted:
        """Train one net from `seed` on the windows of every disease in `parts`."""
        diseases = [d for d in parts if len(parts[d])]
        w = concat_windows([parts[d] for d in diseases])
        dis = np.concatenate([np.full(len(parts[d]), d, dtype=object) for d in diseases])
        mean, std = covariate_stats(w.z)
        locs = sorted({str(c) for c in (w.location if w.location is not None else [])})
        inputs = InputMap(
            mean,
            std,
            self.use_calendar,
            self.ode_index,
            {d: i + 1 for i, d in enumerate(d for d in self.specs if d in diseases)},
            {c: i + 1 for i, c in enumerate(locs)},
        )
        x = inputs(w, dis)
        n_seq = x.shape[-1] - (2 if self.use_calendar else 0) - _N_INDEX
        torch = _torch()
        torch.manual_seed(seed)
        net = self._net(n_seq, inputs)
        groups = np.array([self.ode_index[str(d)] for d in dis], dtype=np.float64)
        path = self._cache_path(x, w.y, groups, seed)
        if path is not None and path.is_file():
            net.load_state_dict(torch.load(path, weights_only=True))
            net.eval()
            return _Fitted(net, inputs)
        cfg = self.settings.neural_ode
        net = train_mixed(net, x, w.y, groups, cfg, seed, clip_grad=cfg.clip_grad)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            torch.save(net.state_dict(), tmp)
            os.replace(tmp, path)
        return _Fitted(net, inputs)

    def _cache_path(
        self, x: FloatArray, y: FloatArray, groups: FloatArray, seed: int
    ) -> Path | None:
        if self.cache_dir is None:
            return None
        h = hashlib.sha256()
        for a in (x, np.nan_to_num(y, nan=-999.0), groups):
            h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        settings: tuple[Any, ...] = (
            self.kind,
            self.use_calendar,
            self.location_embedding,
            self.disease_embedding,
            self.max_log_multiplier,
            self.offsets,
            tuple(self.specs),
            self.settings.neural_ode.model_dump_json(),
            seed,
        )
        if self.generation_weeks is not None:  # plain cross-disease cache keys unchanged
            settings = (*settings, tuple(sorted(self.generation_weeks.items())))
        h.update(repr(settings).encode())
        return Path(self.cache_dir) / f"{h.hexdigest()[:32]}.pt"

    def train(self, asof: pd.DataFrame, cutoff: pd.Timestamp) -> Predictor:
        seeds = [self.settings.seed + k for k in range(self.n_seeds)]
        pretrained: list[_Fitted] | None = None
        if self.few_shot is None or self.target not in self.train_on:
            parts = {d: self.disease_windows(asof, cutoff, d) for d in self.train_on}
            n = sum(len(p) for p in parts.values())
            if n < self.settings.min_train_samples:
                note = f"only {n} training windows before {pd.Timestamp(cutoff).date()}"
                return self._predictor(None, note)
            pretrained = [self.fit_mixed(parts, s) for s in seeds]
        if self.few_shot is None:
            assert pretrained is not None
            return self._predictor(_mean_regressor(pretrained, self.target))
        return _FewShotPredictor(self, pretrained, seeds)

    # ------------------------------------------------------------ few-shot

    def adapt(
        self, pretrained: list[_Fitted] | None, w: Windows, seeds: Sequence[int]
    ) -> tuple[list[_Fitted] | None, str]:
        """Models for one origin from the short-history windows `w` of the target."""
        fs = self.few_shot
        assert fs is not None
        enough = len(w) >= fs.min_windows
        if pretrained is None:  # scratch: only the short history
            if not enough:
                return None, f"only {len(w)} windows in the last {fs.history_weeks} weeks"
            return [self.fit_mixed({self.target: w}, s) for s in seeds], ""
        if fs.finetune_steps == 0 or not enough:  # too little data to fine-tune: as it is
            return pretrained, ""
        cfg = self.settings.neural_ode
        out = []
        for f, s in zip(pretrained, seeds, strict=True):
            net = copy.deepcopy(f.net)
            x = f.inputs(w, self.target)
            groups = np.full(len(w), float(self.ode_index[self.target]))
            net = train_mixed(
                net,
                x,
                w.y,
                groups,
                cfg,
                s,
                clip_grad=cfg.clip_grad,
                steps=fs.finetune_steps,
                lr=fs.finetune_lr,
            )
            out.append(_Fitted(net, f.inputs))
        return out, ""


@dataclass
class _FewShotPredictor:
    model: CrossDiseaseODE
    pretrained: list[_Fitted] | None
    seeds: list[int]

    def predict(self, requests: Sequence[Request]) -> list[Forecast]:
        m = self.model
        fs = m.few_shot
        assert fs is not None
        out: list[Forecast | None] = [None] * len(requests)
        by_cutoff: dict[pd.Timestamp, list[int]] = {}
        for i, (_, cutoff, _) in enumerate(requests):
            by_cutoff.setdefault(pd.Timestamp(cutoff), []).append(i)
        for cutoff, idx in by_cutoff.items():
            short = [
                (truncate_history(requests[i][0], cutoff, fs.history_weeks, m.lag_weeks), i)
                for i in idx
            ]
            frames = [h for h, _ in short if len(h)]
            asof = pd.concat(frames) if frames else requests[idx[0]][0].iloc[0:0]
            w = m.disease_windows(asof, cutoff, m.target)
            fits, note = m.adapt(self.pretrained, w, self.seeds)
            regressor = None if fits is None else _mean_regressor(fits, m.target)
            pred = m._predictor(regressor, note)
            fcs = pred.predict([(h, cutoff, requests[i][2]) for h, i in short])
            for (_, i), fc in zip(short, fcs, strict=True):
                out[i] = fc
        return [f if f is not None else Forecast(np.zeros(0), "") for f in out]


@dataclass
class TruncatedZeroShot:
    """A zero-shot foundation model that sees only the last `weeks` weeks of each history."""

    inner: ZeroShot
    weeks: int
    lag_weeks: int = 0

    def train(self, asof: pd.DataFrame, cutoff: pd.Timestamp) -> Predictor:
        return self

    def predict(self, requests: Sequence[Request]) -> list[Forecast]:
        short = [(truncate_history(h, c, self.weeks, self.lag_weeks), c, t) for h, c, t in requests]
        return self.inner.predict(short)

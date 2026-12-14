"""Learned baselines that see every location of a disease at once.

- Trained here: ``lightgbm`` (one direct model per horizon on lagged log values), ``lstm`` and
  ``patchtst`` (small torch networks with a direct multi-horizon head). Each is trained from
  scratch on the as-of panel at the first origin of a block (``train``), then forecasts every
  origin of the block from that origin's own as-of window (``predict``).
- Zero-shot: ``chronos`` (Chronos-3) and ``timesfm`` (TimesFM 2.5), pretrained foundation models
  that only read each as-of series; nothing is trained or tuned on our data.

The libraries (lightgbm, torch, chronos-forecasting, timesfm) come with the ``baselines`` extra
and are imported lazily, so the rest of the package works without them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from epiforecast.evaluation.config import (
    LightGBMConfig,
    LSTMConfig,
    NetTraining,
    PatchTSTConfig,
    TrainedConfig,
    ZeroShotConfig,
)
from epiforecast.evaluation.forecasters import FloatArray, Forecast
from epiforecast.evaluation.windows import (
    Context,
    Windows,
    forecast_context,
    last_complete_week,
    raw_context,
    stack_contexts,
    training_windows,
)

_WEEK = pd.Timedelta(days=7)

Request = tuple[pd.DataFrame, pd.Timestamp, pd.DatetimeIndex]  # (as-of history, cutoff, targets)


class Predictor(Protocol):
    def predict(self, requests: Sequence[Request]) -> list[Forecast]: ...


class GlobalModel(Protocol):
    def train(self, asof: pd.DataFrame, cutoff: pd.Timestamp) -> Predictor: ...


def _nan(n: int, note: str) -> Forecast:
    return Forecast(np.full(n, np.nan), note)


# ---------------------------------------------------------------- trained models


# Maps windows to predicted log1p offsets from the anchor, shape (N, H).
_Regressor = Callable[[Windows], FloatArray]


@dataclass
class _WindowPredictor:
    regressor: _Regressor | None
    length: int
    lag_weeks: int
    max_staleness_weeks: int
    min_obs: int
    note: str = ""
    covariates: tuple[str, ...] | None = None  # neural ODE: also build covariate windows

    def predict(self, requests: Sequence[Request]) -> list[Forecast]:
        out: list[Forecast | None] = [None] * len(requests)
        usable: list[tuple[int, Context]] = []
        for i, (hist, cutoff, targets) in enumerate(requests):
            if self.regressor is None:
                out[i] = _nan(len(targets), self.note)
                continue
            c = forecast_context(
                hist,
                cutoff,
                targets,
                self.length,
                lag_weeks=self.lag_weeks,
                max_staleness_weeks=self.max_staleness_weeks,
                min_obs=self.min_obs,
                covariates=self.covariates,
            )
            if c.note:
                out[i] = _nan(len(targets), c.note)
            else:
                usable.append((i, c))
        # contexts share offsets only if every request has the same horizons; group by them
        groups: dict[tuple[int, ...], list[tuple[int, Context]]] = {}
        for i, c in usable:
            groups.setdefault(c.offsets, []).append((i, c))
        for items in groups.values():
            w = stack_contexts([c for _, c in items], self.length)
            assert self.regressor is not None
            pred = self.regressor(w)
            point = np.expm1(w.anchor[:, None] + pred).clip(min=0.0)
            for row, (i, _) in enumerate(items):
                out[i] = Forecast(point[row].astype(np.float64))
        return [f if f is not None else _nan(0, "") for f in out]


@dataclass(frozen=True)
class _Trained:
    """Common part of the trained models: build training windows from the as-of panel."""

    context_weeks: int
    horizons: int
    settings: TrainedConfig
    lag_weeks: int = 0
    max_staleness_weeks: int = 4

    @property
    def offsets(self) -> tuple[int, ...]:
        return tuple(range(1 + self.lag_weeks, 1 + self.lag_weeks + self.horizons))

    @property
    def input_covariates(self) -> tuple[str, ...] | None:
        """Covariate columns the windows carry (None: target only, as for the learned baselines)."""
        return None

    def _predictor(self, regressor: _Regressor | None, note: str = "") -> _WindowPredictor:
        return _WindowPredictor(
            regressor,
            self.context_weeks,
            self.lag_weeks,
            self.max_staleness_weeks,
            self.settings.min_context_obs,
            note,
            self.input_covariates,
        )

    def _windows(self, asof: pd.DataFrame, cutoff: pd.Timestamp) -> Windows | str:
        w = training_windows(
            asof,
            last_complete_week(cutoff, self.lag_weeks),
            self.context_weeks,
            self.offsets,
            min_obs=self.settings.min_context_obs,
            covariates=self.input_covariates,
        )
        if len(w) < self.settings.min_train_samples:
            return f"only {len(w)} training windows before {pd.Timestamp(cutoff).date()}"
        return w

    def train(self, asof: pd.DataFrame, cutoff: pd.Timestamp) -> Predictor:
        w = self._windows(asof, cutoff)
        if isinstance(w, str):
            return self._predictor(None, w)
        return self._predictor(self._fit(w))

    def _fit(self, w: Windows) -> _Regressor:
        raise NotImplementedError


def _lgb_features(w: Windows, k: int) -> FloatArray:
    """Lagged values (relative to the anchor), the anchor level, and the time of year of the
    target week at horizon column `k`."""
    return np.column_stack([w.x, w.anchor, w.target_calendar()[:, k, :]])


def import_lightgbm() -> Any:
    try:
        import lightgbm
    except OSError as exc:  # pragma: no cover - depends on the machine
        if sys.platform == "darwin" and "libomp" in str(exc):
            raise RuntimeError(
                "lightgbm needs libomp on macOS. Run the backtest through `make baselines`, "
                "which points the loader at the copy that ships with torch, or install libomp."
            ) from exc
        raise
    return lightgbm


@dataclass(frozen=True)
class LightGBMModel(_Trained):
    def _fit(self, w: Windows) -> _Regressor:
        lgb = import_lightgbm()
        cfg: LightGBMConfig = self.settings.lightgbm
        params = {
            "objective": "l1",
            "learning_rate": cfg.learning_rate,
            "num_leaves": cfg.num_leaves,
            "min_data_in_leaf": cfg.min_child_samples,
            "bagging_fraction": cfg.subsample,
            "bagging_freq": 1,
            "feature_fraction": cfg.colsample_bytree,
            "seed": self.settings.seed,
            "num_threads": 1,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
        boosters: list[Any] = []
        for k in range(w.y.shape[1]):
            keep = np.isfinite(w.y[:, k])
            if keep.sum() < 2:
                boosters.append(None)
                continue
            data = lgb.Dataset(_lgb_features(w, k)[keep], w.y[keep, k])
            boosters.append(lgb.train(params, data, num_boost_round=cfg.n_estimators))

        def regress(cw: Windows) -> FloatArray:
            out = np.full((len(cw), len(boosters)), np.nan)
            for k, m in enumerate(boosters):
                if m is not None:
                    out[:, k] = m.predict(_lgb_features(cw, k))
            return out

        return regress


# ---------------------------------------------------------------- torch networks


def _torch() -> Any:
    import torch

    torch.set_num_threads(1)
    return torch


def _lstm_inputs(w: Windows) -> FloatArray:
    """(N, L, 3): value relative to the anchor and the time of year of every week."""
    return np.concatenate([w.x[:, :, None], w.context_calendar()], axis=-1)


def _make_lstm(cfg: LSTMConfig, horizons: int) -> Any:
    torch = _torch()
    nn = torch.nn

    class LSTMNet(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                3,
                cfg.hidden,
                num_layers=cfg.layers,
                batch_first=True,
                dropout=cfg.dropout if cfg.layers > 1 else 0.0,
            )
            self.head = nn.Linear(cfg.hidden, horizons)

        def forward(self, x: Any) -> Any:
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    return LSTMNet()


def _make_patchtst(cfg: PatchTSTConfig, length: int, horizons: int) -> Any:
    """PatchTST (Nie et al. 2023) for one channel: split the window into overlapping patches,
    embed each, run a Transformer encoder over the patch tokens, flatten into a linear head.
    The input is already centred on the anchor, which plays the role of RevIN."""
    torch = _torch()
    nn = torch.nn
    n_patches = (length - cfg.patch_len) // cfg.stride + 1

    class PatchTST(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Linear(cfg.patch_len, cfg.d_model)
            self.pos = nn.Parameter(torch.zeros(1, n_patches, cfg.d_model))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(
                cfg.d_model,
                cfg.heads,
                dim_feedforward=cfg.ff,
                dropout=cfg.dropout,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
            self.drop = nn.Dropout(cfg.dropout)
            self.head = nn.Linear(n_patches * cfg.d_model, horizons)

        def forward(self, x: Any) -> Any:
            patches = x.unfold(1, cfg.patch_len, cfg.stride)  # (N, P, patch_len)
            z = self.encoder(self.drop(self.embed(patches) + self.pos))
            return self.head(z.flatten(1))

    return PatchTST()


def train_net(
    net: Any,
    x: FloatArray,
    y: FloatArray,
    cfg: NetTraining,
    seed: int,
    clip_grad: float | None = None,
) -> Any:
    """AdamW on the L1 loss over observed targets (NaN targets are masked). `clip_grad`:
    optional max gradient norm (used by the neural ODE)."""
    torch = _torch()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    xt = torch.as_tensor(x, dtype=torch.float32)
    yt = torch.as_tensor(np.nan_to_num(y, nan=0.0), dtype=torch.float32)
    mt = torch.as_tensor(np.isfinite(y), dtype=torch.float32)
    n = len(xt)
    batch = min(cfg.batch_size, n)
    per_epoch = max(1, n // batch)
    steps = int(np.clip(cfg.epochs * per_epoch, cfg.min_steps, cfg.max_steps))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    net.train()
    step = 0
    while step < steps:
        order = torch.randperm(n, generator=gen)
        for i in range(per_epoch):
            idx = order[i * batch : (i + 1) * batch]
            pred = net(xt[idx])
            m = mt[idx]
            loss = (torch.abs(pred - yt[idx]) * m).sum() / m.sum().clamp(min=1.0)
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


def _net_regressor(net: Any, inputs: Any) -> _Regressor:
    torch = _torch()

    def regress(w: Windows) -> FloatArray:
        with torch.no_grad():
            x = torch.as_tensor(inputs(w), dtype=torch.float32)
            return np.asarray(net(x).numpy(), dtype=np.float64)

    return regress


@dataclass(frozen=True)
class LSTMModel(_Trained):
    def _fit(self, w: Windows) -> _Regressor:
        cfg = self.settings.lstm
        _torch().manual_seed(self.settings.seed)
        net = train_net(
            _make_lstm(cfg, len(self.offsets)), _lstm_inputs(w), w.y, cfg, self.settings.seed
        )
        return _net_regressor(net, _lstm_inputs)


@dataclass(frozen=True)
class PatchTSTModel(_Trained):
    def _fit(self, w: Windows) -> _Regressor:
        cfg = self.settings.patchtst
        _torch().manual_seed(self.settings.seed)
        net = _make_patchtst(cfg, self.context_weeks, len(self.offsets))
        net = train_net(net, w.x, w.y, cfg, self.settings.seed)
        return _net_regressor(net, lambda cw: cw.x)


# ---------------------------------------------------------------- zero-shot models

_LOADED: dict[tuple[str, str], Any] = {}  # one copy of each checkpoint per worker process


class SeriesForecaster(Protocol):
    """Median forecast of `steps` weeks after the end of each context (raw counts)."""

    def __call__(self, contexts: list[FloatArray], steps: int) -> FloatArray: ...


def chronos_backend(checkpoint: str, batch_size: int) -> SeriesForecaster:
    key = ("chronos", checkpoint)
    if key not in _LOADED:
        _torch()
        from chronos import BaseChronosPipeline

        _LOADED[key] = BaseChronosPipeline.from_pretrained(checkpoint, device_map="cpu")
    pipe = _LOADED[key]

    def run(contexts: list[FloatArray], steps: int) -> FloatArray:
        # cross_learning=False: each series is forecast on its own. With it on, a batch would
        # mix series of different origins and a forecast could read a later origin's data.
        _, median = pipe.predict_quantiles(
            [c.astype(np.float32) for c in contexts],
            prediction_length=steps,
            quantile_levels=[0.5],
            batch_size=batch_size,
            cross_learning=False,
        )
        return np.stack([np.asarray(m, dtype=np.float64).reshape(-1)[:steps] for m in median])

    return run


def timesfm_backend(checkpoint: str, batch_size: int, max_context: int) -> SeriesForecaster:
    key = ("timesfm", checkpoint)
    if key not in _LOADED:
        _torch()
        import timesfm

        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(checkpoint)
        model.compile(
            timesfm.ForecastConfig(
                max_context=int(np.ceil(max_context / 32) * 32),
                max_horizon=128,
                normalize_inputs=True,
                per_core_batch_size=batch_size,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        _LOADED[key] = model
    model = _LOADED[key]

    def run(contexts: list[FloatArray], steps: int) -> FloatArray:
        _, quantiles = model.forecast(horizon=steps, inputs=[c.copy() for c in contexts])
        return np.asarray(quantiles[:, :steps, 5], dtype=np.float64)  # column 5 = median

    return run


@dataclass
class ZeroShot:
    """Median forecast of a pretrained model from each location's as-of counts (the last
    `context_weeks` up to the last observed week). Same staleness rule as ``Naive``."""

    name: str
    settings: ZeroShotConfig
    lag_weeks: int = 0
    max_staleness_weeks: int = 4
    backend: SeriesForecaster | None = None  # injected in tests; loaded lazily otherwise

    def train(self, asof: pd.DataFrame, cutoff: pd.Timestamp) -> Predictor:
        return self  # zero-shot: nothing to train

    def _backend(self) -> SeriesForecaster:
        if self.backend is None:
            s = self.settings
            if self.name == "chronos":
                self.backend = chronos_backend(s.chronos_checkpoint, s.batch_size)
            elif self.name == "timesfm":
                self.backend = timesfm_backend(s.timesfm_checkpoint, s.batch_size, s.context_weeks)
            else:
                raise KeyError(f"unknown zero-shot model '{self.name}'")
        return self.backend

    def predict(self, requests: Sequence[Request]) -> list[Forecast]:
        out: list[Forecast | None] = [None] * len(requests)
        jobs: list[tuple[int, FloatArray, FloatArray]] = []  # (request, context, step index)
        for i, (hist, cutoff, targets) in enumerate(requests):
            ctx, last_obs = raw_context(
                hist, cutoff, lag_weeks=self.lag_weeks, max_weeks=self.settings.context_weeks
            )
            last_week = last_complete_week(cutoff, self.lag_weeks)
            if len(ctx) == 0:
                out[i] = _nan(len(targets), "no observations")
                continue
            if last_obs < last_week - _WEEK * (self.max_staleness_weeks - 1):
                out[i] = _nan(len(targets), f"last observation {last_obs.date()} is stale")
                continue
            if np.isfinite(ctx).sum() < 3:
                out[i] = _nan(len(targets), "fewer than 3 observations")
                continue
            steps = ((targets - last_obs) / _WEEK).astype(int).to_numpy()
            jobs.append((i, ctx, steps))
        if jobs:
            n_steps = int(max(int(np.max(s)) for _, _, s in jobs))
            pred = self._backend()([c for _, c, _ in jobs], n_steps)
            for row, (i, _, steps) in enumerate(jobs):
                out[i] = Forecast(np.clip(pred[row, steps - 1], 0.0, None).astype(np.float64))
        return [f if f is not None else _nan(0, "") for f in out]

"""Backtest settings: `configs/backtest.yaml` as validated pydantic models."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import Field, ValidationError, model_validator

from epiforecast import paths
from epiforecast.config.loader import ConfigError, _format_validation_error, _read_yaml
from epiforecast.config.schema import _Strict

# one location at a time (pinn, pinn_extrap: PINN reference, one fit per location and origin)
LOCAL_MODELS: tuple[str, ...] = ("naive", "seasonal_naive", "physics", "pinn", "pinn_extrap")
# trained on all locations (neural_ode: main model)
TRAINED_MODELS: tuple[str, ...] = ("lightgbm", "lstm", "patchtst", "neural_ode")
ZERO_SHOT_MODELS: tuple[str, ...] = ("chronos", "timesfm")  # pretrained, never trained here
MODELS: tuple[str, ...] = LOCAL_MODELS + TRAINED_MODELS + ZERO_SHOT_MODELS
# Tuning: variants of the neural ODE (per disease, ``ode_variants``) are named neural_ode_<x>;
# ensembles (``ensembles``) are combinations of saved forecasts, named ens_<x>.
VARIANT_PREFIX = "neural_ode_"
ENSEMBLE_PREFIX = "ens_"
# Cross-disease transfer: models (``cross_disease.models``) are named xd_<x>
CROSS_PREFIX = "xd_"
# Ablations: ablation variants (``ablation``), expanded into each disease's ode_variants
ABLATION_PREFIX = "neural_ode_ab_"


class OriginGrid(_Strict):
    """Forecast origins (Monday cutoffs) from `start` to `end`, every `step` weeks."""

    start: date
    end: date
    step: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _check(self) -> OriginGrid:
        if self.start.weekday() != 0:
            raise ValueError(f"origins.start must be a Monday (got {self.start})")
        if self.end < self.start:
            raise ValueError("origins.end must not be before origins.start")
        return self

    def cutoffs(self) -> list[pd.Timestamp]:
        return list(pd.date_range(self.start, self.end, freq=f"{7 * self.step}D"))


class IntervalConfig(_Strict):
    levels: list[float] = Field(default_factory=lambda: [0.5, 0.95], min_length=1)
    calibration_weeks: int = Field(default=104, ge=4)
    min_errors: int = Field(default=20, ge=2)

    @model_validator(mode="after")
    def _check(self) -> IntervalConfig:
        if any(not 0 < lv < 1 for lv in self.levels):
            raise ValueError(f"interval levels must be in (0, 1): {self.levels}")
        if len(set(self.levels)) != len(self.levels):
            raise ValueError(f"duplicate interval levels {self.levels}")
        return self


class PhaseConfig(_Strict):
    smooth_weeks: int = Field(default=3, ge=1)
    reference_weeks: int = Field(default=53, ge=3)
    low_level: float = Field(default=0.1, ge=0, lt=1)
    peak_level: float = Field(default=0.3, ge=0, le=1)
    peak_halfwidth: int = Field(default=1, ge=0)


class LightGBMConfig(_Strict):
    """One direct LightGBM model per horizon (learned baselines)."""

    n_estimators: int = Field(default=300, ge=1)
    learning_rate: float = Field(default=0.05, gt=0)
    num_leaves: int = Field(default=15, ge=2)
    min_child_samples: int = Field(default=20, ge=1)
    subsample: float = Field(default=0.8, gt=0, le=1)
    colsample_bytree: float = Field(default=0.8, gt=0, le=1)


class NetTraining(_Strict):
    """Training loop shared by the LSTM and PatchTST baselines: AdamW on the L1 loss, a fixed
    number of epochs bounded by `min_steps` and `max_steps` gradient steps (no early stopping,
    so no validation split is carved out of the as-of data)."""

    epochs: int = Field(default=40, ge=1)
    batch_size: int = Field(default=64, ge=1)
    lr: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    min_steps: int = Field(default=200, ge=1)
    max_steps: int = Field(default=3000, ge=1)


class LSTMConfig(NetTraining):
    hidden: int = Field(default=64, ge=1)
    layers: int = Field(default=1, ge=1)
    dropout: float = Field(default=0.0, ge=0, lt=1)


class PatchTSTConfig(NetTraining):
    patch_len: int = Field(default=8, ge=1)
    stride: int = Field(default=4, ge=1)
    d_model: int = Field(default=64, ge=4)
    heads: int = Field(default=4, ge=1)
    layers: int = Field(default=2, ge=1)
    ff: int = Field(default=128, ge=4)
    dropout: float = Field(default=0.1, ge=0, lt=1)


class NeuralODEConfig(NetTraining):
    """Main model: the disease's compartment ODE with beta(t) = NN(inputs), trained
    end to end through the ODE solver (torchdiffeq). The training loop is the learned baselines'."""

    hidden: int = Field(default=32, ge=2)
    solver: Literal["rk4", "euler", "midpoint", "dopri5"] = "rk4"
    step_days: float = Field(default=1.0, gt=0)  # fixed-grid solvers
    adjoint: bool = False  # backpropagate with the adjoint method instead of through the solver
    clip_grad: float | None = Field(default=1.0, gt=0)


class PINNConfig(_Strict):
    """PINN reference: a physics-informed network fitted per location and origin on the
    last `fit_weeks` (per disease). u(t) = NN(t) gives the compartments and beta(t); the loss is
    the data misfit plus `physics_weight` times the ODE residual at daily collocation points."""

    hidden: int = Field(default=32, ge=2)
    layers: int = Field(default=2, ge=1)
    steps: int = Field(default=1500, ge=1)
    lr: float = Field(default=3e-3, gt=0)
    physics_weight: float = Field(default=1.0, ge=0)
    seed: int = 0


class ODEVariant(_Strict):
    """Tuning: a neural ODE that differs from the disease's ``neural_ode`` in the fields set
    here (None = as ``neural_ode``). Used for the input, global-vs-local and tuning
    comparisons; every variant is scored through the same backtest."""

    inputs: list[str] | None = None  # covariate columns (None = the disease's ode_inputs)
    calendar: bool | None = None  # None = the disease's ode_calendar
    # one model per location (trained on that location's windows only) instead of one
    # model for all locations; at least `per_location_min_samples` windows per location
    per_location: bool = False
    per_location_min_samples: int = Field(default=4, ge=1)
    # a learned vector per location (size; 0 = none) added to the encoder's static inputs
    location_embedding: int = Field(default=0, ge=0)
    context_weeks: int | None = Field(default=None, ge=4)
    hidden: int | None = Field(default=None, ge=2)
    lr: float | None = Field(default=None, gt=0)
    epochs: int | None = Field(default=None, ge=1)
    weight_decay: float | None = Field(default=None, ge=0)
    seed: int | None = None
    # average the predicted log changes of nets trained from seeds seed, seed+1, ...
    n_seeds: int = Field(default=1, ge=1)
    # Ablations: ``direct`` is the no-physics control: the same encoder and training, with a
    # two-layer head that outputs the log changes instead of beta(t) and the ODE
    kind: Literal["ode", "direct"] = "ode"
    # Ablations: train on (and forecast) only these countries (None = all the disease's countries)
    train_countries: list[str] | None = None

    def training(self, base: NeuralODEConfig) -> NeuralODEConfig:
        update = {
            k: getattr(self, k)
            for k in ("hidden", "lr", "epochs", "weight_decay")
            if getattr(self, k) is not None
        }
        return base.model_copy(update=update)


class FewShotConfig(_Strict):
    """Cross-disease: the target disease's history is cut to its last `history_weeks` weeks before
    every origin, for training and for the forecast context ("the disease has only been
    recorded for this long"). A cross-disease model then adapts at every origin: ``train:
    others`` fine-tunes the model pretrained on the other diseases for `finetune_steps` steps
    (0 = use it as it is), ``train: self`` trains from scratch on the short history only."""

    history_weeks: int = Field(ge=4)
    finetune_steps: int = Field(default=100, ge=0)
    finetune_lr: float = Field(default=3e-4, gt=0)
    min_windows: int = Field(default=4, ge=1)  # fewer -> no fine-tuning (others) / no forecast


class CrossDiseaseModel(_Strict):
    """Cross-disease: one neural ODE for several diseases (or a control). `train`: which diseases'
    as-of histories it learns from: ``self`` (the target only), ``others`` (every other disease; the
    target is never seen), ``all``. `kind`: ``ode`` (the shared physics model), ``direct`` (same
    encoder, a plain head instead of the ODE: the no-physics control), or ``chronos`` / ``timesfm``
    (zero-shot foundation model, used with `few_shot` as the short-history reference). None fields
    take the ``cross_disease`` defaults."""

    kind: Literal["ode", "direct", "chronos", "timesfm"] = "ode"
    train: Literal["self", "others", "all"] = "self"
    diseases: list[str] | None = None  # target diseases it runs for (None = every disease)
    inputs: list[str] | None = None
    calendar: bool | None = None
    context_weeks: int | None = Field(default=None, ge=4)
    location_embedding: int = Field(default=0, ge=0)
    disease_embedding: int = Field(default=0, ge=0)
    n_seeds: int | None = Field(default=None, ge=1)
    seed: int | None = None
    few_shot: FewShotConfig | None = None
    # generation-time check: the network outputs weekly growth r and each disease's ODE gets
    # log(R / R_flat) = T_d * r, T_d its generation time (physics_informed/generation.py) from
    # its own compartment model (``model``) or published values (``literature``); None: plain output
    generation_time: Literal["model", "literature"] | None = None

    @model_validator(mode="after")
    def _check(self) -> CrossDiseaseModel:
        if self.few_shot is not None and self.train == "all":
            raise ValueError("few_shot needs train: self (scratch) or others (fine-tuning)")
        if self.kind in ("chronos", "timesfm") and self.few_shot is None:
            raise ValueError(f"kind {self.kind} is only a few-shot reference (set few_shot)")
        if self.generation_time is not None and self.kind != "ode":
            raise ValueError("generation_time scales the ODE's transmission: kind must be ode")
        return self


class AblationVariant(_Strict):
    """Ablations: one ablation, as a change to the base variant (`set`, the same for every
    disease) plus per-disease changes (`per_disease`, applied after `set`). `seeds`: ``main``
    or ``minor`` (how many seeds, from ``AblationConfig.seeds``). `diseases`: where it runs
    (None = every disease)."""

    seeds: Literal["main", "minor"] = "main"
    diseases: list[str] | None = None
    set: dict[str, Any] = Field(default_factory=dict)
    per_disease: dict[str, dict[str, Any]] = Field(default_factory=dict)


class AblationConfig(_Strict):
    """Ablations of the tuned model. Every ablation is expanded, for each disease it
    runs for, into single-seed neural ODE variants named ``neural_ode_ab_<name>_s<k>``
    (k = 0..seeds-1): the disease's `base` variant with ``n_seeds: 1``, ``seed: k`` and the
    ablation's changes. ``full`` (no changes) is the reference every ablation is compared with."""

    base: str = "neural_ode_tuned"
    seeds: dict[Literal["main", "minor"], int] = Field(
        default_factory=lambda: {"main": 5, "minor": 3}  # type: ignore[arg-type]
    )
    variants: dict[str, AblationVariant] = Field(default_factory=dict)

    def names(self, variant: str) -> list[str]:
        v = self.variants[variant]
        return [f"{ABLATION_PREFIX}{variant}_s{k}" for k in range(self.seeds[v.seeds])]


class CrossDiseaseConfig(_Strict):
    """Defaults shared by every cross-disease model. The inputs must exist for every
    disease and mean the same thing in each (weather), so one network can read any disease."""

    inputs: list[str] = Field(
        default_factory=lambda: ["temperature_c", "specific_humidity_gkg", "rainfall_mm"]
    )
    calendar: bool = False
    context_weeks: int = Field(default=52, ge=4)
    n_seeds: int = Field(default=3, ge=1)
    max_log_multiplier: float = Field(default=3.0, gt=0)  # |log(R / R_flat)| bound
    cache_dir: str | None = "data/cache/cross_disease"  # pretrained nets reused across jobs
    models: dict[str, CrossDiseaseModel] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> CrossDiseaseConfig:
        bad = [m for m in self.models if not m.startswith(CROSS_PREFIX)]
        if bad:
            raise ValueError(f"cross_disease models must be named {CROSS_PREFIX}<x>: {bad}")
        return self


class EnsembleConfig(_Strict):
    """Ensembles: a combination of the point forecasts of `members` (models of the same disease)
    on each (location, origin, horizon). ``equal``: arithmetic mean. ``inverse_error``: weights
    proportional to 1 / mean absolute log error of each member over target weeks observed in
    the `calibration_weeks` before the origin (same disease and horizon, all locations); equal
    weights while a member has fewer than `min_errors` such errors."""

    members: list[str] = Field(min_length=2)
    weights: Literal["equal", "inverse_error"] = "equal"
    calibration_weeks: int = Field(default=104, ge=4)
    min_errors: int = Field(default=20, ge=1)


class TrainedConfig(_Strict):
    """Settings of the models trained here (LightGBM, LSTM, PatchTST). Each is a global model
    per disease: trained on every location's as-of history at the first origin of a block of
    `refit_weeks` (per disease), then used for every origin of that block."""

    seed: int = 0
    min_train_samples: int = Field(default=20, ge=1)
    min_context_obs: int = Field(default=4, ge=1)
    lightgbm: LightGBMConfig = Field(default_factory=LightGBMConfig)
    lstm: LSTMConfig = Field(default_factory=LSTMConfig)
    patchtst: PatchTSTConfig = Field(default_factory=PatchTSTConfig)
    neural_ode: NeuralODEConfig = Field(default_factory=NeuralODEConfig)


class ZeroShotConfig(_Strict):
    """Pretrained foundation models used zero-shot (no training or fine-tuning here)."""

    chronos_checkpoint: str = "amazon/chronos-3-small"
    timesfm_checkpoint: str = "google/timesfm-2.5-200m-pytorch"
    context_weeks: int = Field(default=512, ge=8)
    batch_size: int = Field(default=64, ge=1)


class DiseaseBacktest(_Strict):
    countries: list[str] = Field(min_length=1)
    fit_weeks: int = Field(ge=4)
    context_weeks: int = Field(default=52, ge=4)  # input window of the trained models
    refit_weeks: int = Field(default=26, ge=1)  # trained models are retrained this often
    origins: OriginGrid
    models: list[str] = Field(min_length=1)
    # Neural ODE inputs: covariate columns (None = the disease config's non-calendar
    # covariates) and whether beta may use the time of year of each forecast day.
    ode_inputs: list[str] | None = None
    ode_calendar: bool = True
    # Origins before this date are the development period on which model settings
    # were chosen; the report scores it separately from the (test) rest.
    dev_end: date | None = None
    # Neural ODE tuning variants (names start with neural_ode_); list a variant in `models` to
    # run it in a full backtest, or pass it to ``--models`` (e.g. for dev-only tuning runs)
    ode_variants: dict[str, ODEVariant] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> DiseaseBacktest:
        bad = [v for v in self.ode_variants if not v.startswith(VARIANT_PREFIX) or v in MODELS]
        if bad:
            raise ValueError(f"ode_variants must be named {VARIANT_PREFIX}<x>: {bad}")
        unknown = [m for m in self.models if m not in MODELS and m not in self.ode_variants]
        if unknown:
            raise ValueError(f"unknown models {unknown}")
        if "naive" not in self.models:
            raise ValueError("models must include 'naive' (the MASE / relative-error reference)")
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"duplicate models {self.models}")
        for v, vc in self.ode_variants.items():
            extra = sorted(set(vc.train_countries or []) - set(self.countries))
            if extra:
                raise ValueError(f"{v}: train_countries {extra} are not in countries")
        return self


class BacktestConfig(_Strict):
    schema_version: Literal[1] = 1
    horizons: int = Field(default=4, ge=1, le=52)
    reporting_lag_weeks: int = Field(default=0, ge=0)
    max_staleness_weeks: int = Field(default=4, ge=1)
    intervals: IntervalConfig = Field(default_factory=IntervalConfig)
    phases: PhaseConfig = Field(default_factory=PhaseConfig)
    trained: TrainedConfig = Field(default_factory=TrainedConfig)
    zero_shot: ZeroShotConfig = Field(default_factory=ZeroShotConfig)
    pinn: PINNConfig = Field(default_factory=PINNConfig)
    diseases: dict[str, DiseaseBacktest] = Field(min_length=1)
    # Ensembles, computed for every disease that has all their members
    ensembles: dict[str, EnsembleConfig] = Field(default_factory=dict)
    # Cross-disease models; run them with --models (they are not in `models` lists)
    cross_disease: CrossDiseaseConfig = Field(default_factory=CrossDiseaseConfig)
    # Ablations (expanded into ode_variants); run them with --models
    ablation: AblationConfig = Field(default_factory=AblationConfig)

    @model_validator(mode="after")
    def _expand_ablations(self) -> BacktestConfig:
        """Add every ablation's single-seed variants to the diseases' ode_variants."""
        ab = self.ablation
        for name, v in ab.variants.items():
            unknown = sorted((set(v.diseases or []) | set(v.per_disease)) - set(self.diseases))
            if unknown:
                raise ValueError(f"ablation {name}: unknown diseases {unknown}")
            for d, dc in self.diseases.items():
                if v.diseases is not None and d not in v.diseases:
                    continue
                if ab.base not in dc.ode_variants:
                    raise ValueError(f"ablation base {ab.base} is not a variant of {d}")
                base = dc.ode_variants[ab.base].model_dump()
                for k, model in enumerate(ab.names(name)):
                    if model in dc.ode_variants:
                        raise ValueError(f"{d}: {model} is defined twice")
                    fields = {**base, "n_seeds": 1, "seed": k, **v.set}
                    fields.update(v.per_disease.get(d, {}))
                    ov = ODEVariant.model_validate(fields)
                    extra = sorted(set(ov.train_countries or []) - set(dc.countries))
                    if extra:
                        raise ValueError(f"ablation {name}: {d} has no countries {extra}")
                    dc.ode_variants[model] = ov
        return self

    def ablation_models(self, variant: str, disease: str) -> list[str]:
        """The single-seed models of ablation `variant` that run for `disease`."""
        v = self.ablation.variants[variant]
        if v.diseases is not None and disease not in v.diseases:
            return []
        return self.ablation.names(variant)

    @model_validator(mode="after")
    def _check_ensembles(self) -> BacktestConfig:
        bad = [e for e in self.ensembles if not e.startswith(ENSEMBLE_PREFIX)]
        if bad:
            raise ValueError(f"ensembles must be named {ENSEMBLE_PREFIX}<x>: {bad}")
        return self

    def known_models(self, disease: str) -> tuple[str, ...]:
        """Every model name a backtest of `disease` can run (built-in, variants, cross-disease)."""
        return MODELS + tuple(self.diseases[disease].ode_variants) + self.cross_models(disease)

    def cross_models(self, disease: str) -> tuple[str, ...]:
        """Cross-disease models that run for target `disease`."""
        return tuple(
            m
            for m, mc in self.cross_disease.models.items()
            if mc.diseases is None or disease in mc.diseases
        )

    @model_validator(mode="after")
    def _check_cross(self) -> BacktestConfig:
        for m, mc in self.cross_disease.models.items():
            unknown = sorted(set(mc.diseases or []) - set(self.diseases))
            if unknown:
                raise ValueError(f"cross_disease model {m}: unknown diseases {unknown}")
        return self

    @model_validator(mode="after")
    def _check_patches(self) -> BacktestConfig:
        p = self.trained.patchtst
        for name, dc in self.diseases.items():
            if "patchtst" in dc.models and dc.context_weeks < p.patch_len:
                raise ValueError(
                    f"{name}: context_weeks {dc.context_weeks} < patchtst.patch_len {p.patch_len}"
                )
        return self


def parse_backtest_config(data: Any, *, origin: str | Path = "<string>") -> BacktestConfig:
    try:
        return BacktestConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(Path(origin), exc)) from exc


def load_backtest_config(path: Path | None = None) -> BacktestConfig:
    """Default path: CONFIGS_DIR / 'backtest.yaml'."""
    path = path or paths.CONFIGS_DIR / "backtest.yaml"
    return parse_backtest_config(_read_yaml(path), origin=path)

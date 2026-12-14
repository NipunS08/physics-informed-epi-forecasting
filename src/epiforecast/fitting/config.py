"""Fitting settings for the physics baselines: `configs/fitting.yaml` as validated pydantic models.

Kept apart from the disease YAMLs so the model description (what the disease is) and the
fitting protocol (how one fits it to data: loss, windows, initial state) can change
independently. The backtest reuses the same settings for the physics-only baseline.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, model_validator

from epiforecast import paths
from epiforecast.config.loader import ConfigError, _format_validation_error, _read_yaml
from epiforecast.config.schema import ParameterConfig, _Strict

LossName = Literal["sqrt", "log1p", "poisson"]


class SeedConfig(_Strict):
    """One free (or fixed) initial-state parameter: a population fraction placed at the
    window start into one or more compartments of a single group, split by `weights`.

    Example: ``infected: {weights: {E: 0.45, I: 0.55}, init: 1e-4, ...}`` puts 45% of the
    infected share into E and 55% into I. The rest of the group goes to its fill compartment
    (the group's first compartment, as in ``CompartmentModel.initial_state``)."""

    weights: dict[str, float] = Field(min_length=1)
    init: float
    lower: float
    upper: float
    fixed: bool = False
    log_scale: bool = True
    data_scaled: bool = False  # pick the starting value from the data (grid search on loss)

    @model_validator(mode="after")
    def _check(self) -> SeedConfig:
        ParameterConfig(
            init=self.init,
            lower=self.lower,
            upper=self.upper,
            fixed=self.fixed,
            log_scale=self.log_scale,
        )
        if self.log_scale and self.lower <= 0:
            raise ValueError(f"log_scale requires lower > 0 (got {self.lower})")
        if self.upper > 1.0:
            raise ValueError(f"a seed is a population fraction; upper must be <= 1 ({self.upper})")
        if any(w <= 0 for w in self.weights.values()):
            raise ValueError("seed weights must be > 0")
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"seed weights must sum to 1 (got {total})")
        return self


class FixedWindow(_Strict):
    name: str
    start: date
    end: date  # last week_start included
    n_starts: int | None = Field(default=None, ge=1)  # multi-season fits need more starts

    @model_validator(mode="after")
    def _check(self) -> FixedWindow:
        if self.start >= self.end:
            raise ValueError(f"window '{self.name}': start must be before end")
        return self


class RollingWindows(_Strict):
    """Consecutive windows of `weeks` weeks, starting every `step` weeks, from `start` to
    `end` (the last window ends on or before `end`)."""

    start: date
    end: date
    weeks: int = Field(ge=4)
    step: int = Field(ge=1)


class SolverConfig(_Strict):
    method: Literal["LSODA", "RK45", "Radau", "BDF", "DOP853"] = "LSODA"
    rtol: float = Field(default=1e-6, gt=0)
    atol: float = Field(default=1e-12, gt=0)


class FitDefaults(_Strict):
    loss: LossName = "sqrt"
    n_starts: int = Field(default=6, ge=1)
    seed: int = 0
    max_nfev: int = Field(default=300, ge=10)
    min_ok_weeks: int = Field(default=8, ge=2)
    min_nonzero_weeks: int = Field(default=4, ge=1)  # skip windows after reporting stopped
    forecast_weeks: int = Field(default=4, ge=1)  # out-of-window check written in the report
    solver: SolverConfig = Field(default_factory=SolverConfig)


class DiseaseFitConfig(_Strict):
    countries: list[str] = Field(min_length=1)
    initial_state: dict[str, SeedConfig] = Field(min_length=1)
    windows: list[FixedWindow] = Field(default_factory=list)
    rolling: RollingWindows | None = None
    parameter_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Parameters whose starting value is chosen on an n-point grid by the loss at every start
    # (e.g. a seasonal phase, where local minima are common). Seeds with data_scaled use 15.
    start_grid: dict[str, int] = Field(default_factory=dict)
    loss: LossName | None = None  # overrides defaults.loss
    n_starts: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _check(self) -> DiseaseFitConfig:
        if not self.windows and self.rolling is None:
            raise ValueError("give at least one of `windows` or `rolling`")
        names = [w.name for w in self.windows]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate window names {names}")
        return self


class FittingConfig(_Strict):
    schema_version: Literal[1] = 1
    defaults: FitDefaults = Field(default_factory=FitDefaults)
    diseases: dict[str, DiseaseFitConfig]


def parse_fitting_config(data: Any, *, origin: str | Path = "<string>") -> FittingConfig:
    try:
        return FittingConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(Path(origin), exc)) from exc


def load_fitting_config(path: Path | None = None) -> FittingConfig:
    """Default path: CONFIGS_DIR / 'fitting.yaml'."""
    path = path or paths.CONFIGS_DIR / "fitting.yaml"
    return parse_fitting_config(_read_yaml(path), origin=path)

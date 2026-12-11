"""Backtest settings (Step 3): `configs/backtest.yaml` as validated pydantic models."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import Field, ValidationError, model_validator

from epiforecast import paths
from epiforecast.config.loader import ConfigError, _format_validation_error, _read_yaml
from epiforecast.config.schema import _Strict

ModelName = Literal["naive", "seasonal_naive", "physics"]
MODELS: tuple[str, ...] = ("naive", "seasonal_naive", "physics")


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


class DiseaseBacktest(_Strict):
    countries: list[str] = Field(min_length=1)
    fit_weeks: int = Field(ge=4)
    origins: OriginGrid
    models: list[ModelName] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> DiseaseBacktest:
        if "naive" not in self.models:
            raise ValueError("models must include 'naive' (the MASE / relative-error reference)")
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"duplicate models {self.models}")
        return self


class BacktestConfig(_Strict):
    schema_version: Literal[1] = 1
    horizons: int = Field(default=4, ge=1, le=52)
    reporting_lag_weeks: int = Field(default=0, ge=0)
    max_staleness_weeks: int = Field(default=4, ge=1)
    intervals: IntervalConfig = Field(default_factory=IntervalConfig)
    phases: PhaseConfig = Field(default_factory=PhaseConfig)
    diseases: dict[str, DiseaseBacktest] = Field(min_length=1)


def parse_backtest_config(data: Any, *, origin: str | Path = "<string>") -> BacktestConfig:
    try:
        return BacktestConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(Path(origin), exc)) from exc


def load_backtest_config(path: Path | None = None) -> BacktestConfig:
    """Default path: CONFIGS_DIR / 'backtest.yaml'."""
    path = path or paths.CONFIGS_DIR / "backtest.yaml"
    return parse_backtest_config(_read_yaml(path), origin=path)

"""Pydantic models for disease configs and the country registry (subtask 1.2, AD-9)."""

from __future__ import annotations

import math
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ParameterConfig(_Strict):
    init: float
    lower: float
    upper: float
    fixed: bool = False  # fixed -> excluded from the optimizer vector
    log_scale: bool = True  # optimizer works on log(value); requires lower > 0
    unit: str = ""  # documentation only, e.g. "1/day"
    description: str = ""

    @model_validator(mode="after")
    def _check_bounds(self) -> ParameterConfig:
        for name in ("init", "lower", "upper"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite (got {getattr(self, name)})")
        if self.lower > self.upper:
            raise ValueError(f"lower > upper ({self.lower} > {self.upper})")
        if not (self.lower <= self.init <= self.upper):
            raise ValueError(f"init {self.init} out of bounds [{self.lower}, {self.upper}]")
        return self


class TransmissionConfig(_Strict):
    kind: str  # key into TRANSMISSION_REGISTRY ("constant", "seasonal", later "neural")
    params: dict[str, str]  # role -> parameter name
    options: dict[str, float] = Field(default_factory=dict)  # e.g. {"period_days": 365.25}


class TransitionConfig(_Strict):
    name: str
    source: str | None  # None = inflow (birth)
    target: str | None  # None = outflow (death)
    rate: str  # key into RATE_REGISTRY
    args: dict[str, str | list[str] | float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_ends(self) -> TransitionConfig:
        if self.source is None and self.target is None:
            raise ValueError(f"transition '{self.name}': source and target cannot both be null")
        if self.source is not None and self.source == self.target:
            raise ValueError(f"transition '{self.name}': source == target ('{self.source}')")
        return self


# Keys in transition args whose values are parameter names (resolved by the builder).
PARAM_ARG_KEYS: tuple[str, ...] = ("param",)


class ModelConfig(_Strict):
    name: str
    time_unit: Literal["day"] = "day"  # AD-5; only "day" supported in Step 1
    groups: dict[str, list[str]]  # population groups -> compartments
    transitions: list[TransitionConfig]
    counters: dict[str, str] = Field(default_factory=dict)  # counter -> transition name
    parameters: dict[str, ParameterConfig]
    transmission: dict[str, TransmissionConfig]  # named transmission channels

    def compartment_group(self) -> dict[str, str]:
        """Map compartment -> group name."""
        return {c: g for g, comps in self.groups.items() for c in comps}

    def referenced_parameters(self) -> set[str]:
        """Parameter names referenced by transitions and transmission channels."""
        refs: set[str] = set()
        for tr in self.transitions:
            for key in PARAM_ARG_KEYS:
                value = tr.args.get(key)
                if isinstance(value, str):
                    refs.add(value)
        for tc in self.transmission.values():
            refs.update(tc.params.values())
        return refs

    @model_validator(mode="after")
    def _cross_validate(self) -> ModelConfig:
        errors: list[str] = []
        seen: dict[str, str] = {}
        for g, comps in self.groups.items():
            if not comps:
                errors.append(f"group '{g}' has no compartments")
            for c in comps:
                if c in seen:
                    errors.append(f"duplicate compartment '{c}' (groups '{seen[c]}' and '{g}')")
                seen[c] = g
        for c in self.counters:
            if c in seen:
                errors.append(f"counter '{c}' collides with a compartment name")
        names: set[str] = set()
        for tr in self.transitions:
            if tr.name in names:
                errors.append(f"duplicate transition name '{tr.name}'")
            names.add(tr.name)
            for end in ("source", "target"):
                comp = getattr(tr, end)
                if comp is not None and comp not in seen:
                    errors.append(f"transition '{tr.name}': unknown compartment '{comp}' ({end})")
            if (
                tr.source is not None
                and tr.target is not None
                and tr.source in seen
                and tr.target in seen
                and seen[tr.source] != seen[tr.target]
            ):
                errors.append(
                    f"transition '{tr.name}' crosses groups ('{tr.source}' in "
                    f"'{seen[tr.source]}', '{tr.target}' in '{seen[tr.target]}')"
                )
        for c, tname in self.counters.items():
            if tname not in names:
                errors.append(f"counter '{c}' refers to unknown transition '{tname}'")
        for p in sorted(self.referenced_parameters()):
            if p not in self.parameters:
                errors.append(f"parameter '{p}' is referenced but not declared")
        for pname, pc in self.parameters.items():
            if pc.log_scale and pc.lower <= 0:
                errors.append(f"parameter '{pname}': log_scale requires lower > 0 (got {pc.lower})")
        if errors:
            raise ValueError("; ".join(errors))
        return self


class ObservationConfig(_Strict):
    target_name: str
    counter: str
    group: str
    reporting_rate: str
    aggregation: Literal["weekly_sum"] = "weekly_sum"


class DataConfig(_Strict):
    loader: str
    countries: list[str]
    start: date
    end: date | None = None
    loader_options: dict[str, str | int | float | bool | list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_dates(self) -> DataConfig:
        if self.end is not None and self.start >= self.end:
            raise ValueError(f"data.start must be before data.end ({self.start} >= {self.end})")
        return self


class CovariateConfig(_Strict):
    name: str
    source: str
    field: str
    transform: Literal["none", "sin", "cos", "log1p"] = "none"


class DiseaseConfig(_Strict):
    schema_version: Literal[1] = 1
    disease: str  # canonical: "covid", "flu", "dengue"; any string allowed (NFR-9)
    description: str = ""
    model: ModelConfig
    observation: ObservationConfig
    data: DataConfig
    covariates: list[CovariateConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _cross_validate(self) -> DiseaseConfig:
        errors: list[str] = []
        obs, m = self.observation, self.model
        if obs.counter not in m.counters:
            errors.append(f"observation.counter '{obs.counter}' is not a model counter")
        if obs.reporting_rate not in m.parameters:
            errors.append(
                f"observation.reporting_rate '{obs.reporting_rate}' is not a declared parameter"
            )
        if obs.group not in m.groups:
            errors.append(f"observation.group '{obs.group}' is not a model group")
        names = [c.name for c in self.covariates]
        dups = sorted({n for n in names if names.count(n) > 1})
        if dups:
            errors.append(f"duplicate covariate names {dups}")
        used = m.referenced_parameters() | {obs.reporting_rate}
        unused = sorted(set(m.parameters) - used)
        if unused:
            errors.append(f"unused parameters {unused} (not referenced by model or observation)")
        if errors:
            raise ValueError("; ".join(errors))
        return self


class WeatherPoint(_Strict):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    weight: float = Field(gt=0)


class CountryConfig(_Strict):
    iso3: str = Field(pattern=r"^[A-Z]{3}$")
    name: str
    hemisphere: Literal["north", "south", "tropical"]
    weather_points: list[WeatherPoint] = Field(min_length=1)


class CountryRegistry(_Strict):
    countries: dict[str, CountryConfig]

    @field_validator("countries")
    @classmethod
    def _keys_match(cls, v: dict[str, CountryConfig]) -> dict[str, CountryConfig]:
        for key, c in v.items():
            if key != c.iso3:
                raise ValueError(f"registry key '{key}' != iso3 '{c.iso3}'")
        return v

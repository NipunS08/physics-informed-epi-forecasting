"""Read YAML configs into validated schema objects; hash them (subtask 1.3)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from epiforecast import paths
from epiforecast.config.schema import CountryRegistry, DiseaseConfig


class ConfigError(ValueError):
    """A config file is missing, malformed or inconsistent."""


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc


def _format_validation_error(path: Path, exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "<root>"
        lines.append(f"{path}: {loc}: {err['msg']}")
    return "\n".join(lines)


def _resolve_disease_path(name_or_path: str | Path) -> Path:
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml") or p.exists():
        return p
    return paths.CONFIGS_DIR / "diseases" / f"{name_or_path}.yaml"


def parse_disease_config(data: Any, *, origin: str | Path = "<string>") -> DiseaseConfig:
    """Validate already-parsed YAML data. Wraps ValidationError in ConfigError."""
    try:
        return DiseaseConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(Path(origin), exc)) from exc


def load_disease_config(name_or_path: str | Path) -> DiseaseConfig:
    """`name_or_path` is either a disease name ("covid") resolved to
    configs/diseases/<name>.yaml, or a path to a YAML file. Raises FileNotFoundError, or
    ConfigError (wrapping pydantic.ValidationError) with the file path prefixed to every message."""
    path = _resolve_disease_path(name_or_path)
    return parse_disease_config(_read_yaml(path), origin=path)


def load_all_diseases(
    names: Sequence[str] = ("covid", "flu", "dengue"),
) -> dict[str, DiseaseConfig]:
    """Keyed by each config's `disease` field (equal to the name for configs/diseases/*.yaml)."""
    cfgs = [load_disease_config(n) for n in names]
    out = {c.disease: c for c in cfgs}
    if len(out) != len(cfgs):
        raise ConfigError(f"duplicate disease names in {list(names)}")
    return out


def load_countries(path: Path | None = None) -> CountryRegistry:
    """Default path: CONFIGS_DIR / 'countries.yaml'."""
    path = path or paths.CONFIGS_DIR / "countries.yaml"
    try:
        return CountryRegistry.model_validate(_read_yaml(path))
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(path, exc)) from exc


def check_countries(cfg: DiseaseConfig, registry: CountryRegistry) -> None:
    """Raise ConfigError if cfg.data.countries contains an ISO3 not in registry."""
    missing = [c for c in cfg.data.countries if c not in registry.countries]
    if missing:
        raise ConfigError(
            f"disease '{cfg.disease}': data.countries {missing} not in countries.yaml"
        )


def config_hash(cfg: BaseModel) -> str:
    """SHA-256 (hex, first 12 chars) of the canonical JSON dump of `cfg`."""
    blob = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]

"""Shared fixtures. Network tests are opt-in (-m network); torch and baselines tests skip
when their extras are missing."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
from typing import Any

import pytest
import yaml

from epiforecast import paths

FIXTURES = Path(__file__).parent / "fixtures"
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _lightgbm_loads() -> bool:
    try:
        import lightgbm  # noqa: F401
    except (ImportError, OSError):  # OSError: macOS wheel without libomp
        return False
    return True


HAS_BASELINES = HAS_TORCH and _lightgbm_loads()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    skip_torch = pytest.mark.skip(reason="torch not installed (uv sync --extra torch)")
    skip_base = pytest.mark.skip(
        reason="baselines extra not installed or lightgbm cannot load (make install-baselines)"
    )
    for item in items:
        if "torch" in item.keywords and not HAS_TORCH:
            item.add_marker(skip_torch)
        if "baselines" in item.keywords and not HAS_BASELINES:
            item.add_marker(skip_base)


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES


def _load_raw(name: str) -> dict[str, Any]:
    with (paths.CONFIGS_DIR / "diseases" / f"{name}.yaml").open() as fh:
        data: dict[str, Any] = yaml.safe_load(fh)
    return data


@pytest.fixture
def raw_config():
    """Factory: deep copy of a disease YAML as a plain dict, for mutation in negative tests."""

    def make(name: str = "covid") -> dict[str, Any]:
        return copy.deepcopy(_load_raw(name))

    return make

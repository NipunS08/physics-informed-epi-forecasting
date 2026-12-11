"""Shared fixtures. Network tests are opt-in (-m network); torch tests skip without torch."""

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


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if HAS_TORCH:
        return
    skip = pytest.mark.skip(reason="torch not installed (uv sync --extra torch)")
    for item in items:
        if "torch" in item.keywords:
            item.add_marker(skip)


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

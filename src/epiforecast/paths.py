"""Repository-relative paths. Override the data location with ``EPIFORECAST_DATA_DIR``."""

from __future__ import annotations

import os
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from `start` (default: this file) until a directory containing pyproject.toml
    is found. Raises FileNotFoundError if none is found before the filesystem root."""
    here = (start or Path(__file__)).resolve()
    if here.is_file():
        here = here.parent
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(f"no pyproject.toml found above {here}")


REPO_ROOT: Path = find_repo_root()
CONFIGS_DIR: Path = REPO_ROOT / "configs"
DATA_DIR: Path = Path(os.environ.get("EPIFORECAST_DATA_DIR", REPO_ROOT / "data"))
DATA_RAW: Path = DATA_DIR / "raw"
DATA_PROCESSED: Path = DATA_DIR / "processed"

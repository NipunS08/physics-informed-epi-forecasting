"""One logging format for all modules."""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_configured = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``epiforecast`` namespace with a shared handler."""
    global _configured
    if not _configured:
        root = logging.getLogger("epiforecast")
        if not root.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter(_FORMAT))
            root.addHandler(handler)
        root.setLevel(logging.INFO)
        _configured = True
    if not name.startswith("epiforecast"):
        name = f"epiforecast.{name}"
    return logging.getLogger(name)

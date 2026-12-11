"""T-LEAK-3: no smoothing / interpolation / filling anywhere in the data layer (AD-10)."""

from __future__ import annotations

import re
from pathlib import Path

import epiforecast.data

FORBIDDEN = [r"\.rolling\(", r"\.interpolate\(", r"\.bfill\(", r"\.ffill\(", r"fillna\(\s*method="]
FORBIDDEN += [r"\.backfill\(", r"\.pad\(", r"\.ewm\(", r"\.expanding\("]


def test_leak3_no_forbidden_operations() -> None:
    root = Path(epiforecast.data.__file__).parent
    files = sorted(root.rglob("*.py"))
    assert files
    hits = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        for pattern in FORBIDDEN:
            for m in re.finditer(pattern, text):
                line = text[: m.start()].count("\n") + 1
                hits.append(f"{f.relative_to(root)}:{line}: {pattern}")
    assert not hits, "forbidden operations in data layer:\n" + "\n".join(hits)

"""DropReport: counts of dropped or altered rows by reason (FR-22)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DropReport:
    source: str
    counts: dict[str, int] = field(default_factory=dict)  # reason -> n rows
    warnings: list[str] = field(default_factory=list)  # human-readable, copied to metadata

    def add(self, reason: str, n: int) -> None:
        if n < 0:
            raise ValueError(f"negative count for '{reason}': {n}")
        if n:
            self.counts[reason] = self.counts.get(reason, 0) + int(n)

    def merge(self, other: DropReport) -> DropReport:
        out = DropReport(self.source, dict(self.counts), [*self.warnings, *other.warnings])
        for reason, n in other.counts.items():
            out.add(reason, n)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {k: self.counts[k] for k in sorted(self.counts)}

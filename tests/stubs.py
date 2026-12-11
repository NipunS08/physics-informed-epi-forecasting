"""A minimal requests.Session stand-in for offline tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import requests


@dataclass
class FakeResponse:
    content: bytes = b""
    status_code: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    url: str = ""
    fail_midway: bool = False

    def iter_content(self, chunk_size: int = 1) -> Iterator[bytes]:
        for i in range(0, len(self.content), max(1, chunk_size)):
            if self.fail_midway and i > 0:
                raise requests.ConnectionError("connection dropped")
            yield self.content[i : i + chunk_size]
        if self.fail_midway:
            raise requests.ConnectionError("connection dropped")

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        import json

        return json.loads(self.content)

    def close(self) -> None:
        pass


class FakeSession:
    """Routes GETs to a handler; records calls. A handler may raise or return FakeResponse."""

    def __init__(self, handler: Callable[[str, dict[str, Any] | None], FakeResponse]) -> None:
        self.handler = handler
        self.calls: list[tuple[str, dict[str, Any] | None]] = []
        self.headers: dict[str, str] = {}

    def get(self, url: str, params: dict[str, Any] | None = None, **_: Any) -> FakeResponse:
        self.calls.append((url, dict(params) if params else None))
        resp = self.handler(url, params)
        if not resp.url:
            resp.url = url
        return resp


class NoNetworkSession(FakeSession):
    def __init__(self) -> None:
        def boom(url: str, params: Any) -> FakeResponse:
            raise AssertionError(f"unexpected network call to {url}")

        super().__init__(boom)

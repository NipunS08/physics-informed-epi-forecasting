"""T-CACHE-1..8: raw cache with manifest."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

import pytest
import requests
from stubs import FakeResponse, FakeSession, NoNetworkSession

from epiforecast.data.cache import (
    USER_AGENT,
    CacheIntegrityError,
    DownloadError,
    RawCache,
)

URL = "https://example.org/data.csv"
DAY1 = datetime(2026, 12, 11, 8, 0, tzinfo=UTC)
DAY2 = datetime(2026, 12, 12, 8, 0, tzinfo=UTC)


def ok(body: bytes = b"a,b\n1,2\n", **kw) -> FakeSession:
    return FakeSession(lambda url, params: FakeResponse(body, **kw))


def make(tmp_path, session, *, offline=False, now=DAY1) -> RawCache:
    return RawCache(
        tmp_path, offline=offline, session=session, sleep=lambda s: None, now=lambda: now
    )


def test_cache1_first_download(tmp_path) -> None:
    s = ok(headers={"Last-Modified": "Thu, 10 Dec 2026 06:47:19 GMT"})
    c = make(tmp_path, s)
    p = c.get("src/x", URL, params={"q": "1"}, filename="x.csv")
    assert p == tmp_path / "src" / "2026-12-11" / "x.csv"
    assert p.read_bytes() == b"a,b\n1,2\n"
    e = c.entry("src/x")
    assert e.sha256 == hashlib.sha256(b"a,b\n1,2\n").hexdigest()
    assert e.n_bytes == 8 and e.retrieved_at == "2026-12-11T08:00:00Z"
    assert e.source_version == "Thu, 10 Dec 2026 06:47:19 GMT"
    assert s.calls == [(URL, {"q": "1"})]
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert manifest["entries"][0]["key"] == "src/x"
    assert not list(tmp_path.rglob("*.part"))


def test_cache2_hit_makes_no_call(tmp_path) -> None:
    make(tmp_path, ok()).get("src/x", URL, filename="x.csv")
    c2 = make(tmp_path, NoNetworkSession())  # new instance reads the manifest from disk
    assert c2.get("src/x", URL, filename="x.csv").is_file()
    assert c2.has("src/x")


def test_cache3_offline_hit(tmp_path) -> None:
    make(tmp_path, ok()).get("src/x", URL, filename="x.csv")
    c = make(tmp_path, NoNetworkSession(), offline=True)
    assert c.get("src/x", URL, filename="x.csv").read_bytes() == b"a,b\n1,2\n"


def test_cache4_offline_miss(tmp_path) -> None:
    c = make(tmp_path, NoNetworkSession(), offline=True)
    with pytest.raises(FileNotFoundError, match="run `make data` online first"):
        c.get("src/x", URL, filename="x.csv")


def test_cache5_refresh_new_snapshot(tmp_path) -> None:
    make(tmp_path, ok(b"v1")).get("src/x", URL, filename="x.csv")
    c = make(tmp_path, ok(b"v2"), now=DAY2)
    p = c.get("src/x", URL, filename="x.csv", refresh=True)
    assert p == tmp_path / "src" / "2026-12-12" / "x.csv" and p.read_bytes() == b"v2"
    assert (tmp_path / "src" / "2026-12-11" / "x.csv").read_bytes() == b"v1"  # kept
    assert c.entry("src/x").relpath == "src/2026-12-12/x.csv"


def test_cache6_sha_mismatch(tmp_path) -> None:
    c = make(tmp_path, ok())
    p = c.get("src/x", URL, filename="x.csv")
    p.write_bytes(b"tampered")
    with pytest.raises(CacheIntegrityError, match="sha256 does not match"):
        make(tmp_path, NoNetworkSession()).get("src/x", URL, filename="x.csv")


def test_cache7_retry_after_503(tmp_path) -> None:
    responses = iter([FakeResponse(status_code=503), FakeResponse(b"ok")])
    sleeps: list[float] = []
    s = FakeSession(lambda url, params: next(responses))
    c = RawCache(tmp_path, session=s, sleep=sleeps.append, now=lambda: DAY1)
    assert c.get("src/x", URL, filename="x.csv").read_bytes() == b"ok"
    assert sleeps == [1.0] and len(s.calls) == 2


def test_cache7b_gives_up_after_retries(tmp_path) -> None:
    def handler(url, params):
        raise requests.ConnectionError("down")

    sleeps: list[float] = []
    c = RawCache(tmp_path, session=FakeSession(handler), sleep=sleeps.append, now=lambda: DAY1)
    with pytest.raises(DownloadError, match="after 4 attempts"):
        c.get("src/x", URL, filename="x.csv")
    assert sleeps == [1.0, 2.0, 4.0]


def test_cache8_manifest_unchanged_when_download_fails(tmp_path) -> None:
    make(tmp_path, ok()).get("src/a", URL, filename="a.csv")
    before = (tmp_path / "MANIFEST.json").read_bytes()
    failing = FakeSession(lambda u, p: FakeResponse(b"x" * 10, fail_midway=True))
    c = make(tmp_path, failing)
    with pytest.raises(DownloadError):
        c.get("src/b", URL, filename="b.csv")
    assert (tmp_path / "MANIFEST.json").read_bytes() == before
    assert not (tmp_path / "src" / "2026-12-11" / "b.csv").exists()
    with pytest.raises(KeyError):
        c.entry("src/b")


def test_http_404_raises(tmp_path) -> None:
    c = make(tmp_path, ok(status_code=404))
    with pytest.raises(requests.HTTPError):
        c.get("src/x", URL, filename="x.csv")


def test_release_snapshot_and_manifest_format(tmp_path) -> None:
    c = make(tmp_path, ok())
    p = c.get("od/national", URL, filename="n.zip", source_version="V1.4")
    c.get("aa/first", URL, filename="f.csv")
    assert p == tmp_path / "od" / "V1.4" / "n.zip"
    text = (tmp_path / "MANIFEST.json").read_text()
    assert text.startswith('{\n  "entries": [')
    keys = [e["key"] for e in json.loads(text)["entries"]]
    assert keys == sorted(keys)
    assert [e.key for e in c.entries()] == ["aa/first", "od/national"]


def test_default_session_user_agent(tmp_path) -> None:
    c = RawCache(tmp_path)
    assert c.session.headers["User-Agent"] == USER_AGENT
    assert USER_AGENT.startswith("epiforecast/") and "@" not in USER_AGENT


def test_retry_after_header_honoured(tmp_path) -> None:
    responses = iter(
        [FakeResponse(status_code=429, headers={"Retry-After": "42"}), FakeResponse(b"ok")]
    )
    sleeps: list[float] = []
    s = FakeSession(lambda url, params: next(responses))
    c = RawCache(tmp_path, session=s, sleep=sleeps.append, now=lambda: DAY1)
    assert c.get("src/x", URL, filename="x.csv").read_bytes() == b"ok"
    assert sleeps == [43.0]

"""Download-once raw cache with a SHA-256 manifest (subtask 1.9, AD-8, FR-21).

Layout: ``<root>/<source>/<snapshot_id>/<filename>`` where ``source`` is the first segment of
the key and ``snapshot_id`` is the release tag (``source_version``) or the UTC retrieval date.
One build at a time: concurrent runs against the same cache are not supported.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

from epiforecast import __version__, paths
from epiforecast.logging import get_logger

log = get_logger(__name__)

USER_AGENT = f"epiforecast/{__version__} (+research)"
MANIFEST_NAME = "MANIFEST.json"
_RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER_S = 120.0


def _retry_after(value: str | None) -> float | None:
    """Seconds from a numeric Retry-After header (rate limits); None if absent or not numeric."""
    try:
        return float(value) + 1.0 if value is not None else None
    except ValueError:
        return None


class CacheIntegrityError(RuntimeError):
    """A cached file no longer matches the SHA-256 recorded in the manifest."""


class DownloadError(RuntimeError):
    """A download failed after all retries."""


@dataclass(frozen=True)
class ManifestEntry:
    key: str  # logical id, e.g. "flunet/BRA"
    relpath: str  # path under data/raw, e.g. "flunet/2026-12-11/BRA.csv"
    url: str  # full URL incl. query string (no secrets: all sources are anonymous)
    sha256: str
    n_bytes: int
    retrieved_at: str  # ISO-8601 UTC
    source_version: str | None = None  # e.g. "V1.4"; for OWID, the HTTP Last-Modified header


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class RawCache:
    def __init__(
        self,
        root: Path | None = None,
        *,
        offline: bool = False,
        session: requests.Session | None = None,
        timeout_s: float = 120.0,
        backoff_s: Sequence[float] = (1.0, 2.0, 4.0),
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = Path(root) if root is not None else paths.DATA_RAW
        self.offline = offline
        self._session = session
        self.timeout_s = timeout_s
        self.backoff_s = tuple(backoff_s)
        self._sleep = sleep
        self._now = now or (lambda: datetime.now(UTC))
        self.manifest_path = self.root / MANIFEST_NAME
        self._entries: dict[str, ManifestEntry] = self._read_manifest()
        self.accessed: set[str] = set()  # keys returned by get() in this session

    # -- manifest -------------------------------------------------------------------------
    def _read_manifest(self) -> dict[str, ManifestEntry]:
        if not self.manifest_path.is_file():
            return {}
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {e["key"]: ManifestEntry(**e) for e in data.get("entries", [])}

    def _write_manifest(self, entries: Mapping[str, ManifestEntry]) -> None:
        payload = {"entries": [asdict(entries[k]) for k in sorted(entries)]}
        _atomic_write_text(self.manifest_path, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def entry(self, key: str) -> ManifestEntry:
        try:
            return self._entries[key]
        except KeyError:
            raise KeyError(f"'{key}' not in cache manifest") from None

    def entries(self) -> list[ManifestEntry]:
        return [self._entries[k] for k in sorted(self._entries)]

    def has(self, key: str) -> bool:
        e = self._entries.get(key)
        return e is not None and (self.root / e.relpath).is_file()

    # -- download -------------------------------------------------------------------------
    @property
    def session(self) -> requests.Session:
        if self._session is None:
            self._session = requests.Session()
            self._session.headers["User-Agent"] = USER_AGENT
        return self._session

    def get(
        self,
        key: str,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        filename: str,
        refresh: bool = False,
        source_version: str | None = None,
    ) -> Path:
        """Return the local path for `key`, downloading it once (see module docstring).

        Cache hit -> path (sha verified). Offline miss -> FileNotFoundError. A sha256 mismatch
        on an existing file -> CacheIntegrityError (never silently re-downloaded)."""
        self.accessed.add(key)
        existing = self._entries.get(key)
        if existing is not None and not refresh:
            path = self.root / existing.relpath
            if path.is_file():
                if sha256_file(path) != existing.sha256:
                    raise CacheIntegrityError(
                        f"{path}: sha256 does not match MANIFEST.json for '{key}'; "
                        "restore the file or delete it and its manifest entry"
                    )
                return path
        if self.offline:
            raise FileNotFoundError(
                f"'{key}' not in cache ({self.root}); run `make data` online first"
            )
        return self._download(key, url, params=params, filename=filename, version=source_version)

    def _download(
        self,
        key: str,
        url: str,
        *,
        params: Mapping[str, str] | None,
        filename: str,
        version: str | None,
    ) -> Path:
        now = self._now()
        snapshot = version or now.strftime("%Y-%m-%d")
        source = key.split("/", 1)[0]
        relpath = f"{source}/{snapshot}/{filename}"
        dest = self.root / relpath
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        attempts = len(self.backoff_s) + 1
        last_exc: Exception | None = None
        retry_after: float | None = None
        for attempt in range(attempts):
            if attempt:
                wait = self.backoff_s[attempt - 1]
                if retry_after is not None:
                    wait = max(wait, min(retry_after, MAX_RETRY_AFTER_S))
                log.info("retrying %s in %.0f s (attempt %d/%d)", key, wait, attempt + 1, attempts)
                self._sleep(wait)
            retry_after = None
            try:
                resp = self.session.get(url, params=params, stream=True, timeout=self.timeout_s)
                if resp.status_code in _RETRY_STATUS:
                    last_exc = DownloadError(f"HTTP {resp.status_code} for {url}")
                    retry_after = _retry_after(resp.headers.get("Retry-After"))
                    resp.close()
                    continue
                resp.raise_for_status()
                h = hashlib.sha256()
                n = 0
                with part.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
                            h.update(chunk)
                            n += len(chunk)
                os.replace(part, dest)
                full_url = resp.url if isinstance(resp.url, str) and resp.url else url
                entry = ManifestEntry(
                    key=key,
                    relpath=relpath,
                    url=full_url,
                    sha256=h.hexdigest(),
                    n_bytes=n,
                    retrieved_at=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    source_version=version or resp.headers.get("Last-Modified"),
                )
                new_entries = {**self._entries, key: entry}
                self._write_manifest(new_entries)
                self._entries = new_entries
                log.info("downloaded %s (%d bytes) -> %s", key, n, relpath)
                return dest
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
                continue
        raise DownloadError(f"failed to download '{key}' after {attempts} attempts: {last_exc}")

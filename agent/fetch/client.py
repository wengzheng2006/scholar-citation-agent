"""HTTP GET, a disk cache, host pacing, retry backoff, and JSONL accounting."""

from __future__ import annotations

import hashlib
import http.client
import json
import socket
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


_REDIRECTS = {301, 302, 303, 307, 308}
_RETRYABLE = {408, 429, 500, 502, 503, 504}
_PUBLIC_HEADERS = {"content-type", "content-length", "etag", "last-modified"}


@dataclass
class RequestAllowance:
    """Per-paper network limit shared by all fallback routes, redirects and attempts."""
    limit: int
    used: int = 0


@dataclass(frozen=True)
class FetchResponse:
    status: int
    url: str
    headers: dict[str, str]
    body: bytes
    from_cache: bool = False

    def json(self):
        return json.loads(self.body)


class FetchError(RuntimeError):
    def __init__(self, url: str, reason: str, status: int | None = None):
        self.url = _public_url(url)
        self.reason = reason
        self.status = status
        super().__init__(f"{self.url} {status or ''} {reason}".strip())


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _public_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def _origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        raise ValueError("Expected an HTTP(S) URL without embedded credentials")
    return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def _retry_after(value: str | None) -> float:
    if not value:
        return 0.0
    if value.isdecimal():
        return float(value)
    try:
        target = parsedate_to_datetime(value)
        return max(0.0, target.timestamp() - time.time()) if target.tzinfo else 0.0
    except (ValueError, OverflowError):
        return 0.0


def request_key(url, headers=None):
    request_headers = {"user-agent": "scholar-citation-agent/1.0"}
    request_headers.update({key.lower(): value for key, value in (headers or {}).items()})
    return hashlib.sha256(json.dumps([url, request_headers], sort_keys=True).encode()).hexdigest()


class FetchClient:
    """Reuse one client per process to share pacing across requests to the same host.

    Host intervals are in seconds. Redirects are paced and logged as individual
    requests. Cache entries expire after one day by default. Use ``cache=False``
    for requests whose response should never be written to disk.
    """

    def __init__(
        self,
        cache_dir: Path,
        ledger_path: Path,
        *,
        min_interval: float = 1.0,
        host_intervals: dict[str, float] | None = None,
        cache_ttl: float = 86_400,
        timeout: float = 20.0,
        max_attempts: int = 3,
        backoff: float = 1.0,
        max_retry_wait: float = 60.0,
        budget=None,
        shared=False,
    ):
        self._intervals = {host.lower(): interval for host, interval in (host_intervals or {}).items()}
        if max_attempts < 1 or timeout <= 0 or min(
            min_interval, cache_ttl, backoff, max_retry_wait, *self._intervals.values()
        ) < 0:
            raise ValueError("Invalid fetch client settings")
        self._min_interval = min_interval
        self._cache_ttl = cache_ttl
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._backoff = backoff
        self._max_retry_wait = max_retry_wait
        self._budget = budget
        self._shared = None
        if shared:
            from .shared import shared_cache
            self._shared = shared_cache()
        self._lock = threading.Lock()
        self._next_start: dict[str, float] = {}
        self._opener = build_opener(_NoRedirect())
        self._ledger = Path(ledger_path)
        self._ledger.parent.mkdir(parents=True, exist_ok=True)
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._db = cache_dir / "responses.sqlite3"
        with closing(sqlite3.connect(self._db)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS responses (
                key TEXT PRIMARY KEY, saved REAL, status INTEGER,
                url TEXT, headers TEXT, body BLOB
            )""")

    def get(self, url: str, *, headers: dict[str, str] | None = None, cache: bool = True,
            validate_url=None, max_bytes=None, deadline=None, allowance: RequestAllowance | None = None) -> FetchResponse:
        _, host, _ = _origin(url)
        request_id = uuid.uuid4().hex
        request_headers = {"user-agent": "scholar-citation-agent/1.0"}
        request_headers.update({key.lower(): value for key, value in (headers or {}).items()})
        cache_key = request_key(url, request_headers)
        if cache:
            hit = self._shared.get(cache_key) if self._shared else self._cached(cache_key)
            if hit is not None:
                if validate_url:
                    validate_url(url)
                    validate_url(hit.url)
                if max_bytes and len(hit.body) > max_bytes:
                    raise FetchError(url, "body_too_large")
                self._record(request_id, url, source="cache", status=hit.status, bytes=len(hit.body))
                return hit

        for hop in range(6):
            if validate_url:
                validate_url(url)
            result = self._get_hop(request_id, url, host, request_headers, hop, max_bytes, deadline, allowance)
            if isinstance(result, tuple):
                response, permits_cache = result
                break
            if hop == 5:
                raise FetchError(url, "redirect_limit")
            scheme, host, port = _origin_or_error(result, url)
            if (scheme, host, port) != _origin(url):
                request_headers = {
                    key: value for key, value in request_headers.items() if key in {"accept", "user-agent"}
                }
            url = result
        if cache and permits_cache and self._shared:
            self._shared.put(cache_key, url, response)
        elif cache and permits_cache:
            with closing(sqlite3.connect(self._db)) as db, db:
                db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?, ?, ?, ?, ?)", (
                    cache_key, time.time(), response.status, response.url,
                    json.dumps(response.headers), response.body,
                ))
        return response

    def _cached(self, key: str) -> FetchResponse | None:
        with closing(sqlite3.connect(self._db)) as db:
            row = db.execute(
                "SELECT status, url, headers, body FROM responses WHERE key = ? AND saved > ?",
                (key, time.time() - self._cache_ttl),
            ).fetchone()
        if row is None:
            return None
        return FetchResponse(row[0], row[1], json.loads(row[2]), row[3], from_cache=True)

    def _transfer(self, url, headers, max_bytes, deadline):
        active = []

        def read():
            timeout = self._timeout
            if deadline is not None:
                timeout = min(timeout, deadline - time.monotonic())
                if timeout <= 0:
                    raise FetchError(url, "SOURCE_TIMEOUT")
            with self._opener.open(Request(url, headers=headers), timeout=timeout) as raw:
                if deadline is None:
                    body = raw.read(max_bytes + 1) if max_bytes else raw.read()
                else:
                    active.append(getattr(getattr(getattr(raw, "fp", None), "raw", None), "_sock", None))
                    body = bytearray()
                    while True:
                        if time.monotonic() >= deadline:
                            raise FetchError(url, "SOURCE_TIMEOUT")
                        chunk = raw.read1(65536)
                        if not chunk:
                            break
                        body.extend(chunk)
                        if max_bytes and len(body) > max_bytes:
                            raise FetchError(url, "body_too_large")
                    body = bytes(body)
                if max_bytes and len(body) > max_bytes:
                    raise FetchError(url, "body_too_large")
                response = FetchResponse(raw.status, _public_url(url), {
                    k.lower(): v for k, v in raw.headers.items() if k.lower() in _PUBLIC_HEADERS
                }, body)
                return response, raw.status == 200 and not any(
                    item.strip().lower() == "no-store"
                    for item in raw.headers.get("Cache-Control", "").split(",")
                )

        if deadline is None:
            return read()
        # DNS, TLS and a trickling header can outlast a socket inactivity timeout.
        # The worker owns only the response; it cannot commit late data or retry.
        future = Future()

        def worker():
            try:
                future.set_result(read())
            except Exception as exc:
                future.set_exception(exc)

        threading.Thread(target=worker, daemon=True).start()
        try:
            return future.result(timeout=max(0, deadline - time.monotonic()))
        except FutureTimeout:
            if future.done():
                return future.result()
            # Interrupt an active read. During DNS/TLS the worker will close
            # any eventual response without reading a body after the deadline.
            if active and active[0] is not None:
                try:
                    active[0].shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            raise FetchError(url, "SOURCE_TIMEOUT") from None

    def _get_hop(
        self, request_id: str, url: str, host: str, headers: dict[str, str], hop: int, max_bytes=None, deadline=None,
        allowance: RequestAllowance | None = None,
    ) -> str | tuple[FetchResponse, bool]:
        for attempt in range(1, self._max_attempts + 1):
            if allowance is not None and allowance.used >= allowance.limit:
                raise FetchError(url, "PAPER_REQUEST_LIMIT")
            try:
                self._pace(host, deadline)
            except FetchError as error:
                self._record(request_id, url, source="local", status=None, outcome="error", error=error.reason)
                raise FetchError(url, error.reason) from None
            if self._budget is not None:
                self._budget.before_http(host)
            if allowance is not None:
                allowance.used += 1
            started = time.monotonic()
            status, wait_hint = None, 0.0
            try:
                response, permits_cache = self._transfer(url, headers, max_bytes, deadline)
                status, body = response.status, response.body
            except FetchError as exc:
                self._record_network(request_id, url, hop, attempt, started, exc.status,
                                     outcome="error", error=exc.reason)
                raise
            except HTTPError as error:
                with closing(error):
                    status = error.code
                    location = error.headers.get("Location")
                    wait_hint = _retry_after(error.headers.get("Retry-After"))
                if status in _REDIRECTS and location:
                    self._record_network(request_id, url, hop, attempt, started, status, outcome="redirect")
                    return urljoin(url, location)
                reason, retryable = "http_error", status in _RETRYABLE
            except (OSError, http.client.HTTPException) as error:
                detail = error.reason if isinstance(error, URLError) else error
                reason, retryable = type(detail).__name__, True
            else:
                self._record_network(request_id, url, hop, attempt, started, status, outcome="ok", bytes=len(body))
                return response, permits_cache

            delay = max(wait_hint, self._backoff * (2 ** (attempt - 1)))
            retry = allowance is None and retryable and attempt < self._max_attempts and delay <= self._max_retry_wait
            if retryable and (retry or wait_hint):
                with self._lock:
                    self._next_start[host] = max(self._next_start[host], time.monotonic() + delay)
            self._record_network(request_id, url, hop, attempt, started, status, outcome="error",
                                 error=reason, retry_after_seconds=delay if retry else None)
            if not retry:
                raise FetchError(url, reason, status)
        raise AssertionError("Retry loop exited without a result")

    def _pace(self, host: str, deadline=None) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                remaining = self._next_start.get(host, now) - now
                if deadline is not None and now + max(remaining, 0) >= deadline:
                    raise FetchError(f"https://{host}", "SOURCE_TIMEOUT")
                if remaining <= 0:
                    self._next_start[host] = now + self._intervals.get(host, self._min_interval)
                    return
            # Bound the time of each sleep when a service reports a long Retry-After.
            if remaining > self._max_retry_wait and remaining > self._intervals.get(host, self._min_interval):
                raise FetchError(f"https://{host}", "retry_after_exceeds_limit")
            time.sleep(remaining)

    def _record_network(self, request_id, url, hop, attempt, started, status, **details):
        self._record(request_id, url, source="network", hop=hop, attempt=attempt, status=status,
                     elapsed_ms=round((time.monotonic() - started) * 1000), **details)

    def _record(self, request_id, url, **details):
        entry = {"at": datetime.now(timezone.utc).isoformat(), "request_id": request_id,
                 "method": "GET", "url": _public_url(url), **details}
        with self._lock, self._ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _origin_or_error(target: str, source: str) -> tuple[str, str, int]:
    try:
        return _origin(target)
    except ValueError:
        raise FetchError(source, "invalid_redirect") from None

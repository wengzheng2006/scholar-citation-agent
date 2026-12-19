"""One download clock per publication, shared by all routes and retries."""
import hashlib
import json
import math
import os
import time
import uuid

from .client import FetchClient, FetchError, RequestAllowance, request_key


def seconds(name, default):
    value = float(os.getenv(name, default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须为正的有限秒数")
    return value


class PaperFetch:
    def __init__(self, client, work, order, *, key="", family=None, structured=False, supplement=False):
        self.client = client
        self.started = time.monotonic()
        self.limit = seconds("SCHOLAR_PAPER_TIMEOUT", 45)
        self.source_limit = seconds("SCHOLAR_SOURCE_TIMEOUT", 15)
        self.allowance = None
        if supplement:
            self.limit = min(self.limit, 12)
            self.allowance = RequestAllowance(2)
        self.deadline = self.started + self.limit
        self.shared = client._shared if isinstance(client, FetchClient) else None
        # A changed permission set or API identity must not reuse a prior grant.
        scope = [work["id"], work["display_name"], sorted(order) if order is not None else None,
                 family, structured, key]
        self.paper = hashlib.sha256(json.dumps(scope, ensure_ascii=False).encode()).hexdigest()
        self.last = None
        self.expired = False

    def preferred(self):
        return self.shared.preferred(self.paper) if self.shared else None

    def get(self, url, **kwargs):
        now = time.monotonic()
        if now >= self.deadline:
            self.expired = True
            raise FetchError(url, "PAPER_TIMEOUT")
        if isinstance(self.client, FetchClient):
            source_limit = self.source_limit
            if self.allowance is not None:
                # Reserve half for fallback. The last route can use all remaining time.
                if not self.allowance.used:
                    source_limit = min(source_limit, self.limit / 2)
                kwargs["allowance"] = self.allowance
            kwargs["deadline"] = min(self.deadline, now + source_limit)
        try:
            response = self.client.get(url, **kwargs)
        except FetchError as exc:
            if time.monotonic() >= self.deadline:
                self.expired = True
                raise FetchError(url, "PAPER_TIMEOUT") from exc
            raise
        if time.monotonic() >= self.deadline:
            self.expired = True
            raise FetchError(url, "PAPER_TIMEOUT")
        if self.shared:
            self.last = request_key(url, kwargs.get("headers")), hashlib.sha256(response.body).hexdigest()
        return response

    def finish(self, result, cached=None):
        if self.allowance is not None:
            result["supplement_requests"] = self.allowance.used
        result["download_seconds"] = round(time.monotonic() - self.started, 3)
        if result.get("status") == "FULLTEXT":
            if cached:
                response = cached[1]
                self.client._record(uuid.uuid4().hex, response.url, source="cache", status=200,
                                    bytes=len(response.body), paper_source=True)
                result["attempts"][-1]["paper_source_hit"] = True
            elif self.shared and self.last:
                key, digest = self.last
                self.shared.remember(self.paper, key, result["source"], digest)
        elif self.expired or time.monotonic() >= self.deadline:
            result["reason"] = "PAPER_TIMEOUT"
        return result

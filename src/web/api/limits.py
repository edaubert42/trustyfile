"""
How much one caller may use: the rate limit, the analysis slots, the free analyses of the day.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import Request

from src.api_keys import FreeUse

# Analyses running at once, across all clients. Two: the container has a
# handful of vCPUs shared with the pages, and one analysis already fans out
# over 13 modules. Refusal is immediate (503 + Retry-After), not a queue.
MAX_CONCURRENT_ANALYSES = 2

# Per-key budget (per-client for the admin routes). Twenty calls a minute is
# enough for a script working through a folder, while keeping one caller
# from holding both slots for long. The monthly quota is a separate limit.
RATE_LIMIT = 20
RATE_WINDOW_S = 60


class SlidingWindowLimiter:
    """
    Per-key sliding-window counter: at most `limit` hits per `window_s` seconds.

    Owns nothing but its table, and takes `now` as a parameter so tests can
    move time. Thread-safe, because FastAPI serves requests from several
    threads/tasks and each consults the one shared limiter.

    Example:
        >>> limiter = SlidingWindowLimiter(limit=2, window_s=60)
        >>> [limiter.allow("c", now=t) for t in (0.0, 1.0, 2.0)]
        [True, True, False]
        >>> limiter.retry_after("c", now=2.0)
        58
    """

    def __init__(self, limit: int, window_s: float):
        self.limit = limit
        self.window_s = window_s
        # key -> timestamps of the hits still inside the window, oldest first
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        """Drop hits older than the window, and keys left with none — a public
        endpoint sees many one-off clients, so the table must not only grow."""
        cutoff = now - self.window_s
        for key in list(self._hits):
            hits = self._hits[key]
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if not hits:
                del self._hits[key]

    def allow(self, key: str, now: float | None = None) -> bool:
        """Record a hit for `key` and say whether it was within budget."""
        now = time.monotonic() if now is None else now
        with self._lock:
            self._prune(now)
            hits = self._hits.setdefault(key, deque())
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True

    def retry_after(self, key: str, now: float | None = None) -> int:
        """Whole seconds until the oldest hit leaves the window (at least 1)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits.get(key)
            if not hits:
                return 1
            return max(1, math.ceil(hits[0] + self.window_s - now))


# One of each per process, shared by every route and by the website; the tests replace what they hold.
_limiter = SlidingWindowLimiter(limit=RATE_LIMIT, window_s=RATE_WINDOW_S)
_analysis_slots = threading.BoundedSemaphore(MAX_CONCURRENT_ANALYSES)
free_use = FreeUse()


@contextmanager
def analysis_slot(timeout: float) -> Iterator[None]:
    """
    Hold one analysis slot for a `with` block, waiting up to `timeout` seconds.

    For the uploads (src/web/pages/upload.py), which share the slots with this API:
    a person uploading is better served by a short wait than by a refusal.

    Raises:
        TimeoutError: no slot became free in time.
    """
    if not _analysis_slots.acquire(timeout=timeout):
        raise TimeoutError("no analysis slot became free")
    try:
        yield
    finally:
        _analysis_slots.release()


def client_key(request: Request) -> str:
    """
    Who is calling, for the rate limit and the free plan.

    Behind Caddy every connection comes from 127.0.0.1. In production the
    client is X-Real-IP, which Railway's edge sets itself. Elsewhere it is the
    first address in X-Forwarded-For (Caddy forwards the edge's header — see
    `trusted_proxies` in the Caddyfile), which a caller can forge; the
    concurrency cap, not this, is what protects the container. Without either
    header (local runs, tests) the peer address is used.
    """
    if real_ip := request.headers.get("x-real-ip"):
        return real_ip.strip()
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"

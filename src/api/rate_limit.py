"""Lightweight in-memory sliding-window rate limiter for tunnel-exposed endpoints."""

from __future__ import annotations

from collections import defaultdict, deque
import threading
import time

from fastapi import HTTPException, Request


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _client_key(self, request: Request) -> str:
        # The supervised origin disables proxy headers. Tunnel clients share the origin budget.
        if request.client and request.client.host:
            return request.client.host
        return "unknown"

    def check(self, request: Request) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        key = self._client_key(request)

        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                raise HTTPException(
                    status_code=429,
                    detail="Too many requests. Please wait a moment before trying again.",
                )

            bucket.append(now)

            # Periodic cleanup to keep memory bounded.
            if len(self._hits) > 1000:
                stale = [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]
                for k in stale:
                    del self._hits[k]

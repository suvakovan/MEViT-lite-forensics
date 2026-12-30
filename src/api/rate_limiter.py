"""Thread-safe sliding-window rate limiter & bounded CPU inference slot manager."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import threading
import time
from typing import Iterator

from src.api.errors import APIError


class SlidingWindowRateLimiter:
    """In-memory per-identity sliding-window limiter (default: 60s window)."""

    def __init__(self, limit_per_window: int, window_seconds: float = 60.0) -> None:
        self.limit = max(1, int(limit_per_window))
        self.window = float(window_seconds)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, identity: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            q = self._buckets.get(identity)
            if q is None:
                q = deque()
                self._buckets[identity] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.limit:
                retry_after = max(1, int(self.window - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


class BoundedInferenceQueue:
    """Limits concurrent CPU inference and queue depth; slot stays held until work finishes."""

    def __init__(self, max_concurrent: int = 1, max_queue: int = 4) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self.max_queue = max(0, int(max_queue))
        self._lock = threading.Lock()
        self._active = 0
        self._waiting = 0
        self._cond = threading.Condition(self._lock)

    @contextmanager
    def slot(self, timeout_seconds: float = 60.0) -> Iterator[None]:
        deadline = time.monotonic() + float(timeout_seconds)
        with self._cond:
            if self._active >= self.max_concurrent:
                if self._waiting >= self.max_queue:
                    raise APIError(
                        503,
                        "CAPACITY_EXHAUSTED",
                        "CPU inference queue is full. Retry shortly.",
                        headers={"Retry-After": "2"},
                    )
                self._waiting += 1
                try:
                    while self._active >= self.max_concurrent:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise APIError(
                                504,
                                "INFERENCE_TIMEOUT",
                                "Timed out waiting for CPU inference capacity.",
                            )
                        self._cond.wait(timeout=remaining)
                finally:
                    self._waiting -= 1
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                self._cond.notify()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"active": self._active, "waiting": self._waiting}

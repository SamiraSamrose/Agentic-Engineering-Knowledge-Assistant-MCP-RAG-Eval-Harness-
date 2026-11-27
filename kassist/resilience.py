"""Production primitives: circuit breaker, LRU cache, stage timeouts, bounded retries with a retry budget."""
from __future__ import annotations

import concurrent.futures as cf
import contextvars
import random
import threading
import time
from collections import OrderedDict
from typing import Callable, Optional

from .metrics import METRICS


class CircuitBreaker:
    """Opens after `threshold` consecutive failures; half-opens (one probe allowed) after `cooldown_s`."""

    def __init__(self, threshold: int = 5, cooldown_s: float = 15.0, clock: Callable[[], float] = time.monotonic):
        self.threshold, self.cooldown_s, self.clock = threshold, cooldown_s, clock
        self.failures = 0
        self.opened_at: Optional[float] = None
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            if self.opened_at is None:
                return True
            return self.clock() - self.opened_at >= self.cooldown_s

    @property
    def is_open(self) -> bool:
        return not self.allow()

    def record_success(self) -> None:
        with self._lock:
            self.failures, self.opened_at = 0, None

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.threshold:
                self.opened_at = self.clock()


class LRUCache:
    def __init__(self, capacity: int = 1024):
        self.capacity = capacity
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                self.hits += 1
                return self._d[key]
            self.misses += 1
            return None

    def put(self, key, value) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.capacity:
                self._d.popitem(last=False)


# ----------------------------------------------------------------------------------------------------------------------
# Stage timeouts
# ----------------------------------------------------------------------------------------------------------------------
class StageTimeout(TimeoutError):
    """Raised when a pipeline stage exceeds its time budget."""


_EXEC = cf.ThreadPoolExecutor(max_workers=32, thread_name_prefix="ka-stage")


def run_with_timeout(fn: Callable[[], object], timeout_s: float, stage: str = "stage"):
    """Run `fn` on the stage pool and wait at most `timeout_s`. The request context (request_id) is propagated.
    A timed-out call is abandoned (its worker finishes in the background); an exception raised by `fn` itself,
    including its own TimeoutError, is re-raised unchanged."""
    ctx = contextvars.copy_context()
    fut = _EXEC.submit(ctx.run, fn)
    try:
        return fut.result(timeout=timeout_s)
    except TimeoutError as e:
        if fut.done():  # fn raised its own TimeoutError
            raise
        fut.cancel()
        METRICS.inc("ka_stage_timeouts_total", stage=stage)
        raise StageTimeout(f"{stage} exceeded {timeout_s:.2f}s") from e


# ----------------------------------------------------------------------------------------------------------------------
# Bounded retries
# ----------------------------------------------------------------------------------------------------------------------
RETRYABLE_CODES = frozenset({429, 503})
_RETRYABLE_NAMES = ("ResourceExhausted", "ServiceUnavailable", "TooManyRequests")


def is_retryable(exc: BaseException) -> bool:
    """Retry only throttling / unavailability (HTTP 429 / 503 or the equivalent google-api exception classes)."""
    for attr in ("code", "status_code", "status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int) and v in RETRYABLE_CODES:
            return True
    return type(exc).__name__ in _RETRYABLE_NAMES


class RetryBudget:
    """Caps retries at `ratio` of observed requests (with a small floor so a cold process can still retry)."""

    def __init__(self, ratio: float = 0.10, min_retries: int = 3):
        self.ratio, self.min_retries = ratio, min_retries
        self.requests = self.retries = 0
        self._lock = threading.Lock()

    def note_request(self) -> None:
        with self._lock:
            self.requests += 1

    def allow_retry(self) -> bool:
        with self._lock:
            if self.retries < max(self.min_retries, self.ratio * self.requests):
                self.retries += 1
                return True
            return False


def retry_call(fn: Callable[[], object], *, budget: RetryBudget, max_retries: int = 1, base_delay_s: float = 0.2,
               jitter: float = 0.5, stage: str = "call", sleep: Callable[[float], None] = time.sleep,
               retryable: Callable[[BaseException], bool] = is_retryable):
    """Call `fn`; on a retryable error retry up to `max_retries` times with jittered exponential backoff,
    as long as the shared retry budget allows."""
    budget.note_request()
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if attempt >= max_retries or not retryable(e) or not budget.allow_retry():
                raise
            attempt += 1
            METRICS.inc("ka_retries_total", stage=stage)
            sleep(base_delay_s * (2 ** (attempt - 1)) * (1 + jitter * random.random()))

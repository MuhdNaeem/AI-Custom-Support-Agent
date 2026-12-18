"""Retry and transient-error helpers for resilient Gemini API calls."""

from collections.abc import Callable
import random
import time
from typing import TypeVar

from google.genai import errors as genai_errors

T = TypeVar("T")

RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
RETRYABLE_MESSAGE_HINTS = (
    "high demand",
    "temporarily unavailable",
    "unavailable",
    "overloaded",
    "rate limit",
    "resource exhausted",
    "timed out",
    "timeout",
    "connection reset",
)


def is_retryable_error(exc: Exception) -> bool:
    """Return True if an exception represents a transient network or upstream LLM error."""
    msg = str(getattr(exc, "message", "") or exc).lower()
    # Daily quota exhaustion will not recover in seconds — fail fast to error_fallback.
    if "exceeded your current quota" in msg or "per day" in msg:
        return False

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in RETRYABLE_HTTP_CODES:
            return True
        return any(hint in msg for hint in RETRYABLE_MESSAGE_HINTS)

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    return any(hint in msg for hint in RETRYABLE_MESSAGE_HINTS)


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 2,
    base_delay: float = 0.5,
    max_delay: float = 4.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[T, int]:
    """Execute `fn` with exponential backoff on transient failures.

    Returns `(result, retries_used)` on success, or re-raises the final exception.
    """
    attempts = max(1, max_attempts)
    retries_used = 0

    for attempt in range(1, attempts + 1):
        try:
            return fn(), retries_used
        except Exception as exc:
            if attempt >= attempts or not is_retryable_error(exc):
                raise
            retries_used += 1
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            jitter = random.uniform(0.0, delay * 0.25)
            sleep_fn(delay + jitter)

    raise RuntimeError("Retry loop exited unexpectedly.")

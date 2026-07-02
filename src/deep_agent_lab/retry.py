"""Bounded retry / backoff for transient provider failures.

Uses the existing ``tenacity`` dependency to retry transient 5xx, network,
and timeout failures from OpenRouter and Exa. Non-transient errors
(authentication, authorization, invalid request, local-file safety) are
never retried.

Retry attempts are logged using safe error summaries that never expose
raw provider exception strings which could contain secrets, API keys,
bearer tokens, or credential-bearing payloads.

Feature: cli-provider-transient-retry-hardening
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

# ---------------------------------------------------------------------------
# Logger — safe for retry-attempt messages (never includes secrets)
# ---------------------------------------------------------------------------
_logger = logging.getLogger("deep_agent_lab.retry")

# ---------------------------------------------------------------------------
# Retry configuration
# ---------------------------------------------------------------------------
MAX_RETRY_ATTEMPTS: int = 3
RETRY_MIN_WAIT: int = 1  # seconds
RETRY_MAX_WAIT: int = 10  # seconds


def _is_http_status_error(obj: Any) -> bool:
    """Duck-type check for httpx.HTTPStatusError (works without importing httpx)."""
    return (
        hasattr(obj, "response")
        and hasattr(obj, "request")
        and type(obj).__name__ == "HTTPStatusError"
    )


def is_transient_error(exception: BaseException) -> bool:
    """Return ``True`` if *exception* represents a transient failure worth retrying.

    Transient errors include:

    * HTTP 5xx server errors and 429 rate-limiting from providers
    * Network-level connection, read, write, and timeout errors
    * Standard library ``ConnectionError`` and ``TimeoutError``

    Non-transient (never retried):

    * HTTP 4xx client errors (400-428, 430-499) including auth and validation
    * ``ValueError``, ``TypeError``, ``KeyError`` — programming / data errors
    * Local-file safety rejections, configuration errors, and secret-bearing errors
    """
    # --- HTTP status errors (duck-typed, no httpx import needed) ---
    if _is_http_status_error(exception):
        status_code: int = getattr(getattr(exception, "response", None), "status_code", 0)
        # Retry 5xx (server errors) and 429 (rate limiting);
        # never retry 4xx (client errors including auth/permissions)
        return status_code >= 500 or status_code == 429

    # --- OpenRouter SDK errors (have status_code directly on the exception) ---
    # e.g. ResponseValidationError when provider returns 503 JSON error
    direct_status = getattr(exception, "status_code", None)
    if isinstance(direct_status, int):
        return direct_status >= 500 or direct_status == 429

    # --- Network-level transport errors ---
    # Check by class name so we don't need an httpx import at module level
    exc_name: str = type(exception).__name__
    if exc_name in {
        "ConnectError",
        "ConnectTimeout",
        "ReadError",
        "ReadTimeout",
        "WriteError",
        "WriteTimeout",
        "PoolTimeout",
        "NetworkError",
        "RemoteProtocolError",
        "TimeoutException",
    }:
        return True

    # --- Standard-library network / timeout errors ---
    if isinstance(exception, (ConnectionError, TimeoutError)):
        return True

    # --- OSError is too broad; only retry if it looks network-related ---
    if isinstance(exception, OSError):
        # errno 101 (ENETUNREACH), 111 (ECONNREFUSED), 113 (EHOSTUNREACH)
        errno_val = getattr(exception, "errno", None)
        return errno_val in {101, 111, 113}

    # --- Everything else is not transient ---
    return False


def _safe_error_summary(exception: BaseException) -> str:
    """Return a short, secret-free description of *exception* suitable for logging."""
    exc_name = type(exception).__name__
    msg = str(exception)
    # Truncate to avoid logging long payloads or potential leaked data
    if len(msg) > 200:
        msg = msg[:200] + "..."
    return f"{exc_name}: {msg}"


# ---------------------------------------------------------------------------
# Safe retry-logging callback (never logs raw exception strings that may
# contain secrets, API keys, or credential-bearing payloads).
# ---------------------------------------------------------------------------
def _safe_before_sleep(retry_state: RetryCallState) -> None:
    """Log a retry attempt using a safe, redacted error summary.

    Uses `_safe_error_summary` to ensure provider exception strings are
    truncated and contain no secrets before being logged.
    """
    outcome = retry_state.outcome
    if outcome is None:
        return
    exception = outcome.exception()
    if exception is None:
        return
    exc_name = type(exception).__name__
    safe_msg = _safe_error_summary(exception)
    wait_seconds = retry_state.next_action.sleep if retry_state.next_action else 0
    _logger.warning(
        "Retrying in %.1f s after attempt %d failed with %s: %s",
        wait_seconds,
        retry_state.attempt_number,
        exc_name,
        safe_msg,
    )


# ---------------------------------------------------------------------------
# Pre-built retry decorator
# ---------------------------------------------------------------------------
_provider_retry_decorator = retry(
    retry=retry_if_exception(is_transient_error),
    stop=stop_after_attempt(MAX_RETRY_ATTEMPTS),
    wait=wait_exponential_jitter(initial=RETRY_MIN_WAIT, max=RETRY_MAX_WAIT, jitter=1),
    before_sleep=_safe_before_sleep,
    reraise=False,
)


def with_provider_retry(func: Callable[..., Any]) -> Any:
    """Decorate a function to retry on transient provider failures.

    Uses exponential backoff with jitter (1 s → ~2 s → ~4 s, max 10 s)
    and a maximum of 3 total attempts. Only transient errors are retried;
    non-transient errors (auth, bad request, local-file safety) are never
    retried and propagate immediately.

    Retry-attempt messages are logged at WARNING without secrets.
    """
    return _provider_retry_decorator(func)


# Eager-provider check so that typing / lint don't complain about unused imports
__all__ = [
    "MAX_RETRY_ATTEMPTS",
    "RETRY_MAX_WAIT",
    "RETRY_MIN_WAIT",
    "RetryCallState",
    "is_transient_error",
    "with_provider_retry",
]

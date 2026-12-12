"""在线上游调用的有限退避策略。调用方负责确认操作可以重试。"""

from __future__ import annotations

import logging
import math
import random
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from itertools import count
from typing import Callable, TypeVar

import httpx
from requests import exceptions as requests_errors

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
_INITIAL_DELAY = 0.5
_MAX_RETRY_WAIT = 5.0
_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504, 529}
_PERMANENT_QUOTA_CODES = {"insufficient_quota", "billing_hard_limit_reached"}
_TRANSPORT_ERRORS = (
    TimeoutError,
    ConnectionError,
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    requests_errors.Timeout,
    requests_errors.ConnectionError,
    requests_errors.ChunkedEncodingError,
)

T = TypeVar("T")


def _headers(error: Exception):
    response = getattr(error, "response", None)
    return getattr(response, "headers", None) or getattr(error, "headers", None) or {}


def is_transient_error(error: Exception) -> bool:
    response = getattr(error, "response", None)
    code = getattr(error, "code", None)
    status = (
        getattr(response, "status_code", None)
        or getattr(error, "status_code", None)
        or getattr(error, "http_status", None)
        or (code if isinstance(code, int) else None)
    )
    if status is not None:
        return status in _TRANSIENT_STATUS_CODES
    if isinstance(error, requests_errors.SSLError):
        return False
    if isinstance(error, _TRANSPORT_ERRORS):
        return True
    # OpenAI、Anthropic 等 SDK 会把底层传输异常包装在 cause 中。
    cause = error.__cause__
    return isinstance(cause, Exception) and is_transient_error(cause)


def _retry_after(headers) -> float:
    raw = headers.get("retry-after-ms")
    if raw is not None:
        try:
            milliseconds = float(raw)
            if math.isfinite(milliseconds) and milliseconds >= 0:
                return milliseconds / 1000
        except (TypeError, ValueError):
            pass

    raw = headers.get("retry-after")
    if raw is None:
        return 0.0
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(raw)
            seconds = (date - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return 0.0
    return max(0.0, seconds) if math.isfinite(seconds) else 0.0


def retry_delay(error: Exception, attempt: int, operation: str) -> float | None:
    """给出本次等待秒数。None 表示由调用方保留原异常。"""
    if attempt >= MAX_ATTEMPTS or not is_transient_error(error):
        return None
    code = getattr(error, "code", None)
    if isinstance(code, str) and code in _PERMANENT_QUOTA_CODES:
        return None

    headers = {key.lower(): value for key, value in _headers(error).items()}
    if headers.get("x-should-retry", "").lower() == "false":
        return None
    retry_after = _retry_after(headers)
    if retry_after > _MAX_RETRY_WAIT:
        return None
    backoff = _INITIAL_DELAY * 2 ** (attempt - 1)
    delay = min(_MAX_RETRY_WAIT, retry_after + random.uniform(backoff / 2, backoff))

    log.warning(
        "operation=%s retry_attempt=%d/%d delay=%.2fs error=%s",
        operation, attempt + 1, MAX_ATTEMPTS, delay, type(error).__name__,
    )
    return delay


def call_with_retry(operation: str, call: Callable[[], T]) -> T:
    for attempt in count(1):
        try:
            return call()
        except Exception as error:
            delay = retry_delay(error, attempt, operation)
            if delay is None:
                raise
            time.sleep(delay)

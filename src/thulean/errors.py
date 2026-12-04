"""Typed exceptions raised by the Thulean Python SDK."""

from __future__ import annotations

import httpx


class ThuleanError(Exception):
    """Base exception for all Thulean SDK errors."""


class TableError(ThuleanError, ValueError):
    """Raised when an input table cannot be encoded into Apache Arrow IPC."""


class NotFittedError(ThuleanError, ValueError):
    """Raised when ``predict`` / ``predict_proba`` / ``score`` is called before ``fit``."""


class APIError(ThuleanError):
    """Raised when the Thulean API returns a non-2xx HTTP status code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        error_type: str | None = None,
        request_id: str | None = None,
        response: httpx.Response | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.request_id = request_id
        self.response = response


class AuthenticationError(APIError):
    """Raised on HTTP 401/403 (missing, invalid, revoked, or unapproved API key)."""


class RateLimitError(APIError):
    """Raised on HTTP 429 when daily row quota, daily request cap, or RPM burst is exceeded."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 429,
        error_type: str | None = None,
        request_id: str | None = None,
        response: httpx.Response | None = None,
        retry_after: float | None = None,
        rows_remaining: int | None = None,
        requests_remaining: int | None = None,
        reset_at: int | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_type=error_type,
            request_id=request_id,
            response=response,
        )
        self.retry_after = retry_after
        self.rows_remaining = rows_remaining
        self.requests_remaining = requests_remaining
        self.reset_at = reset_at


def _parse_optional_int(raw: str | None) -> int | None:
    if not raw or raw.lower() == "unlimited":
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_optional_float(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def raise_for_response(resp: httpx.Response) -> None:
    """Inspect an HTTP response and raise a typed ``ThuleanError`` on non-2xx status codes."""
    if 200 <= resp.status_code < 300:
        return

    detail = f"HTTP {resp.status_code}"
    error_type: str | None = None
    try:
        body = resp.json()
        if isinstance(body, dict):
            if isinstance(body.get("detail"), str):
                detail = body["detail"]
            elif "detail" in body:
                detail = str(body["detail"])
            if isinstance(body.get("error_type"), str):
                error_type = body["error_type"]
    except Exception:
        text = resp.text.strip()
        if text:
            detail = text[:400]

    request_id = resp.headers.get("x-request-id")

    if resp.status_code in (401, 403):
        raise AuthenticationError(
            detail,
            status_code=resp.status_code,
            error_type=error_type,
            request_id=request_id,
            response=resp,
        )

    if resp.status_code == 429:
        raise RateLimitError(
            detail,
            status_code=resp.status_code,
            error_type=error_type,
            request_id=request_id,
            response=resp,
            retry_after=_parse_optional_float(resp.headers.get("retry-after")),
            rows_remaining=_parse_optional_int(resp.headers.get("x-ratelimit-rows-remaining")),
            requests_remaining=_parse_optional_int(
                resp.headers.get("x-ratelimit-requests-remaining")
            ),
            reset_at=_parse_optional_int(resp.headers.get("x-ratelimit-rows-reset")),
        )

    raise APIError(
        detail,
        status_code=resp.status_code,
        error_type=error_type,
        request_id=request_id,
        response=resp,
    )

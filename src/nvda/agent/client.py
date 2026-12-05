"""HTTP client for the instructor API (docs/SPEC.md shared integration contract).

- ``MARKET_API_URL`` is a base URL without ``/v1``; every request carries
  ``Authorization: Bearer <token>``; POSTs carry ``Content-Type: application/json``.
- Transient failures (network errors, 503, 429, 502/504) are retried, honouring
  ``Retry-After``, but never past the event deadline (minus a safety margin).
- 401/403 -> ``ConfigurationError``; 422/413 -> ``ContractError``; 409 -> ``ConflictError``.
  These are never retried.
- The token is never logged, never part of ``repr`` or exception messages.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from nvda.policy import SERVING

log = logging.getLogger("nvda.client")
TRANSIENT_STATUS = {429, 502, 503, 504}
MAX_BACKOFF = 5.0


class ApiError(Exception):
    def __init__(self, status: int | None, error_code: str | None, message: str):
        super().__init__(f"HTTP {status} {error_code}: {message}")
        self.status, self.error_code, self.message = status, error_code, message


class ConfigurationError(ApiError):
    """401/403: bad token or identity/session mismatch. Fix configuration; do not retry."""


class ContractError(ApiError):
    """422/413: our payload violates the contract. Do not retry the same payload."""


class ConflictError(ApiError):
    """409: event closed/stale or a conflicting duplicate."""


class TransientError(ApiError):
    """Retries exhausted or the deadline reached on a transient failure."""


@dataclass
class ApiResponse:
    status: int
    body: Any
    attempts: int
    history: list[dict[str, Any]] = field(default_factory=list)


AttemptHook = Callable[[int, int | None, Any, str | None], None]


class MarketClient:
    def __init__(self, base_url: str, token: str, *, timeout: float = 10.0,
                 http: httpx.Client | None = None, max_attempts: int = 5,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.time):
        self._base = base_url.rstrip("/") + "/v1"
        self._token = token
        self._http = http or httpx.Client(timeout=timeout)
        self.max_attempts, self._sleep, self._clock = max_attempts, sleep, clock

    def __repr__(self) -> str:
        return f"MarketClient(base={self._base!r}, token=***)"

    # --- public API -----------------------------------------------------------------
    def get_session(self, deadline: float | None = None) -> dict[str, Any]:
        return self._request("GET", "/session", deadline=deadline).body

    def get_bars(self, limit: int, deadline: float | None = None) -> ApiResponse:
        return self._request("GET", "/bars", params={"limit": limit}, deadline=deadline)

    def post_prediction(self, payload: dict[str, Any], deadline: float | None = None,
                        on_attempt: AttemptHook | None = None) -> ApiResponse:
        return self._request("POST", "/predictions", json=payload, deadline=deadline,
                             on_attempt=on_attempt)

    def post_agent_event(self, payload: dict[str, Any], deadline: float | None = None,
                         on_attempt: AttemptHook | None = None) -> ApiResponse:
        return self._request("POST", "/agent-events", json=payload, deadline=deadline,
                             on_attempt=on_attempt)

    # --- core -----------------------------------------------------------------------
    def _request(self, method: str, path: str, *, params: dict | None = None,
                 json: Any = None, deadline: float | None = None,
                 on_attempt: AttemptHook | None = None) -> ApiResponse:
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}
        if method == "POST":
            headers["Content-Type"] = "application/json"
        stop_at = None if deadline is None else deadline - SERVING.submit_deadline_margin_seconds
        history: list[dict[str, Any]] = []
        attempt = 0
        while True:
            attempt += 1
            status, body, error, retry_after = None, None, None, None
            try:
                resp = self._http.request(method, self._base + path, params=params,
                                          json=json, headers=headers)
                status = resp.status_code
                try:
                    body = resp.json()
                except ValueError:
                    body = None
                retry_after = _retry_after(resp.headers.get("Retry-After"))
            except httpx.TransportError as exc:
                error = f"{type(exc).__name__}"
            history.append({"attempt_no": attempt, "http_status": status, "error": error})
            if on_attempt:
                on_attempt(attempt, status, body, error)
            log.info("%s %s attempt=%d status=%s error=%s", method, path, attempt, status, error)

            if status is not None and 200 <= status < 300:
                return ApiResponse(status, body, attempt, history)
            if status is not None and status not in TRANSIENT_STATUS:
                raise _typed(status, body)

            delay = retry_after if retry_after is not None else min(0.5 * 2 ** (attempt - 1),
                                                                    MAX_BACKOFF)
            out_of_time = stop_at is not None and self._clock() + delay >= stop_at
            if attempt >= self.max_attempts or out_of_time:
                code = (body or {}).get("error_code") if isinstance(body, dict) else None
                raise TransientError(status, code or error,
                                     f"gave up after {attempt} attempts"
                                     + (" (deadline)" if out_of_time else ""))
            self._sleep(delay)


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None  # HTTP-date form not used by the contract; fall back to backoff


def _typed(status: int, body: Any) -> ApiError:
    code = body.get("error_code") if isinstance(body, dict) else None
    msg = body.get("message", "") if isinstance(body, dict) else ""
    if status in (401, 403):
        return ConfigurationError(status, code, msg)
    if status in (413, 422):
        return ContractError(status, code, msg)
    if status == 409:
        return ConflictError(status, code, msg)
    return ApiError(status, code, msg)

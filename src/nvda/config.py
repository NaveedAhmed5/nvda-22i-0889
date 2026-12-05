"""Runtime settings loaded from environment variables.

Only *connection / deployment* settings live here. Decision criteria (drift
thresholds, quality gate, cooldowns, ...) are frozen code constants in
``nvda.policy`` and are deliberately NOT readable from the environment, so a
runtime ``.env`` cannot change them during replay.

Rules (see docs/SPEC.md "Required runtime configuration"):
- ``ROLL_NO`` is kept as a string exactly as given (leading zeros preserved).
- ``DATA_MODE=offline`` starts without central credentials and never keeps them,
  so offline code has nothing to contact the instructor API with.
- ``DATA_MODE=replay`` requires ``ROLL_NO``, ``MARKET_API_URL``,
  ``MARKET_API_TOKEN`` and ``SESSION_ID`` and fails with one clear error that
  lists every missing/invalid key.
- ``POLL_SECONDS`` must be a positive finite number; ``BARS_LIMIT`` an integer
  in [1, 1500].
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

BARS_LIMIT_MIN = 1
BARS_LIMIT_MAX = 1500

DEFAULT_DATASET_PATH = "/data/nvda.csv"
DEFAULT_EVIDENCE_PATH = "/evidence"
DEFAULT_STATE_PATH = "/state"
DEFAULT_POLL_SECONDS = 5.0
DEFAULT_BARS_LIMIT = 750

REPLAY_REQUIRED_KEYS = ("ROLL_NO", "MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID")


class ConfigError(ValueError):
    """Raised when the environment does not describe a runnable configuration."""


class DataMode(StrEnum):
    OFFLINE = "offline"
    REPLAY = "replay"


@dataclass(frozen=True)
class Settings:
    roll_no: str | None
    data_mode: DataMode
    dataset_path: str
    market_api_url: str | None
    market_api_token: str | None = field(repr=False)
    session_id: str | None
    poll_seconds: float
    bars_limit: int
    evidence_path: str
    state_path: str
    slack_webhook_url: str | None = field(repr=False)
    mlflow_tracking_uri: str | None

    @property
    def is_replay(self) -> bool:
        return self.data_mode is DataMode.REPLAY

    def redacted(self) -> dict[str, Any]:
        """Settings safe to log, expose or write to evidence (no secrets)."""
        return {
            "roll_no": self.roll_no,
            "data_mode": self.data_mode.value,
            "dataset_path": self.dataset_path,
            "market_api_url": self.market_api_url,
            "market_api_token": "***" if self.market_api_token else None,
            "session_id": self.session_id,
            "poll_seconds": self.poll_seconds,
            "bars_limit": self.bars_limit,
            "evidence_path": self.evidence_path,
            "state_path": self.state_path,
            "slack_webhook_url": "***" if self.slack_webhook_url else None,
            "mlflow_tracking_uri": self.mlflow_tracking_uri,
        }


def _get(env: Mapping[str, str], key: str) -> str | None:
    """Return the stripped value, treating unset and blank as missing."""
    raw = env.get(key)
    if raw is None:
        return None
    value = raw.strip()
    return value or None


def _normalize_base_url(url: str) -> str:
    """MARKET_API_URL is a base URL *without* /v1; tolerate a trailing slash or /v1."""
    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")].rstrip("/")
    return base


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build validated ``Settings`` from ``env`` (defaults to ``os.environ``).

    All problems are collected and reported together in a single ``ConfigError``.
    """
    env = os.environ if env is None else env
    errors: list[str] = []

    # DATA_MODE
    mode_raw = (_get(env, "DATA_MODE") or DataMode.OFFLINE.value).lower()
    try:
        mode = DataMode(mode_raw)
    except ValueError:
        errors.append(f"DATA_MODE must be 'offline' or 'replay', got {mode_raw!r}")
        mode = DataMode.OFFLINE

    # ROLL_NO: string as-is (never int()), leading zeros preserved.
    roll_no = _get(env, "ROLL_NO")
    if roll_no is not None and len(roll_no) > 64:
        errors.append("ROLL_NO must be at most 64 characters")

    # POLL_SECONDS
    poll_raw = _get(env, "POLL_SECONDS")
    poll_seconds = DEFAULT_POLL_SECONDS
    if poll_raw is not None:
        try:
            poll_seconds = float(poll_raw)
        except ValueError:
            errors.append(f"POLL_SECONDS must be a positive number, got {poll_raw!r}")
        else:
            if not math.isfinite(poll_seconds) or poll_seconds <= 0:
                errors.append(f"POLL_SECONDS must be a positive number, got {poll_raw!r}")

    # BARS_LIMIT: strict integer in [1, 1500] (no "7.5", no "1e3").
    bars_raw = _get(env, "BARS_LIMIT")
    bars_limit = DEFAULT_BARS_LIMIT
    if bars_raw is not None:
        try:
            bars_limit = int(bars_raw, 10)
        except ValueError:
            errors.append(
                f"BARS_LIMIT must be an integer in [{BARS_LIMIT_MIN}, {BARS_LIMIT_MAX}], "
                f"got {bars_raw!r}"
            )
        else:
            if not BARS_LIMIT_MIN <= bars_limit <= BARS_LIMIT_MAX:
                errors.append(
                    f"BARS_LIMIT must be an integer in [{BARS_LIMIT_MIN}, {BARS_LIMIT_MAX}], "
                    f"got {bars_limit}"
                )

    # Central API connection: only kept in replay mode.
    market_api_url = _get(env, "MARKET_API_URL")
    market_api_token = _get(env, "MARKET_API_TOKEN")
    session_id = _get(env, "SESSION_ID")

    if mode is DataMode.REPLAY:
        present = {
            "ROLL_NO": roll_no,
            "MARKET_API_URL": market_api_url,
            "MARKET_API_TOKEN": market_api_token,
            "SESSION_ID": session_id,
        }
        missing = [k for k in REPLAY_REQUIRED_KEYS if present[k] is None]
        if missing:
            errors.append(
                "DATA_MODE=replay requires " + ", ".join(missing)
                + " to be set (instructor-supplied .env)"
            )
        if market_api_url is not None:
            if not market_api_url.lower().startswith(("http://", "https://")):
                errors.append(
                    f"MARKET_API_URL must start with http:// or https://, got {market_api_url!r}"
                )
            else:
                market_api_url = _normalize_base_url(market_api_url)
    else:
        # Offline must never contact the central API: drop anything provided.
        market_api_url = market_api_token = session_id = None

    if errors:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))

    return Settings(
        roll_no=roll_no,
        data_mode=mode,
        dataset_path=_get(env, "DATASET_PATH") or DEFAULT_DATASET_PATH,
        market_api_url=market_api_url,
        market_api_token=market_api_token,
        session_id=session_id,
        poll_seconds=poll_seconds,
        bars_limit=bars_limit,
        evidence_path=_get(env, "EVIDENCE_PATH") or DEFAULT_EVIDENCE_PATH,
        state_path=_get(env, "STATE_PATH") or DEFAULT_STATE_PATH,
        slack_webhook_url=_get(env, "SLACK_WEBHOOK_URL"),
        mlflow_tracking_uri=_get(env, "MLFLOW_TRACKING_URI"),
    )


__all__ = [
    "BARS_LIMIT_MAX",
    "BARS_LIMIT_MIN",
    "ConfigError",
    "DataMode",
    "Settings",
    "load_settings",
]

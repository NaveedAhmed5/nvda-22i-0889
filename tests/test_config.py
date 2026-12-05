"""Smoke tests for runtime configuration (src/nvda/config.py)."""

from __future__ import annotations

import pytest

from nvda.config import (
    BARS_LIMIT_MAX,
    BARS_LIMIT_MIN,
    ConfigError,
    DataMode,
    load_settings,
)

REPLAY_ENV = {
    "ROLL_NO": "22I-0123",
    "DATA_MODE": "replay",
    "MARKET_API_URL": "https://market.example.test",
    "MARKET_API_TOKEN": "s3cret-token",
    "SESSION_ID": "demo-01",
}


# --- offline -----------------------------------------------------------------


def test_offline_starts_without_any_credentials():
    s = load_settings({"DATA_MODE": "offline"})
    assert s.data_mode is DataMode.OFFLINE
    assert not s.is_replay
    assert s.market_api_url is None
    assert s.market_api_token is None
    assert s.session_id is None


def test_empty_environment_defaults_to_offline():
    s = load_settings({})
    assert s.data_mode is DataMode.OFFLINE
    assert s.bars_limit == 750
    assert s.poll_seconds == 5.0
    assert s.dataset_path == "/data/nvda.csv"
    assert s.evidence_path == "/evidence"


def test_offline_with_blank_credentials_like_env_example():
    env = {
        "ROLL_NO": "22I-0123",
        "DATA_MODE": "offline",
        "MARKET_API_URL": "",
        "MARKET_API_TOKEN": "",
        "SESSION_ID": "   ",
    }
    s = load_settings(env)
    assert s.data_mode is DataMode.OFFLINE
    assert s.session_id is None


def test_offline_drops_central_credentials_even_if_provided():
    """Offline must never be able to contact the central API."""
    s = load_settings({**REPLAY_ENV, "DATA_MODE": "offline"})
    assert s.market_api_url is None
    assert s.market_api_token is None
    assert s.session_id is None
    assert s.roll_no == "22I-0123"


# --- replay ------------------------------------------------------------------


def test_replay_with_all_credentials_loads():
    s = load_settings(REPLAY_ENV)
    assert s.is_replay
    assert s.market_api_url == "https://market.example.test"
    assert s.market_api_token == "s3cret-token"
    assert s.session_id == "demo-01"


def test_replay_without_any_credentials_fails_clearly():
    with pytest.raises(ConfigError) as exc:
        load_settings({"DATA_MODE": "replay", "ROLL_NO": "22I-0123"})
    msg = str(exc.value)
    assert "DATA_MODE=replay requires" in msg
    for key in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        assert key in msg


@pytest.mark.parametrize("missing", ["MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID", "ROLL_NO"])
def test_replay_missing_single_required_key_fails(missing):
    env = {k: v for k, v in REPLAY_ENV.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        load_settings(env)


@pytest.mark.parametrize("missing", ["MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"])
def test_replay_blank_value_counts_as_missing(missing):
    with pytest.raises(ConfigError, match=missing):
        load_settings({**REPLAY_ENV, missing: "  "})


def test_data_mode_is_case_insensitive():
    assert load_settings({**REPLAY_ENV, "DATA_MODE": "REPLAY"}).is_replay


def test_invalid_data_mode_rejected():
    with pytest.raises(ConfigError, match="DATA_MODE"):
        load_settings({"DATA_MODE": "live"})


@pytest.mark.parametrize(
    "url",
    [
        "https://market.example.test/",
        "https://market.example.test/v1",
        "https://market.example.test/v1/",
    ],
)
def test_market_url_normalized_to_base_without_v1(url):
    s = load_settings({**REPLAY_ENV, "MARKET_API_URL": url})
    assert s.market_api_url == "https://market.example.test"


def test_market_url_requires_http_scheme():
    with pytest.raises(ConfigError, match="MARKET_API_URL must start with"):
        load_settings({**REPLAY_ENV, "MARKET_API_URL": "market.example.test"})


# --- ROLL_NO -----------------------------------------------------------------


@pytest.mark.parametrize("roll", ["00123", "0042", "22I-0123", "007"])
def test_roll_no_is_string_and_preserves_leading_zeros(roll):
    s = load_settings({"ROLL_NO": roll})
    assert isinstance(s.roll_no, str)
    assert s.roll_no == roll


# --- BARS_LIMIT --------------------------------------------------------------


@pytest.mark.parametrize("value", [BARS_LIMIT_MIN, 750, BARS_LIMIT_MAX])
def test_bars_limit_accepts_inclusive_bounds(value):
    assert load_settings({"BARS_LIMIT": str(value)}).bars_limit == value


@pytest.mark.parametrize("value", ["0", "-1", "1501", "100000", "7.5", "abc", "1e3"])
def test_bars_limit_rejects_out_of_range_or_non_integer(value):
    with pytest.raises(ConfigError, match="BARS_LIMIT"):
        load_settings({"BARS_LIMIT": value})


# --- POLL_SECONDS ------------------------------------------------------------


@pytest.mark.parametrize("value,expected", [("5", 5.0), ("0.5", 0.5), ("30", 30.0)])
def test_poll_seconds_accepts_positive(value, expected):
    assert load_settings({"POLL_SECONDS": value}).poll_seconds == expected


@pytest.mark.parametrize("value", ["0", "-2", "nan", "inf", "soon"])
def test_poll_seconds_rejects_non_positive_or_non_finite(value):
    with pytest.raises(ConfigError, match="POLL_SECONDS"):
        load_settings({"POLL_SECONDS": value})


# --- error aggregation & secret hygiene --------------------------------------


def test_all_errors_reported_together():
    with pytest.raises(ConfigError) as exc:
        load_settings({"DATA_MODE": "replay", "BARS_LIMIT": "0", "POLL_SECONDS": "-1"})
    msg = str(exc.value)
    assert "BARS_LIMIT" in msg and "POLL_SECONDS" in msg and "MARKET_API_TOKEN" in msg


def test_secrets_not_in_repr_or_redacted_view():
    env = {**REPLAY_ENV, "SLACK_WEBHOOK_URL": "https://hooks.slack.test/T000/B000/XYZ"}
    s = load_settings(env)
    assert "s3cret-token" not in repr(s)
    assert "XYZ" not in repr(s)
    red = s.redacted()
    assert red["market_api_token"] == "***"
    assert red["slack_webhook_url"] == "***"
    assert "s3cret-token" not in str(red)


def test_config_error_does_not_leak_token():
    with pytest.raises(ConfigError) as exc:
        load_settings({**REPLAY_ENV, "BARS_LIMIT": "0"})
    assert "s3cret-token" not in str(exc.value)

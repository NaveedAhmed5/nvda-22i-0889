"""Client + mock contract: identical retry -> same receipt, conflict -> 409, 429
Retry-After respected, 401 -> configuration error, token never logged; mock scenarios
(malformed bar and repair, one 503, FINISHED nulls, 413)."""

from __future__ import annotations

import logging

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from nvda.agent.client import ConfigurationError, ConflictError, MarketClient
from nvda.data.loader import load_api_bars
from nvda.data.validation import validate_bars
from nvda.mock.server import MockConfig, create_app

TOKEN = "s3cret-tok3n-XYZ"
BASE = "http://testserver"


def _csv(tmp_path, n=80):
    import pandas as pd

    dates = pd.bdate_range("2024-01-01", periods=n).strftime("%Y-%m-%d")
    lines = ["date,open,high,low,close,volume"]
    for i, d in enumerate(dates):
        c = 100 + i
        lines.append(f"{d},{c},{c + 1},{c - 1},{c + 0.5},{1000000 + i}")
    p = tmp_path / "bars.csv"
    p.write_text("\n".join(lines) + "\n")
    return p


@pytest.fixture
def mock(tmp_path):
    cfg = MockConfig(csv_path=str(_csv(tmp_path)), token=TOKEN, n_events=3,
                     malformed_event=2, fail_503_event=1)
    tc = TestClient(create_app(cfg))
    client = MarketClient(BASE, TOKEN, http=tc, sleep=lambda s: None)
    return tc, client


def _advance(tc):
    return tc.post("/mock/advance").json()


def _payload(sess, prob=0.6):
    return {"schema_version": "1.0", "roll_no": "22i-0889", "session_id": sess["session_id"],
            "event_id": sess["event_id"], "symbol": "NVDA", "as_of": sess["as_of"],
            "target_date": sess["next_session"], "status": "PREDICTED",
            "direction": "UP" if prob > 0.5 else "DOWN", "probability_up": prob,
            "model_version": "nvda-v2", "model_sha256": "0" * 64,
            "trained_through": "2018-02-07", "data_sha256": "a" * 64,
            "drift_detected": False, "reason_code": "OK"}


def test_identical_retry_same_receipt_and_conflict_409(mock):
    tc, client = mock
    _advance(tc)
    sess = client.get_session()
    first = client.post_prediction(_payload(sess))
    again = client.post_prediction(_payload(sess))
    assert (first.status, again.status) == (201, 200)
    assert again.body["receipt_id"] == first.body["receipt_id"]
    with pytest.raises(ConflictError) as exc:
        client.post_prediction(_payload(sess, prob=0.4))
    assert exc.value.status == 409
    _advance(tc)  # CLOSED: identical retry still recovers the receipt
    assert client.post_prediction(_payload(sess)).body == first.body


@respx.mock
def test_429_retry_after_is_respected():
    route = respx.get(f"{BASE}/v1/session").mock(side_effect=[
        httpx.Response(429, headers={"Retry-After": "2"}, json={"error_code": "RATE"}),
        httpx.Response(200, json={"phase": "WAITING"}),
    ])
    slept = []
    client = MarketClient(BASE, TOKEN, sleep=slept.append)
    assert client.get_session()["phase"] == "WAITING"
    assert slept == [2.0] and route.call_count == 2
    assert route.calls[0].request.headers["authorization"] == f"Bearer {TOKEN}"


@respx.mock
def test_retry_stops_at_deadline():
    respx.get(f"{BASE}/v1/session").mock(return_value=httpx.Response(503))
    now = [1000.0]
    client = MarketClient(BASE, TOKEN, sleep=lambda s: now.__setitem__(0, now[0] + s),
                          clock=lambda: now[0], max_attempts=100)
    with pytest.raises(Exception, match="deadline"):
        client.get_session(deadline=1005.0)


@respx.mock
def test_401_is_configuration_error_not_retried(caplog):
    route = respx.post(f"{BASE}/v1/predictions").mock(return_value=httpx.Response(
        401, json={"error_code": "UNAUTHORIZED", "message": "bad token"}))
    caplog.set_level(logging.DEBUG)
    client = MarketClient(BASE, TOKEN, sleep=lambda s: None)
    with pytest.raises(ConfigurationError) as exc:
        client.post_prediction({"x": 1})
    assert route.call_count == 1 and exc.value.status == 401
    assert route.calls[0].request.headers["content-type"] == "application/json"
    assert TOKEN not in caplog.text and TOKEN not in str(exc.value) and TOKEN not in repr(client)


def test_mock_flow_scenarios_and_token_never_logged(mock, caplog):
    tc, client = mock
    caplog.set_level(logging.DEBUG)
    s = client.get_session()
    assert s["phase"] == "WAITING" and s["event_id"] is None
    warm = client.get_bars(750).body
    assert warm["event_id"] is None and warm["as_of"] is None and len(warm["bars"]) == 76

    _advance(tc)  # evt-0001 with one 503 on the first bars call
    resp = client.get_bars(750)
    assert resp.status == 200 and resp.attempts == 2  # 503 then success
    assert resp.body["event_id"] == "evt-0001"

    _advance(tc), _advance(tc)  # CLOSED, OPEN evt-0002 (malformed)
    bad = client.get_bars(750).body
    rep = validate_bars(load_api_bars(bad["bars"]), as_of=bad["as_of"])
    expected = {"close_not_finite", "volume_negative", "high_below_low", "date_duplicate"}
    assert expected <= set(rep.reason_counts())

    _advance(tc), _advance(tc)  # CLOSED, OPEN evt-0003: repaired
    good = client.get_bars(750).body
    assert validate_bars(load_api_bars(good["bars"])).n_invalid == 0

    _advance(tc), _advance(tc)  # CLOSED, FINISHED
    fin = client.get_session()
    assert fin["phase"] == "FINISHED" and fin["event_id"] is None
    assert fin["next_session"] is None and fin["deadline_utc"] is None
    assert fin["evidence_deadline_utc"] is not None

    big = {"schema_version": "1.0", "roll_no": "22i-0889", "session_id": "mock-01",
           "event_id": None, "evidence_id": "e1", "timestamp_utc": "2026-12-05T10:00:00Z",
           "action": "DRIFT_CHECK", "outcome": "OK", "model_version": None,
           "details": {"pad": "x" * 70000}}
    r = tc.post("/v1/agent-events", json=big, headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 413
    assert TOKEN not in caplog.text

"""End-to-end agent tests against the mock instructor API: exactly one accepted
submission per event, repeated polls make no new decisions, restart mid-event resends the
identical stored payload, a malformed bar is handled and VALIDATE logged, retraining runs
in the background while polling continues, offline mode makes zero HTTP calls."""

from __future__ import annotations

import json
import threading

import numpy as np
import pandas as pd
import pytest
import respx
from fastapi.testclient import TestClient

from nvda.agent.client import MarketClient
from nvda.agent.runner import Agent
from nvda.config import load_settings
from nvda.data.loader import load_api_bars
from nvda.data.validation import validate_bars
from nvda.ml import model as M
from nvda.ml.train import train
from nvda.mock.server import MockConfig, create_app

TOKEN = "agent-test-token"
N_BARS, N_EVENTS = 420, 3


def _write_csv(path, n=N_BARS, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    dates = pd.bdate_range("2019-01-01", periods=n).strftime("%Y-%m-%d")
    lines = ["date,open,high,low,close,volume"]
    for d, c in zip(dates, close, strict=True):
        lines.append(f"{d},{c:.4f},{c * 1.01:.4f},{c * 0.99:.4f},{c:.4f},"
                     f"{int(rng.integers(2e6, 3e6))}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def env(tmp_path):
    csv = _write_csv(tmp_path / "bars.csv")

    def make(**mock_kw):
        cfg = MockConfig(csv_path=str(csv), token=TOKEN, n_events=N_EVENTS, **mock_kw)
        tc = TestClient(create_app(cfg))
        warm = tc.app.state.mock.bars[: tc.app.state.mock.warm]
        valid = validate_bars(load_api_bars(warm)).valid_rows
        train(valid, tmp_path / "models", use_mlflow=False)  # trained only on warm-up
        return tc

    settings = load_settings({"DATA_MODE": "replay", "ROLL_NO": "22i-0889",
                              "MARKET_API_URL": "http://testserver",
                              "MARKET_API_TOKEN": TOKEN, "SESSION_ID": "mock-01",
                              "EVIDENCE_PATH": str(tmp_path / "evidence")})

    def agent(tc, **kw):
        client = MarketClient("http://testserver", TOKEN, http=tc, sleep=lambda s: None)
        return Agent(settings, models_dir=tmp_path / "models", client=client, **kw)

    return make, agent, tmp_path / "evidence"


def _jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def _actions(ev_dir, action, event_id=None):
    return [r for r in _jsonl(ev_dir / "agent_events.jsonl")
            if r["action"] == action and (event_id is None or r["event_id"] == event_id)]


def test_one_accepted_submission_per_event_and_repeated_polls(env):
    make, mk_agent, ev = env
    tc = make()
    agent = mk_agent(tc)
    agent.step()  # WAITING: warm-up bars into history
    assert agent.state == "WAITING" and len(agent.history) > 300
    for _ in range(N_EVENTS):
        tc.post("/mock/advance")  # OPEN
        agent.step()
        calls = tc.get("/mock/state").json()["bars_calls"]
        for _ in range(3):  # repeated polls of the same event: no new decision
            agent.step()
        assert tc.get("/mock/state").json()["bars_calls"] == calls
        assert agent.state == "OPEN_DONE"
        tc.post("/mock/advance")  # CLOSED
        agent.step()
    tc.post("/mock/advance")  # FINISHED
    assert agent.step() is None and agent.state == "STOPPED"

    state = tc.get("/mock/state").json()
    assert len(state["predictions"]) == N_EVENTS
    assert [e["status"] for e in agent.store.events("mock-01")] == ["accepted"] * N_EVENTS
    for i in range(1, N_EVENTS + 1):
        eid = f"evt-{i:04d}"
        assert len(_actions(ev, "PREDICT", eid) + _actions(ev, "ABSTAIN", eid)) == 1
        assert len(_actions(ev, "DRIFT_CHECK", eid)) == 1
        assert len(_actions(ev, "SUBMIT", eid)) == 1
    # every prediction attempt logged with the required keys; matured labels settled
    lines = _jsonl(ev / "predictions.jsonl")
    assert len(lines) == N_EVENTS and all(r["http_status"] == 201 for r in lines)
    assert {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
            "http_status", "receipt", "error"} <= set(lines[0])
    assert len(agent.store.matured("mock-01")) == N_EVENTS  # final bar settles the last one
    p = state["predictions"][0]
    assert p["status"] == "PREDICTED" and (p["direction"] == "UP") == (p["probability_up"] > 0.5)
    # central evidence: at least one DRIFT_CHECK per event delivered, all accepted
    assert agent.store.outbox_counts() == {"accepted": state["evidence_count"]}
    assert state["evidence_count"] >= N_EVENTS
    assert all(r["receipt"] for r in _jsonl(ev / "agent_receipts.jsonl"))


def test_restart_mid_event_resends_identical_payload(env):
    make, mk_agent, ev = env
    tc = make()
    a1 = mk_agent(tc)
    a1.step()
    tc.post("/mock/advance")

    def crash(*a, **k):
        raise RuntimeError("process killed after persisting, before POST")

    a1.client.post_prediction = crash
    a1.step()
    stored = a1.store.get_event("mock-01", "evt-0001")
    assert stored["status"] == "pending" and not tc.get("/mock/state").json()["predictions"]
    a1.store.close()

    a2 = mk_agent(tc)  # restart: reloads model from registry and resumes from state.db
    a2.step()
    assert a2.store.get_event("mock-01", "evt-0001")["status"] == "accepted"
    assert tc.get("/mock/state").json()["predictions"] == [stored["payload"]]
    assert len(_actions(ev, "PREDICT", "evt-0001") + _actions(ev, "ABSTAIN", "evt-0001")) == 1
    sent = [r for r in _jsonl(ev / "predictions.jsonl") if r["event_id"] == "evt-0001"]
    assert sent and all(r["payload"] == stored["payload"] and r["resend"] for r in sent)
    a2.step()  # accepted now: nothing more
    assert len(_jsonl(ev / "predictions.jsonl")) == len(sent)


def test_malformed_bar_abstains_invalid_data_and_logs_validate(env):
    make, mk_agent, ev = env
    tc = make(malformed_event=1)
    agent = mk_agent(tc)
    agent.step()
    tc.post("/mock/advance")
    agent.step()
    p1 = agent.store.get_event("mock-01", "evt-0001")["payload"]
    assert p1["status"] == "ABSTAINED" and p1["reason_code"] == "INVALID_DATA"
    assert p1["direction"] is None and p1["probability_up"] is None
    v = _actions(ev, "VALIDATE", "evt-0001")
    assert v[0]["outcome"] == "FAILED" and v[0]["evidence_id"]  # also queued centrally
    reasons = v[0]["details"]["reason_counts"]
    assert {"close_not_finite", "volume_negative", "high_below_low", "date_duplicate"} <= set(
        reasons)
    assert len(_actions(ev, "DRIFT_CHECK", "evt-0001")) == 1
    assert (ev / "snapshots" / "evt-0001.json").is_file()  # original malformed snapshot kept
    tc.post("/mock/advance")
    tc.post("/mock/advance")  # repaired snapshot on the next release
    agent.step()
    assert agent.store.get_event("mock-01", "evt-0002")["payload"]["status"] == "PREDICTED"
    agent.evidence.flush()
    assert agent.store.outbox_counts() == {"accepted": tc.get("/mock/state").json()[
        "evidence_count"]}


def test_retraining_runs_in_background_while_polling_continues(env):
    make, mk_agent, ev = env
    tc = make()
    release, started = threading.Event(), threading.Event()

    def slow_fit(X, y, pb):
        started.set()
        assert release.wait(30)
        return M.fit(X, y, pb)

    agent = mk_agent(tc, lifecycle_kw={"fit_fn": slow_fit})
    agent.step()
    agent.lifecycle.state["pending_retrain"] = {"reason": "test-trigger"}
    tc.post("/mock/advance")
    agent.step()  # event 1: starts retraining in a background thread
    assert started.wait(10) and agent.retraining()
    assert agent.store.get_event("mock-01", "evt-0001")["status"] == "accepted"
    tc.post("/mock/advance")
    tc.post("/mock/advance")
    agent.step()  # event 2 decided and submitted while training is still blocked
    assert agent.retraining()
    assert agent.store.get_event("mock-01", "evt-0002")["status"] == "accepted"
    release.set()
    agent.retrain_thread.join(30)
    train_recs = _actions(ev, "TRAIN", "evt-0001")
    assert train_recs and train_recs[0]["outcome"] == "OK"
    assert _actions(ev, "QUALITY_CHECK", "evt-0001")
    assert _actions(ev, "PROMOTE", "evt-0001") or _actions(ev, "REJECT", "evt-0001")


def test_offline_mode_makes_zero_http_calls(tmp_path):
    settings = load_settings({"DATA_MODE": "offline", "ROLL_NO": "22i-0889",
                              "MARKET_API_URL": "http://central.example",
                              "MARKET_API_TOKEN": "x", "SESSION_ID": "s",
                              "EVIDENCE_PATH": str(tmp_path / "ev")})
    with respx.mock(assert_all_called=False) as router:
        route = router.route().respond(500)
        agent = Agent(settings, models_dir=tmp_path / "models")
        assert agent.client is None and agent.step() is None
        agent.run(max_steps=1)
        assert agent.status()["state"] == "IDLE"
        agent.evidence.flush()
    assert route.call_count == 0 and len(router.calls) == 0

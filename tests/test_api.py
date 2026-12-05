"""API contract tests: every endpoint (incl. 404 / 503 cases), required metric names,
metrics updated from accepted receipts, replay lifespan starts the agent thread."""

from __future__ import annotations

from fastapi.testclient import TestClient
from test_agent import TOKEN, _write_csv

from nvda.agent.client import MarketClient
from nvda.agent.runner import Agent
from nvda.api.app import create_app
from nvda.api.metrics import REQUIRED_METRICS
from nvda.config import load_settings
from nvda.data.loader import load_api_bars
from nvda.data.validation import validate_bars
from nvda.ml.train import train
from nvda.mock.server import MockConfig
from nvda.mock.server import create_app as create_mock

STATUS_KEYS = {"roll_no", "last_event_id", "state", "last_action", "model_version",
               "drift_detected", "last_receipt_id"}


def _offline(tmp_path):
    s = load_settings({"DATA_MODE": "offline", "ROLL_NO": "22i-0889",
                       "EVIDENCE_PATH": str(tmp_path / "evidence")})
    return s, Agent(s, models_dir=tmp_path / "models")


def test_endpoints_before_model_and_first_event(tmp_path):
    s, agent = _offline(tmp_path)
    with TestClient(create_app(s, agent)) as api:
        h = api.get("/health")
        assert h.status_code == 200 and h.json() == {"status": "ok", "roll_no": "22i-0889"}
        r = api.get("/ready")
        assert r.status_code == 503 and r.json() == {"ready": False, "model_version": None}
        assert api.get("/prediction/latest").status_code == 404
        st = api.get("/agent/status").json()
        assert set(st) == STATUS_KEYS and st["last_event_id"] is None
        assert st["state"] == "IDLE"
        m = api.get("/metrics")
        assert m.status_code == 200 and m.headers["content-type"].startswith("text/plain")
        body = m.text
        for name in REQUIRED_METRICS:
            assert f"# TYPE {name} " in body, name
        for line in ('nvda_predictions_total{status="PREDICTED"} 0.0',
                     'nvda_predictions_total{status="ABSTAINED"} 0.0',
                     'nvda_model_retrains_total{outcome="promoted"} 0.0',
                     'nvda_model_retrains_total{outcome="rejected"} 0.0',
                     'nvda_model_retrains_total{outcome="failed"} 0.0',
                     "nvda_drift_detected 0.0", "nvda_submission_failures_total 0.0",
                     "nvda_data_validation_failures_total 0.0",
                     "nvda_prediction_latency_seconds_count 0.0"):
            assert line in body, line
    assert agent.client is None  # offline: no central client, agent never started


def test_replay_event_updates_endpoints_and_metrics(tmp_path):
    csv = _write_csv(tmp_path / "bars.csv")
    mock = TestClient(create_mock(MockConfig(csv_path=str(csv), token=TOKEN, n_events=2)))
    warm = mock.app.state.mock.bars[: mock.app.state.mock.warm]
    train(validate_bars(load_api_bars(warm)).valid_rows, tmp_path / "models", use_mlflow=False)
    s = load_settings({"DATA_MODE": "replay", "ROLL_NO": "22i-0889",
                       "MARKET_API_URL": "http://testserver", "MARKET_API_TOKEN": TOKEN,
                       "SESSION_ID": "mock-01", "EVIDENCE_PATH": str(tmp_path / "evidence")})
    client = MarketClient("http://testserver", TOKEN, http=mock, sleep=lambda x: None)
    agent = Agent(s, models_dir=tmp_path / "models", client=client)
    # start_agent=False: the test drives steps itself (deterministic)
    with TestClient(create_app(s, agent, start_agent=False)) as api:
        r = api.get("/ready")
        assert r.status_code == 200 and r.json()["ready"] is True
        agent.step()  # WAITING warm-up
        mock.post("/mock/advance")
        agent.step()  # OPEN -> decide + submit
        latest = api.get("/prediction/latest")
        assert latest.status_code == 200
        env = latest.json()
        assert env["event_id"] == "evt-0001" and env["roll_no"] == "22i-0889"
        assert TOKEN not in latest.text
        st = api.get("/agent/status").json()
        assert st["last_event_id"] == "evt-0001" and st["last_receipt_id"]
        assert st["state"] == "PROCESSING" and st["model_version"] == r.json()["model_version"]
        body = api.get("/metrics").text
        assert f'nvda_predictions_total{{status="{env["status"]}"}} 1.0' in body
        assert "nvda_prediction_latency_seconds_count 1.0" in body
        assert f'nvda_model_info{{version="{st["model_version"]}"}} 1.0' in body
        assert "nvda_submission_failures_total 0.0" in body


def test_replay_lifespan_starts_agent_thread(tmp_path, monkeypatch):
    s = load_settings({"DATA_MODE": "replay", "ROLL_NO": "1", "MARKET_API_URL": "http://x",
                       "MARKET_API_TOKEN": "t", "SESSION_ID": "s",
                       "EVIDENCE_PATH": str(tmp_path / "ev")})
    agent = Agent(s, models_dir=tmp_path / "models")
    started = []
    monkeypatch.setattr(agent, "run", lambda: started.append(True))
    with TestClient(create_app(s, agent)):
        pass
    assert started == [True]

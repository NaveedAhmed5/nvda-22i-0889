"""Railway deployment: $PORT honoured, one-volume layout (models + state.db + evidence
under EVIDENCE_PATH) when MODELS_DIR / STATE_PATH point there; defaults unchanged."""

from __future__ import annotations

import tomllib
from pathlib import Path

from nvda.agent.runner import Agent
from nvda.config import DEFAULT_STATE_PATH, load_settings

ROOT = Path(__file__).resolve().parents[1]


def test_railway_toml_and_port():
    cfg = tomllib.loads((ROOT / "railway.toml").read_text(encoding="utf-8"))
    assert cfg["build"]["builder"] == "DOCKERFILE"
    assert cfg["deploy"]["healthcheckPath"] == "/health"
    assert cfg["deploy"]["restartPolicyType"] == "ON_FAILURE"
    ep = (ROOT / "docker/entrypoint.sh").read_text(encoding="utf-8")
    assert '--host 0.0.0.0 --port "${PORT:-8000}"' in ep


def test_single_volume_layout(tmp_path, monkeypatch):
    vol = tmp_path / "evidence"
    monkeypatch.setenv("MODELS_DIR", str(vol / "models"))
    s = load_settings({"DATA_MODE": "offline", "EVIDENCE_PATH": str(vol),
                       "STATE_PATH": str(vol / "state")})
    agent = Agent(s)
    assert agent.registry.dir == vol / "models"
    assert (vol / "state.db").is_file()
    assert Path(s.state_path).parent == vol
    assert load_settings({}).state_path == DEFAULT_STATE_PATH  # default unchanged

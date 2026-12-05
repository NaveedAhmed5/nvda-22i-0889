"""Guards for required repository files and their mandatory keys (docs/SPEC.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SUBMISSION_KEYS = {
    "challenge_path", "roll_no", "repo_url", "plan_path", "compose_path", "test_command",
    "train_command", "evidence_path", "prompt_log_path", "model_manifest_path",
    "ci_workflow_path",
}
PROMPT_KEYS = {
    "id", "timestamp_utc", "tool", "task", "prompt", "response", "parent_id", "decision",
    "verification", "evidence_ref",
}
SPEC_ENV_KEYS = {
    "ROLL_NO", "DATA_MODE", "DATASET_PATH", "MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID",
    "POLL_SECONDS", "BARS_LIMIT", "EVIDENCE_PATH", "SLACK_WEBHOOK_URL",
}


def _env_keys(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def test_submission_json_has_all_required_keys():
    data = json.loads((ROOT / "submission.json").read_text(encoding="utf-8"))
    assert SUBMISSION_KEYS <= data.keys()
    assert isinstance(data["roll_no"], str)


def test_env_example_keeps_every_instructor_key_and_spec_key():
    ours = _env_keys(ROOT / ".env.example")
    instructor = ROOT / "docs" / "env.example.instructor.txt"
    if instructor.exists():
        assert _env_keys(instructor).keys() <= ours.keys()
    assert SPEC_ENV_KEYS <= ours.keys()
    assert "MLFLOW_TRACKING_URI" in ours


@pytest.mark.parametrize("secret_key", ["MARKET_API_TOKEN", "SLACK_WEBHOOK_URL"])
def test_env_example_contains_no_secrets(secret_key):
    assert _env_keys(ROOT / ".env.example")[secret_key] == ""


def test_prompt_log_lines_are_valid_json_with_required_keys():
    for n, line in enumerate(
        (ROOT / "prompts.jsonl").read_text(encoding="utf-8").splitlines(), start=1
    ):
        if line.strip():
            record = json.loads(line)
            assert PROMPT_KEYS <= record.keys(), f"prompts.jsonl line {n}"


def test_gitignore_protects_secrets_and_state():
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in (".env", "mlruns/", "__pycache__/", "state/", "*.db"):
        assert pattern in ignored

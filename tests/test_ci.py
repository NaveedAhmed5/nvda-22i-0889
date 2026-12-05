"""CI workflow: tests + build on push/PR; GHCR publish only on main / v* tags with
GITHUB_TOKEN (no registry secrets in source)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_ci_workflow():
    text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(text)
    on = wf[True]  # YAML 1.1 parses the key "on" as True
    assert "push" in on and "pull_request" in on and "v*" in on["push"]["tags"]
    assert wf["permissions"] == {"contents": "read", "packages": "write"}
    for needle in ("dvc pull", "make test", "docker build", "ghcr.io/",
                   "secrets.GITHUB_TOKEN", "refs/heads/main", "latest"):
        assert needle in text, needle
    assert "secrets." not in text.replace("secrets.GITHUB_TOKEN", "")

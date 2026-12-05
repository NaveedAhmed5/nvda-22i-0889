"""Deployment config checks: compose services/volumes/profiles, alert rules, Slack secret
hygiene, Grafana dashboard queries cover the required metrics."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from nvda.api.metrics import REQUIRED_METRICS

ROOT = Path(__file__).resolve().parents[1]


def _yaml(rel):
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


def test_compose_services_volumes_and_dev_only_mock():
    c = _yaml("compose.yaml")
    svc = c["services"]
    assert {"app", "mlflow", "prometheus", "alertmanager", "grafana", "mock"} <= set(svc)
    app = svc["app"]
    assert "8000:8000" in app["ports"]
    mounts = {}
    for v in app["volumes"]:  # "src:target[:ro]"; src may be "${VAR:-default}"
        parts = v.split(":")
        if parts[-1] in ("ro", "rw"):
            parts = parts[:-1]
        mounts[parts[-1]] = ":".join(parts[:-1])
    for path in ("/evidence", "/models", "/state"):
        assert mounts[path] in c["volumes"], f"{path} must be a named volume"
    assert "/data/nvda.csv" in mounts
    assert svc["mock"]["profiles"] == ["dev"]  # instructor's plain `up` never starts it
    assert all("profiles" not in s for n, s in svc.items() if n != "mock")


def test_alert_rules_present():
    rules = {r["alert"]: r["expr"] for g in _yaml("monitoring/prometheus/alerts.yml")["groups"]
             for r in g["rules"]}
    assert rules["NVDADriftDetected"] == "nvda_drift_detected == 1"
    assert "increase(nvda_data_validation_failures_total[5m]) > 0" in \
        rules["NVDAValidationFailures"]
    assert "nvda_submission_failures_total" in rules["NVDASubmissionFailures"]
    assert "up{" in rules["AppDown"]
    prom = _yaml("monitoring/prometheus/prometheus.yml")
    assert prom["scrape_configs"][0]["static_configs"][0]["targets"] == ["app:8000"]


def test_slack_webhook_not_in_git_config():
    am = _yaml("monitoring/alertmanager/alertmanager.yml")
    slack = am["receivers"][0]["slack_configs"][0]
    assert "api_url" not in slack and slack["api_url_file"].startswith("/tmp/")
    for p in (ROOT / "monitoring").rglob("*"):
        if p.is_file():
            assert "hooks.slack.com" not in p.read_text(encoding="utf-8", errors="ignore")


def test_dashboard_queries_cover_required_metrics():
    d = json.loads((ROOT / "monitoring/grafana/dashboards/nvda.json").read_text("utf-8"))
    exprs = " ".join(t["expr"] for p in d["panels"] for t in p["targets"])
    for name in (*REQUIRED_METRICS, "nvda_drift_statistic", "nvda_model_info"):
        assert name in exprs, name
    assert "histogram_quantile(0.95" in exprs

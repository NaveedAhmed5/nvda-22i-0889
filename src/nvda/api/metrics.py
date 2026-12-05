"""Prometheus metrics, derived from the agent's evidence records (one listener).

Mapping (action, outcome) -> metric:
- SUBMIT ACCEPTED        -> nvda_predictions_total{status=<envelope status>}  (accepted only)
- SUBMIT other outcome   -> nvda_submission_failures_total
- SUBMIT with processing_seconds -> nvda_prediction_latency_seconds (fetch..submit, no polling)
- VALIDATE FAILED        -> nvda_data_validation_failures_total
- DRIFT_CHECK            -> nvda_drift_detected (0/1), nvda_drift_statistic{feature} (PSI)
- PROMOTE / REJECT / TRAIN FAILED / ERROR RETRAIN_CRASHED -> nvda_model_retrains_total{outcome}
- FETCH OK               -> nvda_last_event_timestamp
- scrape time: nvda_model_info{version}=1 (serving model), nvda_evidence_pending (outbox)
"""

from __future__ import annotations

import time
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from nvda.ml.drift import DRIFT_COLUMNS

PRED_STATUSES = ("PREDICTED", "ABSTAINED")
RETRAIN_OUTCOMES = ("promoted", "rejected", "failed")
REQUIRED_METRICS = ("nvda_predictions_total", "nvda_data_validation_failures_total",
                    "nvda_drift_detected", "nvda_model_retrains_total",
                    "nvda_prediction_latency_seconds", "nvda_submission_failures_total")


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = r = registry or CollectorRegistry()
        self.predictions = Counter("nvda_predictions_total",
                                   "Accepted prediction records by status", ["status"],
                                   registry=r)
        self.validation_failures = Counter("nvda_data_validation_failures_total",
                                           "Events whose bars failed validation", registry=r)
        self.drift = Gauge("nvda_drift_detected", "1 if drift detected at the last check",
                           registry=r)
        self.retrains = Counter("nvda_model_retrains_total", "Retraining attempts by outcome",
                                ["outcome"], registry=r)
        self.latency = Histogram("nvda_prediction_latency_seconds",
                                 "Event processing time (fetch to submit), excl. polling",
                                 buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
                                 registry=r)
        self.submission_failures = Counter("nvda_submission_failures_total",
                                           "Prediction submissions not accepted", registry=r)
        self.drift_stat = Gauge("nvda_drift_statistic", "Data-drift PSI per feature",
                                ["feature"], registry=r)
        self.model_info = Gauge("nvda_model_info", "Serving model version (value 1)",
                                ["version"], registry=r)
        self.last_event_ts = Gauge("nvda_last_event_timestamp",
                                   "Unix time of the last fetched OPEN event", registry=r)
        self.evidence_pending = Gauge("nvda_evidence_pending",
                                      "Evidence envelopes waiting in the outbox", registry=r)
        # every label combination exists before the first event
        for s in PRED_STATUSES:
            self.predictions.labels(status=s)
        for o in RETRAIN_OUTCOMES:
            self.retrains.labels(outcome=o)
        for f in DRIFT_COLUMNS:
            self.drift_stat.labels(feature=f)
        self._version: str | None = None

    def set_model(self, version: str | None) -> None:
        if version and version != self._version:
            self.model_info.clear()
            self.model_info.labels(version=version).set(1)
            self._version = version

    def on_record(self, action: str, outcome: str, model_version: str | None,
                  details: dict[str, Any]) -> None:
        if action == "SUBMIT":
            if outcome == "ACCEPTED" and details.get("status") in PRED_STATUSES:
                self.predictions.labels(status=details["status"]).inc()
            elif outcome != "ACCEPTED":
                self.submission_failures.inc()
            if details.get("processing_seconds") is not None:
                self.latency.observe(float(details["processing_seconds"]))
        elif action == "VALIDATE" and outcome == "FAILED":
            self.validation_failures.inc()
        elif action == "DRIFT_CHECK":
            self.drift.set(1 if details.get("detected") else 0)
            for f, v in ((details.get("data") or {}).get("psi") or {}).items():
                if v is not None:
                    self.drift_stat.labels(feature=f).set(float(v))
        elif action == "PROMOTE":
            self.retrains.labels(outcome="promoted").inc()
        elif action == "REJECT":
            self.retrains.labels(outcome="rejected").inc()
        elif (action == "TRAIN" and outcome == "FAILED") or (
                action == "ERROR" and outcome == "RETRAIN_CRASHED"):
            self.retrains.labels(outcome="failed").inc()
        elif action == "FETCH" and outcome == "OK":
            self.last_event_ts.set(time.time())

"""Drift-triggered retraining, quality gate, promotion/rejection and hot reload.

Every step returns a structured record ``{"action", "outcome", "details", ...}`` using the
agent action enum (DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT)
so the agent can log/upload it unchanged. All criteria come from ``nvda.policy``.

Flow per event (``on_event``):
  DRIFT_CHECK (data PSI + matured-performance Brier)
  -> actionable = detected AND (newly detected OR cooldown events since last trigger)
  -> actionable or a pending BLOCKED attempt: ``request_retrain``
       RETRAIN_REQUESTED
       TRAIN  outcome BLOCKED (too few safe labeled rows; stays pending, retried next event)
              | FAILED (exception; incumbent keeps serving) | OK
       QUALITY_CHECK PASS|FAIL on the most recent K labeled sessions (held out of fitting)
       PROMOTE (new version, current pointer, live hot-reload) | REJECT (incumbent serves)
"""

from __future__ import annotations

import json
import os
import threading
import traceback
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from nvda.data.hashing import sha256_file
from nvda.ml import model as M
from nvda.ml.drift import data_drift, performance_drift
from nvda.ml.features import FEATURES
from nvda.ml.registry import Loaded, ModelUnavailable, Registry
from nvda.ml.train import prepare, reference_window
from nvda.policy import DATA_DRIFT, PERFORMANCE_DRIFT, QUALITY_GATE, RETRAIN

FitFn = Callable[[pd.DataFrame, np.ndarray, np.ndarray], Any]


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rec(action: str, outcome: str, version: str | None, **details: Any) -> dict[str, Any]:
    return {"action": action, "outcome": outcome, "model_version": version,
            "timestamp_utc": _now(), "details": details}


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - y) ** 2))


class ServingModel:
    """Thread-safe holder of the live model; ``reload`` swaps it atomically."""

    def __init__(self, registry: Registry):
        self.registry = registry
        self._lock = threading.Lock()
        self._loaded: Loaded | None = None

    @property
    def current(self) -> Loaded | None:
        with self._lock:
            return self._loaded

    def reload(self) -> Loaded | None:
        try:
            loaded = self.registry.load()
        except ModelUnavailable:
            loaded = None
        with self._lock:
            if loaded is not None:
                self._loaded = loaded
            return self._loaded


class Lifecycle:
    def __init__(self, registry: Registry, serving: ServingModel, state_path: str | Path,
                 fit_fn: FitFn = M.fit, use_mlflow: bool = False,
                 mlflow_uri: str | None = None):
        self.registry, self.serving, self.fit_fn = registry, serving, fit_fn
        self.state_path = Path(state_path)
        self.use_mlflow, self.mlflow_uri = use_mlflow, mlflow_uri
        self._save_lock = threading.Lock()  # agent polls while a retrain thread runs
        self.state = self._load_state()

    # --- persisted state -------------------------------------------------------------
    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"events_seen": 0, "prev_detected": False, "last_trigger_event": None,
                "pending_retrain": None, "candidates": 0}

    def _save_state(self) -> None:
        with self._save_lock:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_name(self.state_path.name + ".tmp")
            tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
            os.replace(tmp, self.state_path)

    # --- drift -----------------------------------------------------------------------
    def check_drift(self, valid: pd.DataFrame, matured: Sequence[dict[str, Any]],
                    event_id: str | None = None) -> dict[str, Any]:
        """``valid`` must be validated history (invalid rows already excluded)."""
        cur = self.serving.current
        version = cur.version if cur else None
        ref = getattr(cur.model, "reference_drift", None) if cur else None
        if ref is None and cur is not None:  # older artifact: rebuild from its cutoff
            tt = cur.model.info.get("trained_through")
            ref = reference_window(valid, tt) if tt else None
        data = (data_drift(ref, valid) if ref is not None
                else {"kind": "data", "result": "insufficient", "detected": False,
                      "reason": "no serving model reference window"})
        perf = performance_drift(matured)
        detected = bool(data["detected"] or perf["detected"])

        st = self.state
        st["events_seen"] += 1
        n = st["events_seen"]
        newly = detected and not st["prev_detected"]
        since = None if st["last_trigger_event"] is None else n - st["last_trigger_event"]
        cooled = since is None or since >= RETRAIN.cooldown_events
        actionable = detected and (newly or cooled)
        if actionable:
            st["last_trigger_event"] = n
        st["prev_detected"] = detected
        self._save_state()
        if detected:
            outcome = "DETECTED"
        elif data["result"] == perf["result"] == "insufficient":
            outcome = "INSUFFICIENT"
        else:  # at least one check had enough data and found nothing
            outcome = "OK"
        return _rec("DRIFT_CHECK", outcome, version, event_id=event_id, data=data,
                    performance=perf, detected=detected, actionable=actionable,
                    newly_detected=newly, events_since_last_trigger=since,
                    cooldown_events=RETRAIN.cooldown_events, event_index=n)

    def on_event(self, valid: pd.DataFrame, as_of: str, matured: Sequence[dict[str, Any]],
                 event_id: str | None = None, data_version: str | None = None
                 ) -> list[dict[str, Any]]:
        drift = self.check_drift(valid, matured, event_id)
        records = [drift]
        if drift["details"]["actionable"]:
            trigger = {"event_id": event_id, "reason": "drift",
                       "drift_event_index": drift["details"]["event_index"]}
            records += self.request_retrain(valid, as_of, trigger, data_version)
        elif self.state.get("pending_retrain"):
            trigger = {**self.state["pending_retrain"], "resumed_at_event": event_id}
            records += self.request_retrain(valid, as_of, trigger, data_version)
        return records

    # --- retraining ------------------------------------------------------------------
    def request_retrain(self, valid: pd.DataFrame, as_of: str, trigger: dict[str, Any],
                        data_version: str | None = None) -> list[dict[str, Any]]:
        inc = self.serving.current
        inc_v = inc.version if inc else None
        k = QUALITY_GATE.holdout_size
        need = RETRAIN.min_train_samples + k
        out = [_rec("RETRAIN_REQUESTED", "REQUESTED", inc_v, trigger=trigger,
                    data_version=data_version, as_of=as_of)]
        try:
            table, label_cutoff = prepare(valid, as_of)
        except (ValueError, KeyError):
            table, label_cutoff = pd.DataFrame(), None
        base = {"trigger": trigger, "data_version": data_version, "as_of": as_of,
                "label_cutoff": label_cutoff, "labeled_rows": len(table),
                "min_required": need}
        if len(table) < need:
            self.state["pending_retrain"] = trigger
            self._save_state()
            out.append(_rec("TRAIN", "BLOCKED", inc_v, **base,
                            reason="insufficient safe labeled rows; retry on later events"))
            return out
        self.state["pending_retrain"] = None
        self.state["candidates"] += 1
        self._save_state()
        cand_id = f"cand-{self.state['candidates']}"

        fit_rows, hold = table.iloc[:-k], table.iloc[-k:]
        fit_cutoff = str(fit_rows["label_date"].max())
        try:
            cand = self.fit_fn(fit_rows[["date", *FEATURES]], fit_rows["label"].to_numpy(),
                               fit_rows["p_base"].to_numpy())
            if hasattr(cand, "reference_drift"):
                cand.reference_drift = reference_window(valid, fit_cutoff)
            if hasattr(cand, "info") and isinstance(cand.info, dict):
                cand.info.update({"trained_through": fit_cutoff, "as_of": as_of})
            Xh, yh, pbh = (hold[["date", *FEATURES]], hold["label"].to_numpy(),
                           hold["p_base"].to_numpy())
            p_cand = np.asarray(cand.predict_proba(Xh, pbh), dtype=float)
        except Exception as exc:  # noqa: BLE001 - any training failure keeps the incumbent
            out.append(_rec("TRAIN", "FAILED", inc_v, **base, candidate_id=cand_id,
                            error=f"{type(exc).__name__}: {exc}",
                            traceback=traceback.format_exc(limit=3),
                            serving_version=inc_v))
            return out
        out.append(_rec("TRAIN", "OK", inc_v, **base, candidate_id=cand_id,
                        trained_through=fit_cutoff, fit_rows=len(fit_rows),
                        holdout_from=str(hold["date"].iloc[0]),
                        holdout_to=str(hold["date"].iloc[-1])))

        gate = self._gate(p_cand, yh, pbh, inc, Xh)
        out.append(_rec("QUALITY_CHECK", "PASS" if gate["passed"] else "FAIL", inc_v,
                        candidate_id=cand_id, **gate))
        if gate["passed"]:
            out.append(self._promote(cand, cand_id, base, fit_cutoff, len(fit_rows), gate, inc))
        else:
            out.append(self._reject(cand, cand_id, gate, inc))
        return out

    def _gate(self, p_cand: np.ndarray, y: np.ndarray, pb: np.ndarray,
              inc: Loaded | None, Xh: pd.DataFrame) -> dict[str, Any]:
        q = QUALITY_GATE
        finite = bool(len(p_cand) == len(y) and np.all(np.isfinite(p_cand))
                      and p_cand.min() >= 0 and p_cand.max() <= 1)
        cand_b = _brier(p_cand, y) if finite else None
        base_b = _brier(pb, y)
        inc_b = None
        if inc is not None:
            try:
                inc_b = _brier(inc.model.predict_proba(Xh, pb), y)
            except Exception:  # noqa: BLE001 - unusable incumbent cannot block a candidate
                inc_b = None
        metrics_ok = cand_b is not None and len(y) >= q.min_holdout_samples
        checks = {
            "probabilities_finite_in_0_1": {"value": finite, "passed": finite},
            "required_metrics_present": {
                "value": {"candidate_brier": cand_b, "baseline_brier": base_b, "n": len(y)},
                "min_holdout_samples": q.min_holdout_samples, "passed": metrics_ok},
            "brier_vs_baseline": {
                "value": cand_b, "threshold": base_b + q.max_brier_delta_vs_baseline,
                "rule": f"candidate <= baseline + {q.max_brier_delta_vs_baseline:g}",
                "passed": metrics_ok and cand_b <= base_b + q.max_brier_delta_vs_baseline},
            "brier_vs_incumbent": {
                "value": cand_b,
                "threshold": None if inc_b is None else inc_b + q.max_brier_delta_vs_incumbent,
                "rule": f"candidate <= incumbent + {q.max_brier_delta_vs_incumbent:g}"
                        " (skipped if no incumbent)",
                "passed": metrics_ok and (inc_b is None
                                          or cand_b <= inc_b + q.max_brier_delta_vs_incumbent)},
        }
        return {"holdout_n": len(y), "candidate_brier": cand_b, "baseline_brier": base_b,
                "incumbent_brier": inc_b, "incumbent_version": inc.version if inc else None,
                "criteria": checks, "passed": all(c["passed"] for c in checks.values())}

    def _promote(self, cand: Any, cand_id: str, base: dict[str, Any], cutoff: str,
                 fit_rows: int, gate: dict[str, Any], inc: Loaded | None) -> dict[str, Any]:
        version = self.registry.next_version()
        entry = {
            "created_utc": _now(), "candidate": M.CANDIDATE, "candidate_id": cand_id,
            "params": {**M.PARAMS, "weight": getattr(cand, "weight", None)},
            "features": list(FEATURES), "as_of": base["as_of"], "trained_through": cutoff,
            "train_rows": fit_rows, "dvc_tag": base["data_version"],
            "trigger": base["trigger"], "metrics": {
                "holdout_brier": gate["candidate_brier"],
                "holdout_brier_baseline": gate["baseline_brier"],
                "holdout_brier_incumbent": gate["incumbent_brier"]},
            "folds": [], "mlflow_run_id": None,
        }
        if hasattr(cand, "info") and isinstance(cand.info, dict):
            cand.info["version"] = version
        saved = self.registry.save(cand, entry, version)
        if self.use_mlflow:
            from nvda.ml.train import log_mlflow

            run_id = log_mlflow(saved, self.registry, self.mlflow_uri)
            man = self.registry.manifest()
            man["versions"][version]["mlflow_run_id"] = run_id
            self.registry.manifest_path.write_text(json.dumps(man, indent=2) + "\n",
                                                   encoding="utf-8")
        self.registry.promote(version)  # atomic pointer replace
        live = self.serving.reload()
        return _rec("PROMOTE", "PROMOTED", version, candidate_id=cand_id,
                    old_version=inc.version if inc else None,
                    old_sha256=inc.sha256 if inc else None,
                    new_version=version, new_sha256=saved["sha256"],
                    serving_version=live.version if live else None,
                    serving_sha256=live.sha256 if live else None,
                    serving_confirmed=bool(live and live.version == version),
                    artifact=saved["path"], trained_through=cutoff)

    def _reject(self, cand: Any, cand_id: str, gate: dict[str, Any],
                inc: Loaded | None) -> dict[str, Any]:
        path = self.registry.dir / "candidates" / f"{cand_id}.joblib"
        sha = None
        try:  # keep the rejected artifact for provenance; never in the manifest
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(cand, path)
            sha = sha256_file(path)
        except Exception:  # noqa: BLE001
            path = None
        live = self.serving.current
        return _rec("REJECT", "REJECTED", inc.version if inc else None,
                    candidate_id=cand_id, failed_criteria=[k for k, c in
                                                           gate["criteria"].items()
                                                           if not c["passed"]],
                    candidate_artifact=path.as_posix() if path else None,
                    candidate_sha256=sha,
                    serving_version=live.version if live else None,
                    serving_sha256=live.sha256 if live else None)


__all__ = ["DATA_DRIFT", "PERFORMANCE_DRIFT", "Lifecycle", "ServingModel"]

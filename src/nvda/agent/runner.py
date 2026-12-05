"""Replay agent: polls GET /v1/session and runs one decision per OPEN event.

States (``status()["state"]``): IDLE (offline), STARTING, WAITING, PROCESSING, OPEN_DONE,
CLOSED, FINISHED, STOPPED. Tools per new OPEN event, in order:

  FETCH (bars; identity must match the session, else discard and re-poll)
  -> raw snapshot archived -> VALIDATE -> merge history -> settle matured labels
  -> DRIFT_CHECK (actionable alert / pending BLOCKED retrain -> background retrain thread)
  -> PREDICT | ABSTAIN (INVALID_DATA, INSUFFICIENT_DATA, MODEL_UNAVAILABLE only)
  -> persist envelope (state.db) -> SUBMIT -> store receipt.

Idempotence: an event with a stored envelope is never decided again. ``accepted`` ->
nothing to do; ``pending`` (restart or transient give-up) -> resend the SAME stored
payload. Offline mode never builds a client and only reports IDLE.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nvda.agent.client import (
    ApiError,
    ConfigurationError,
    ConflictError,
    ContractError,
    MarketClient,
    TransientError,
)
from nvda.agent.evidence import Evidence, JsonlLog, now_utc, parse_utc
from nvda.agent.store import Store
from nvda.config import Settings
from nvda.data.hashing import canonical_sha256
from nvda.data.history import (
    empty_history,
    load_history,
    merge_snapshot,
    save_history,
    save_raw_snapshot,
)
from nvda.data.labels import add_labels
from nvda.data.loader import LoaderError, load_api_bars
from nvda.data.validation import validate_bars
from nvda.ml.baseline import baseline_prob
from nvda.ml.features import FEATURES, build_features
from nvda.ml.lifecycle import Lifecycle, ServingModel
from nvda.ml.registry import Registry
from nvda.policy import SERVING

log = logging.getLogger("nvda.agent")


class Agent:
    def __init__(self, settings: Settings, models_dir: str | Path | None = None,
                 client: MarketClient | None = None, lifecycle_kw: dict | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.s = settings
        self.dir = Path(settings.evidence_path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sleep = sleep
        self.store = Store(self.dir / "state.db")
        self.registry = Registry(models_dir or os.environ.get("MODELS_DIR", "models"))
        self.serving = ServingModel(self.registry)
        self.lifecycle = Lifecycle(self.registry, self.serving,
                                   self.dir / "lifecycle_state.json", **(lifecycle_kw or {}))
        if settings.is_replay:
            self.client = client or MarketClient(settings.market_api_url,
                                                 settings.market_api_token)
        else:
            self.client = None  # offline: no central client exists at all
        self.evidence = Evidence(self.dir, self.store, settings.roll_no, settings.session_id,
                                 self.client)
        self.pred_log = JsonlLog(self.dir / "predictions.jsonl")
        self.history_path = self.dir / "history.csv"
        self.history = load_history(self.history_path) if self.history_path.is_file() \
            else empty_history()
        self.state = "IDLE" if self.client is None else "STARTING"
        self.last_event_id: str | None = None
        self.last_receipt_id: str | None = None
        self.drift_detected = False
        self.latest_payload: dict[str, Any] | None = None
        self.retrain_thread: threading.Thread | None = None
        self._retrain_lock = threading.Lock()
        self.stop_event = threading.Event()
        self._started = False

    # --- status -------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        cur = self.serving.current
        return {"roll_no": self.s.roll_no, "last_event_id": self.last_event_id,
                "state": self.state, "last_action": self.evidence.last_action,
                "model_version": cur.version if cur else None,
                "drift_detected": self.drift_detected,
                "last_receipt_id": self.last_receipt_id}

    def retraining(self) -> bool:
        t = self.retrain_thread
        return t is not None and t.is_alive()

    # --- lifecycle ------------------------------------------------------------------
    def startup(self) -> None:
        """Load the current model from the registry; state.db / history are already loaded."""
        if self._started:
            return
        self._started = True
        cur = self.serving.reload()
        self.evidence.record("FETCH", "STARTUP", cur.version if cur else None,
                             {"model_loaded": cur is not None,
                              "model_sha256": cur.sha256 if cur else None,
                              "fell_back": cur.fell_back if cur else None,
                              "history_rows": len(self.history),
                              "resumed_events": self.store.events(self.s.session_id or "")},
                             None, central=False)

    def run(self, max_steps: int | None = None) -> None:
        if self.client is None:  # offline: report idle, never touch the network
            self.state = "IDLE"
            if max_steps is None:
                self.stop_event.wait()
            return
        self.startup()
        sender = self.evidence.start_sender(self.stop_event)
        steps = 0
        try:
            while not self.stop_event.is_set():
                wait = self.step()
                steps += 1
                if wait is None or (max_steps is not None and steps >= max_steps):
                    break
                self.stop_event.wait(wait)
        finally:
            self.stop_event.set()
            if sender is not None:
                sender.join(timeout=5)

    def step(self) -> float | None:
        """One poll. Returns seconds until the next poll, or None when finished."""
        if self.client is None:
            self.state = "IDLE"
            return None
        self.startup()
        try:
            sess = self.client.get_session()
        except ConfigurationError as exc:
            self.evidence.record("ERROR", "CONFIGURATION", self._version(),
                                 {"error": str(exc), "where": "GET /v1/session"}, None)
            return self.s.poll_seconds
        except ApiError as exc:
            log.warning("session poll failed: %s", exc)
            return self.s.poll_seconds
        poll = sess.get("poll_seconds") or self.s.poll_seconds
        if parse_utc(sess.get("evidence_deadline_utc")):
            self.evidence.deadline = parse_utc(sess.get("evidence_deadline_utc"))
        phase = sess.get("phase")
        try:
            if phase == "WAITING":
                self.state = "WAITING"
                self._warm_up()
            elif phase == "OPEN":
                self._on_open(sess)
            elif phase == "CLOSED":
                self.state = "CLOSED"
                self._recover_receipt(sess)
            elif phase == "FINISHED":
                return self._on_finished(sess)
        except Exception as exc:  # noqa: BLE001 - one bad poll must not stop the agent
            log.exception("step failed")
            self.evidence.record("ERROR", "EXCEPTION", self._version(),
                                 {"error": f"{type(exc).__name__}: {exc}", "phase": phase},
                                 sess.get("event_id"))
        return float(poll)

    # --- phases -------------------------------------------------------------------
    def _warm_up(self) -> None:
        if self.store.get("warmup_done") == "1":
            return
        resp = self.client.get_bars(self.s.bars_limit)
        bars = (resp.body or {}).get("bars")
        save_raw_snapshot(json.dumps(resp.body, ensure_ascii=False), self.dir, None)
        report = validate_bars(load_api_bars(bars))
        merged = merge_snapshot(self.history, report.valid_rows, report.first_date)
        self._set_history(merged.history)
        self.store.put("warmup_done", "1")
        self.evidence.record("FETCH", "WARMUP", self._version(),
                             {"n_bars": len(bars or []), "n_valid": report.n_valid,
                              "n_invalid": report.n_invalid}, None, central=False)

    def _on_open(self, sess: dict[str, Any]) -> None:
        eid, sid = sess.get("event_id"), self.s.session_id
        self.last_event_id = eid
        stored = self.store.get_event(sid, eid)
        if stored is not None:
            if self.latest_payload is None:  # restart: expose the stored envelope again
                self.latest_payload = stored["payload"]
            if stored["status"] == "pending":  # restart / transient give-up: same payload
                self._submit(stored["payload"], sess, resend=True)
            self.state = "OPEN_DONE"
            return
        self.state = "PROCESSING"
        self._process_event(sess)

    def _recover_receipt(self, sess: dict[str, Any]) -> None:
        eid = sess.get("event_id")
        stored = self.store.get_event(self.s.session_id, eid) if eid else None
        if stored is not None and stored["status"] == "pending":
            self._submit(stored["payload"], sess, resend=True)  # identical retry only

    def _on_finished(self, sess: dict[str, Any]) -> float | None:
        self.state = "FINISHED"
        if self.store.get("finished_settled") != "1":
            try:
                resp = self.client.get_bars(self.s.bars_limit)
                save_raw_snapshot(json.dumps(resp.body, ensure_ascii=False), self.dir,
                                  "finished")
                report = validate_bars(load_api_bars((resp.body or {}).get("bars")),
                                       as_of=sess.get("as_of"))
                merged = merge_snapshot(self.history, report.valid_rows, report.first_date)
                self._set_history(merged.history)
                n = self._settle()
                self.evidence.record("FETCH", "FINAL_SETTLE", self._version(),
                                     {"settled": n, "as_of": sess.get("as_of")}, None,
                                     central=False)
            except (ApiError, LoaderError, ValueError) as exc:
                log.warning("final settle failed: %s", exc)
            self.store.put("finished_settled", "1")
        # prediction polling stops; only evidence delivery continues until the cutoff
        self.evidence.flush()
        pending = self.store.outbox_counts().get("pending", 0)
        if self.evidence.expired() or (pending == 0 and not self.retraining()):
            self.state = "STOPPED"
            return None
        return float(sess.get("poll_seconds") or self.s.poll_seconds)

    # --- the decision for one new event -------------------------------------------------
    def _process_event(self, sess: dict[str, Any]) -> None:
        t0 = time.monotonic()
        eid, as_of = sess["event_id"], sess["as_of"]
        deadline = parse_utc(sess.get("deadline_utc"))
        resp = self.client.get_bars(self.s.bars_limit, deadline=deadline)
        body = resp.body if isinstance(resp.body, dict) else {}
        ident = {k: body.get(k) for k in ("session_id", "event_id", "as_of")}
        expected = {"session_id": sess.get("session_id"), "event_id": eid, "as_of": as_of}
        if ident != expected or sess.get("session_id") != self.s.session_id:
            self.evidence.record("FETCH", "MISMATCH_DISCARDED", self._version(),
                                 {"expected": expected, "received": ident,
                                  "configured_session_id": self.s.session_id}, eid)
            return  # discard; the next poll re-reads the session
        snap = save_raw_snapshot(json.dumps(body, ensure_ascii=False), self.dir, eid)
        raw_bars = body.get("bars")
        data_sha = canonical_sha256(raw_bars) if isinstance(raw_bars, list) else None
        self.evidence.record("FETCH", "OK", self._version(),
                             {"n_bars": len(raw_bars) if isinstance(raw_bars, list) else None,
                              "snapshot": snap.relative_to(self.dir).as_posix(),
                              "data_sha256": data_sha, "attempts": resp.attempts}, eid,
                             central=False)

        # VALIDATE
        try:
            report = validate_bars(load_api_bars(raw_bars), as_of=as_of)
            asof_valid = as_of in set(report.valid_rows["date"])
            vdetails = {**report.to_dict(), "as_of_row_valid": asof_valid}
        except (LoaderError, ValueError) as exc:
            report, asof_valid, vdetails = None, False, {"error": str(exc)}
        bad = report is None or report.n_invalid > 0
        self.evidence.record("VALIDATE", "FAILED" if bad else "OK", self._version(),
                             vdetails, eid, central=bad)

        # merge history (latest snapshot authoritative), then settle matured labels
        if report is not None:
            merged = merge_snapshot(self.history, report.valid_rows, report.first_date)
            self._set_history(merged.history)
        settled = self._settle()

        # DRIFT_CHECK (invalid rows already excluded) and background retraining
        hist = self.history
        drift = self.lifecycle.check_drift(hist, self.store.matured(self.s.session_id), eid)
        drift["details"]["settled_now"] = settled
        self.drift_detected = bool(drift["details"]["detected"])
        drift_eid = self.evidence.record("DRIFT_CHECK", drift["outcome"], drift["model_version"],
                                         drift["details"], eid)
        trigger = None
        if drift["details"]["actionable"]:
            trigger = {"event_id": eid, "reason": "drift", "trigger_evidence_id": drift_eid,
                       "drift_event_index": drift["details"]["event_index"]}
        elif self.lifecycle.state.get("pending_retrain"):
            trigger = {**self.lifecycle.state["pending_retrain"], "resumed_at_event": eid}
        if trigger is not None:
            self._start_retrain(hist.copy(), as_of, trigger, eid, data_sha)

        # PREDICT or ABSTAIN
        payload = self._decide(sess, hist, asof_valid, data_sha, eid)
        payload["drift_detected"] = self.drift_detected
        if self.store.save_pending(payload):  # persist BEFORE sending
            self.latest_payload = payload
            self._submit(payload, sess, resend=False, latency=time.monotonic() - t0)

    def _decide(self, sess: dict[str, Any], hist: pd.DataFrame, asof_valid: bool,
                data_sha: str | None, eid: str) -> dict[str, Any]:
        cur = self.serving.current
        as_of = sess["as_of"]
        trained_through = self._trained_through(cur)
        env = {"schema_version": "1.0", "roll_no": self.s.roll_no,
               "session_id": self.s.session_id, "event_id": eid, "symbol": "NVDA",
               "as_of": as_of, "target_date": sess.get("next_session"),
               "status": "ABSTAINED", "direction": None, "probability_up": None,
               "model_version": cur.version if cur else None,
               "model_sha256": cur.sha256 if cur else None,
               "trained_through": trained_through, "data_sha256": data_sha,
               "drift_detected": self.drift_detected, "reason_code": None}

        def abstain(code: str, **why: Any) -> dict[str, Any]:
            env["reason_code"] = code
            self.evidence.record("ABSTAIN", code, env["model_version"], why, eid)
            return env

        if not asof_valid or data_sha is None:
            return abstain("INVALID_DATA", as_of_row_valid=asof_valid,
                           data_sha256=data_sha)
        if cur is None:
            return abstain("MODEL_UNAVAILABLE", reason="no loadable model in registry")
        if trained_through is not None and trained_through > as_of:
            return abstain("MODEL_UNAVAILABLE", reason="model trained past as_of (leakage)",
                           trained_through=trained_through)
        upto = hist[hist["date"] <= as_of]
        if len(upto) < SERVING.min_history_bars:
            return abstain("INSUFFICIENT_DATA", history_rows=len(upto),
                           min_history_bars=SERVING.min_history_bars)
        feats = build_features(upto)
        if feats.empty or feats["date"].iloc[-1] != as_of:
            return abstain("INSUFFICIENT_DATA", reason="features unavailable for as_of row")
        labels = add_labels(upto)
        p_base = baseline_prob(labels["label"].dropna().astype(int).tolist())
        try:
            p = float(cur.model.predict_proba(feats.tail(1)[["date", *FEATURES]],
                                              np.array([p_base]))[0])
        except Exception as exc:  # noqa: BLE001
            return abstain("MODEL_UNAVAILABLE", error=f"{type(exc).__name__}: {exc}")
        if not math.isfinite(p) or not 0.0 <= p <= 1.0:
            return abstain("MODEL_UNAVAILABLE", error=f"invalid probability {p!r}")
        p = round(p, 6)
        env.update(status="PREDICTED", direction="UP" if p > 0.5 else "DOWN",
                   probability_up=p, reason_code="OK")
        self.store.add_prediction(self.s.session_id, eid, as_of, p, p_base)
        self.evidence.record("PREDICT", "PREDICTED", cur.version,
                             {"probability_up": p, "p_base": p_base,
                              "direction": env["direction"], "features_date": as_of,
                              "model_sha256": cur.sha256}, eid, central=False)
        return env

    def _submit(self, payload: dict[str, Any], sess: dict[str, Any], resend: bool,
                latency: float | None = None) -> None:
        sid, eid = payload["session_id"], payload["event_id"]

        def on_attempt(n: int, status: int | None, body: Any, error: str | None) -> None:
            ok = status is not None and 200 <= status < 300
            if error is None and not ok and isinstance(body, dict):
                error = f"{body.get('error_code')}: {body.get('message')}"
            self.pred_log.append({"timestamp_utc": now_utc(), "roll_no": payload["roll_no"],
                                  "session_id": sid, "event_id": eid, "attempt_no": n,
                                  "payload": payload, "http_status": status,
                                  "receipt": body if ok else None, "error": error,
                                  "resend": resend})

        outcome, details, receipt = "ACCEPTED", {"resend": resend}, None
        try:
            resp = self.client.post_prediction(payload, parse_utc(sess.get("deadline_utc")),
                                               on_attempt=on_attempt)
            receipt = resp.body
            self.store.set_event_status(sid, eid, "accepted", receipt)
            self.last_receipt_id = (receipt or {}).get("receipt_id")
            details.update(http_status=resp.status, receipt=receipt, attempts=resp.attempts)
        except (ConflictError, ContractError) as exc:
            outcome = "REJECTED"
            self.store.set_event_status(sid, eid, "failed", error=str(exc))
            details.update(http_status=exc.status, error=str(exc))
        except (ConfigurationError, TransientError, ApiError) as exc:
            outcome = "RETRY_LATER"  # stays pending: same payload resent on the next poll
            self.store.set_event_status(sid, eid, "pending", error=str(exc))
            details.update(http_status=exc.status, error=str(exc))
        if latency is not None:
            details["processing_seconds"] = round(latency, 4)
        self.evidence.record("SUBMIT", outcome, payload.get("model_version"),
                             {**details, "status": payload["status"],
                              "reason_code": payload["reason_code"]}, eid,
                             central=outcome != "ACCEPTED")

    # --- helpers --------------------------------------------------------------------
    def _start_retrain(self, hist: pd.DataFrame, as_of: str, trigger: dict[str, Any],
                       eid: str, data_sha: str | None) -> None:
        with self._retrain_lock:
            if self.retraining():  # one at a time; keep the request pending for later
                self.lifecycle.state["pending_retrain"] = trigger
                self.evidence.record("RETRAIN_REQUESTED", "DEFERRED_RUNNING", self._version(),
                                     {"trigger": trigger, "reason": "retrain in progress"},
                                     eid)
                return
            data_version = f"replay:{eid}:{(data_sha or 'none')[:12]}"
            self.retrain_thread = threading.Thread(
                target=self._retrain, args=(hist, as_of, trigger, eid, data_version),
                name="retrain", daemon=True)
            self.retrain_thread.start()

    def _retrain(self, hist: pd.DataFrame, as_of: str, trigger: dict[str, Any], eid: str,
                 data_version: str) -> None:
        try:
            for rec in self.lifecycle.request_retrain(hist, as_of, trigger, data_version):
                self.evidence.record(rec["action"], rec["outcome"], rec["model_version"],
                                     rec["details"], eid)
        except Exception as exc:  # noqa: BLE001 - incumbent keeps serving
            log.exception("retrain crashed")
            self.evidence.record("ERROR", "RETRAIN_CRASHED", self._version(),
                                 {"error": f"{type(exc).__name__}: {exc}",
                                  "trigger": trigger}, eid)

    def _settle(self) -> int:
        """Label earlier PREDICTED events whose next valid close is now visible."""
        pending = self.store.unsettled(self.s.session_id)
        if not pending or self.history.empty:
            return 0
        lab = add_labels(self.history).set_index("date")
        n = 0
        for item in pending:
            if item["as_of"] in lab.index and pd.notna(lab.at[item["as_of"], "label"]):
                self.store.settle(self.s.session_id, item["event_id"],
                                  int(lab.at[item["as_of"], "label"]),
                                  str(lab.at[item["as_of"], "label_date"]))
                n += 1
        return n

    def _set_history(self, df: pd.DataFrame) -> None:
        self.history = df.reset_index(drop=True)
        save_history(self.history, self.history_path)

    def _version(self) -> str | None:
        cur = self.serving.current
        return cur.version if cur else None

    def _trained_through(self, cur: Any) -> str | None:
        if cur is None:
            return None
        entry = self.registry.manifest()["versions"].get(cur.version, {})
        tt = entry.get("trained_through") or getattr(cur.model, "info", {}).get(
            "trained_through")
        return str(tt) if tt else None


def main() -> None:  # pragma: no cover - container entry point
    from nvda.config import load_settings

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    Agent(load_settings()).run()


if __name__ == "__main__":  # pragma: no cover
    main()

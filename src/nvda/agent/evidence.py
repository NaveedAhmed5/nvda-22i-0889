"""Local JSONL traces and the central evidence outbox (POST /v1/agent-events).

- Every agent step is appended to ``agent_events.jsonl`` (UTF-8, one object per line).
- Actions that the SPEC requires centrally (DRIFT_CHECK for each processed event,
  validation failures, retraining/quality/promotion records, abstentions, errors) are
  also wrapped in the exact evidence envelope and stored in the SQLite outbox.
- A separate sender (``flush``; a daemon thread in production) posts the outbox with
  the evidence deadline as cutoff, so evidence never delays a prediction. Receipts and
  failures go to ``agent_receipts.jsonl``. Offline mode has no client: nothing is sent.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nvda.agent.client import ApiError, MarketClient, TransientError
from nvda.agent.store import Store

log = logging.getLogger("nvda.evidence")
MAX_EVIDENCE_BYTES = 64 * 1024
SAFE_BYTES = 60 * 1024  # stay well under the 64 KiB limit
CENTRAL_ACTIONS = {"DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE",
                   "REJECT", "ABSTAIN", "ERROR"}
_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]")


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class JsonlLog:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, obj: dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False, default=str, allow_nan=False)
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")


def _clean(obj: Any) -> Any:
    """JSON-safe copy (NaN/inf -> None) so allow_nan=False never fails."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    return str(obj)


def fit_size(envelope: dict[str, Any]) -> dict[str, Any]:
    """Keep the body < 64 KiB: drop oversized detail values, keep a local reference."""
    if len(json.dumps(envelope, ensure_ascii=False).encode("utf-8")) <= SAFE_BYTES:
        return envelope
    small = {k: v for k, v in envelope["details"].items()
             if len(json.dumps(v, ensure_ascii=False).encode("utf-8")) <= 2048}
    small.update({"truncated": True, "full_record": "agent_events.jsonl",
                  "dropped_keys": sorted(set(envelope["details"]) - set(small))})
    return {**envelope, "details": small}


class Evidence:
    def __init__(self, evidence_dir: str | Path, store: Store, roll_no: str | None,
                 session_id: str | None, client: MarketClient | None = None):
        self.dir = Path(evidence_dir)
        self.store, self.roll_no, self.session_id, self.client = (store, roll_no, session_id,
                                                                  client)
        self.events_log = JsonlLog(self.dir / "agent_events.jsonl")
        self.receipts_log = JsonlLog(self.dir / "agent_receipts.jsonl")
        self.deadline: float | None = None  # evidence_deadline_utc (epoch), when announced
        self._wake = threading.Event()
        self._flush_lock = threading.Lock()
        self.last_action: str | None = None
        # Observers called as fn(action, outcome, model_version, details) after each
        # record (the API's Prometheus metrics subscribe here; agent code stays unaware).
        self.listeners: list = []

    # --- record -----------------------------------------------------------------
    def record(self, action: str, outcome: str, model_version: str | None,
               details: dict[str, Any], event_id: str | None,
               central: bool | None = None) -> str | None:
        """Append to agent_events.jsonl; queue centrally if required. Returns evidence_id."""
        details = _clean(details)
        ts = now_utc()
        central = action in CENTRAL_ACTIONS if central is None else central
        evidence_id = None
        if central and self.client is not None:
            seq = self.store.next_seq()
            evidence_id = (f"{_SAFE_ID.sub('_', event_id or 'session')}-{seq:06d}-"
                           f"{action.lower()}")[:128]
            env = fit_size({"schema_version": "1.0", "roll_no": self.roll_no,
                            "session_id": self.session_id, "event_id": event_id,
                            "evidence_id": evidence_id, "timestamp_utc": ts,
                            "action": action, "outcome": outcome,
                            "model_version": model_version, "details": details})
            self.store.outbox_add(seq, env)
            self._wake.set()
        self.events_log.append({"timestamp_utc": ts, "roll_no": self.roll_no,
                                "session_id": self.session_id, "event_id": event_id,
                                "action": action, "outcome": outcome,
                                "model_version": model_version, "details": details,
                                "evidence_id": evidence_id})
        self.last_action = action
        log.info("%s %s %s", event_id, action, outcome)
        for fn in self.listeners:
            try:
                fn(action, outcome, model_version, details)
            except Exception:  # noqa: BLE001 - metrics must never break the agent
                log.exception("evidence listener failed")
        return evidence_id

    # --- delivery ---------------------------------------------------------------
    def expired(self) -> bool:
        return self.deadline is not None and time.time() >= self.deadline

    def flush(self) -> int:
        """Post every pending envelope once (transient failures stay pending)."""
        if self.client is None or self.expired():
            return 0
        sent = 0
        with self._flush_lock:
            for item in self.store.outbox_pending():
                env = item["payload"]
                status, receipt, error = None, None, None
                try:
                    resp = self.client.post_agent_event(env, deadline=self.deadline)
                    status, receipt = resp.status, resp.body
                    self.store.outbox_mark(item["evidence_id"], "accepted", receipt)
                    sent += 1
                except TransientError as exc:
                    status, error = exc.status, str(exc)
                    self.store.outbox_mark(item["evidence_id"], "pending", error=error)
                    self._log_receipt(env, status, None, error)
                    break  # server unavailable: retry the rest later
                except ApiError as exc:  # 401/403/409/413/422: do not blind-retry
                    status, error = exc.status, str(exc)
                    self.store.outbox_mark(item["evidence_id"], "failed", error=error)
                self._log_receipt(env, status, receipt, error)
        return sent

    def _log_receipt(self, env: dict, status: int | None, receipt: Any,
                     error: str | None) -> None:
        self.receipts_log.append({"timestamp_utc": now_utc(), "evidence_id": env["evidence_id"],
                                  "payload": env, "http_status": status, "receipt": receipt,
                                  "error": error})

    def run_sender(self, stop: threading.Event, interval: float = 2.0) -> None:
        """Background delivery loop; never runs on the prediction path."""
        while not stop.is_set() and not self.expired():
            try:
                self.flush()
            except Exception:  # noqa: BLE001 - delivery must never crash the agent
                log.exception("evidence flush failed")
            self._wake.wait(interval)
            self._wake.clear()

    def start_sender(self, stop: threading.Event) -> threading.Thread | None:
        if self.client is None:
            return None
        t = threading.Thread(target=self.run_sender, args=(stop,), name="evidence-sender",
                             daemon=True)
        t.start()
        return t

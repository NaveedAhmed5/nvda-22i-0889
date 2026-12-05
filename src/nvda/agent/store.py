"""Durable agent state in SQLite (``EVIDENCE_PATH/state.db``); survives restarts.

Tables:
- ``events``: one row per (session_id, event_id): the exact prediction envelope persisted
  BEFORE the first POST, its status (pending -> accepted | failed) and the receipt.
  A stored row is the decision for that event; it is never regenerated.
- ``predictions``: PREDICTED events awaiting their label, and matured outcomes (y set).
- ``outbox``: central evidence envelopes (pending -> accepted | failed) with receipts.
- ``kv``: small counters/flags (evidence sequence, warm-up done).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  session_id TEXT NOT NULL, event_id TEXT NOT NULL, as_of TEXT, target_date TEXT,
  payload_json TEXT NOT NULL, status TEXT NOT NULL, receipt_json TEXT, error TEXT,
  created_utc TEXT NOT NULL, updated_utc TEXT NOT NULL,
  PRIMARY KEY (session_id, event_id));
CREATE TABLE IF NOT EXISTS predictions (
  session_id TEXT NOT NULL, event_id TEXT NOT NULL, as_of TEXT NOT NULL,
  p REAL NOT NULL, p_base REAL NOT NULL, y INTEGER, label_date TEXT,
  PRIMARY KEY (session_id, event_id));
CREATE TABLE IF NOT EXISTS outbox (
  evidence_id TEXT PRIMARY KEY, seq INTEGER NOT NULL, payload_json TEXT NOT NULL,
  status TEXT NOT NULL, receipt_json TEXT, attempts INTEGER NOT NULL DEFAULT 0,
  error TEXT);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
"""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _q(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    # --- events -----------------------------------------------------------------
    def get_event(self, session_id: str, event_id: str) -> dict[str, Any] | None:
        rows = self._q("SELECT payload_json, status, receipt_json, error FROM events "
                       "WHERE session_id=? AND event_id=?", (session_id, event_id))
        if not rows:
            return None
        payload, status, receipt, error = rows[0]
        return {"payload": json.loads(payload), "status": status,
                "receipt": json.loads(receipt) if receipt else None, "error": error}

    def save_pending(self, payload: dict[str, Any]) -> bool:
        """Persist the envelope before sending. False if this event already has one."""
        t = _now()
        with self._lock:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO events VALUES (?,?,?,?,?,'pending',NULL,NULL,?,?)",
                (payload["session_id"], payload["event_id"], payload["as_of"],
                 payload["target_date"], json.dumps(payload, sort_keys=True), t, t))
            return cur.rowcount == 1

    def set_event_status(self, session_id: str, event_id: str, status: str,
                         receipt: dict | None = None, error: str | None = None) -> None:
        self._q("UPDATE events SET status=?, receipt_json=COALESCE(?, receipt_json), error=?,"
                " updated_utc=? WHERE session_id=? AND event_id=?",
                (status, json.dumps(receipt) if receipt is not None else None, error, _now(),
                 session_id, event_id))

    def events(self, session_id: str) -> list[dict[str, Any]]:
        rows = self._q("SELECT event_id, status, receipt_json FROM events WHERE session_id=?"
                       " ORDER BY event_id", (session_id,))
        return [{"event_id": e, "status": s, "receipt": json.loads(r) if r else None}
                for e, s, r in rows]

    # --- predictions awaiting labels --------------------------------------------
    def add_prediction(self, session_id: str, event_id: str, as_of: str, p: float,
                       p_base: float) -> None:
        self._q("INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,NULL,NULL)",
                (session_id, event_id, as_of, p, p_base))

    def unsettled(self, session_id: str) -> list[dict[str, Any]]:
        rows = self._q("SELECT event_id, as_of FROM predictions WHERE session_id=? AND y IS "
                       "NULL ORDER BY as_of", (session_id,))
        return [{"event_id": e, "as_of": a} for e, a in rows]

    def settle(self, session_id: str, event_id: str, y: int, label_date: str) -> None:
        self._q("UPDATE predictions SET y=?, label_date=? WHERE session_id=? AND event_id=?",
                (int(y), label_date, session_id, event_id))

    def matured(self, session_id: str) -> list[dict[str, Any]]:
        rows = self._q("SELECT event_id, as_of, p, p_base, y FROM predictions WHERE "
                       "session_id=? AND y IS NOT NULL ORDER BY as_of", (session_id,))
        return [{"event_id": e, "as_of": a, "p": p, "p_base": pb, "y": y}
                for e, a, p, pb, y in rows]

    # --- evidence outbox ---------------------------------------------------------
    def next_seq(self) -> int:
        with self._lock:
            row = self._db.execute("SELECT value FROM kv WHERE key='evidence_seq'").fetchone()
            n = int(row[0]) + 1 if row else 1
            self._db.execute("INSERT OR REPLACE INTO kv VALUES ('evidence_seq', ?)", (str(n),))
            return n

    def outbox_add(self, seq: int, envelope: dict[str, Any]) -> None:
        self._q("INSERT OR IGNORE INTO outbox (evidence_id, seq, payload_json, status) "
                "VALUES (?,?,?,'pending')", (envelope["evidence_id"], seq,
                                             json.dumps(envelope, ensure_ascii=False)))

    def outbox_pending(self) -> list[dict[str, Any]]:
        rows = self._q("SELECT evidence_id, payload_json FROM outbox WHERE status='pending' "
                       "ORDER BY seq")
        return [{"evidence_id": e, "payload": json.loads(p)} for e, p in rows]

    def outbox_mark(self, evidence_id: str, status: str, receipt: dict | None = None,
                    error: str | None = None) -> None:
        self._q("UPDATE outbox SET status=?, receipt_json=?, error=?, attempts=attempts+1 "
                "WHERE evidence_id=?", (status, json.dumps(receipt) if receipt else None,
                                        error, evidence_id))

    def outbox_counts(self) -> dict[str, int]:
        return dict(self._q("SELECT status, COUNT(*) FROM outbox GROUP BY status"))

    # --- kv -----------------------------------------------------------------------
    def get(self, key: str) -> str | None:
        rows = self._q("SELECT value FROM kv WHERE key=?", (key,))
        return rows[0][0] if rows else None

    def put(self, key: str, value: str) -> None:
        self._q("INSERT OR REPLACE INTO kv VALUES (?, ?)", (key, value))

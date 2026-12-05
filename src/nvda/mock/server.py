"""DEV-ONLY mock of the instructor API (docs/SPEC.md shared integration contract v1/v2).

Replays the last ``n_events + 1`` rows of the CSV: rows before them are warm-up history
(WAITING), then OPEN evt-0001 .. evt-N each release one completed session, separated by
CLOSED, then FINISHED (null event_id / next_session / deadline_utc, final bar visible,
``evidence_deadline_utc`` set).

Scenarios (env or ``MockConfig``):
- ``MOCK_MALFORMED_EVENT=k``: at event k the snapshot has a null close (latest bar), a
  negative volume, high < low and a duplicate date; event k+1 serves the repaired data.
- ``MOCK_VOL_SHIFT_EVENT=k``: from event k the released daily returns are tripled.
- ``MOCK_503_EVENT=k``: the first GET /v1/bars during event k returns 503 (Retry-After 1).

Run: ``python -m nvda.mock.server`` (port ``MOCK_PORT``, default 9000).
Dev/test helpers (not part of the contract): POST /mock/advance, GET /mock/state.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from nvda.data.loader import load_csv
from nvda.data.validation import validate_bars

PRED_KEYS = ("schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of",
             "target_date", "status", "direction", "probability_up", "model_version",
             "model_sha256", "trained_through", "data_sha256", "drift_detected",
             "reason_code")
EVIDENCE_KEYS = ("schema_version", "roll_no", "session_id", "event_id", "evidence_id",
                 "timestamp_utc", "action", "outcome", "model_version", "details")
ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN",
           "QUALITY_CHECK", "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
ABSTAIN_REASONS = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
MAX_EVIDENCE_BYTES = 64 * 1024


@dataclass
class MockConfig:
    csv_path: str = "data/train.csv"
    token: str = "dev-token"
    session_id: str = "mock-01"
    roll_no: str = "22i-0889"
    n_events: int = 10
    deadline_seconds: float = 90.0
    advance_seconds: float = 0.0  # 0 = manual advance only (POST /mock/advance)
    poll_seconds: int = 5
    malformed_event: int | None = None
    vol_shift_event: int | None = None
    fail_503_event: int | None = None

    @classmethod
    def from_env(cls) -> MockConfig:
        def opt_int(k: str) -> int | None:
            v = os.environ.get(k, "").strip()
            return int(v) if v else None

        return cls(
            csv_path=os.environ.get("MOCK_CSV_PATH", cls.csv_path),
            token=os.environ.get("MOCK_TOKEN", cls.token),
            session_id=os.environ.get("MOCK_SESSION_ID", cls.session_id),
            roll_no=os.environ.get("MOCK_ROLL_NO", cls.roll_no),
            n_events=int(os.environ.get("MOCK_N_EVENTS", cls.n_events)),
            deadline_seconds=float(os.environ.get("MOCK_DEADLINE_SECONDS", 90)),
            advance_seconds=float(os.environ.get("MOCK_ADVANCE_SECONDS", 0)),
            poll_seconds=int(os.environ.get("MOCK_POLL_SECONDS", 5)),
            malformed_event=opt_int("MOCK_MALFORMED_EVENT"),
            vol_shift_event=opt_int("MOCK_VOL_SHIFT_EVENT"),
            fail_503_event=opt_int("MOCK_503_EVENT"),
        )


def _iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _err(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error_code": code, "message": message}, status, headers=headers)


class MockState:
    def __init__(self, cfg: MockConfig):
        self.cfg = cfg
        valid = validate_bars(load_csv(cfg.csv_path)).valid_rows
        bars = [{"date": str(r["date"]), "open": float(r["open"]), "high": float(r["high"]),
                 "low": float(r["low"]), "close": float(r["close"]),
                 "volume": int(r["volume"])} for r in valid.to_dict("records")]
        n = cfg.n_events
        if len(bars) < n + 2:
            raise ValueError("CSV too short for the requested number of events")
        self.warm = len(bars) - (n + 1)  # rows visible during WAITING
        if cfg.vol_shift_event:
            bars = self._shift_vol(bars, self.warm + cfg.vol_shift_event - 1)
        self.bars = bars
        self.lock = threading.Lock()
        self.phase = "WAITING"
        self.event = 0  # index of the latest released event (1..n)
        self.phase_started = time.monotonic()
        self.deadline: datetime | None = None
        self.evidence_deadline: datetime | None = None
        self.predictions: dict[tuple, dict] = {}
        self.evidence: dict[tuple, dict] = {}
        self.fail_503_done = False
        self.bars_calls = 0

    @staticmethod
    def _shift_vol(bars: list[dict], start: int) -> list[dict]:
        out = [dict(b) for b in bars[:start]]
        prev_true, prev_new = bars[start - 1]["close"], out[-1]["close"]
        for b in bars[start:]:
            ratio = prev_new * math.exp(3 * math.log(b["close"] / prev_true)) / b["close"]
            prev_true = b["close"]
            nb = {**b, **{k: round(b[k] * ratio, 4) for k in ("open", "high", "low", "close")}}
            prev_new = nb["close"]
            out.append(nb)
        return out

    # --- phase machine --------------------------------------------------------------
    def advance(self) -> None:
        if self.phase in ("WAITING", "CLOSED"):
            if self.event >= self.cfg.n_events:
                self.phase = "FINISHED"
                self.evidence_deadline = datetime.now(UTC) + timedelta(minutes=10)
                self.deadline = None
            else:
                self.event += 1
                self.phase = "OPEN"
                self.deadline = datetime.now(UTC) + timedelta(seconds=self.cfg.deadline_seconds)
        elif self.phase == "OPEN":
            self.phase = "CLOSED"
        self.phase_started = time.monotonic()

    def tick(self) -> None:
        if self.cfg.advance_seconds <= 0:
            if self.phase == "OPEN" and self.deadline and datetime.now(UTC) > self.deadline:
                self.phase = "CLOSED"
            return
        while self.phase != "FINISHED":
            limit = (self.cfg.deadline_seconds if self.phase == "OPEN"
                     else self.cfg.advance_seconds)
            if time.monotonic() - self.phase_started < limit:
                break
            self.advance()

    # --- views ----------------------------------------------------------------------
    def event_id(self) -> str | None:
        return f"evt-{self.event:04d}" if self.phase in ("OPEN", "CLOSED") else None

    def visible_count(self) -> int:
        if self.phase == "WAITING":
            return self.warm
        if self.phase == "FINISHED":
            return self.warm + self.cfg.n_events + 1
        return self.warm + self.event

    def as_of(self) -> str | None:
        return None if self.phase == "WAITING" else self.bars[self.visible_count() - 1]["date"]

    def session(self) -> dict[str, Any]:
        open_like = self.phase in ("OPEN", "CLOSED")
        return {
            "session_id": self.cfg.session_id, "symbol": "NVDA", "mode": "REPLAY",
            "phase": self.phase, "as_of": self.as_of(),
            "next_session": self.bars[self.visible_count()]["date"] if open_like else None,
            "event_id": self.event_id(),
            "deadline_utc": _iso(self.deadline) if open_like and self.deadline else None,
            "poll_seconds": self.cfg.poll_seconds,
            "evidence_deadline_utc": (_iso(self.evidence_deadline)
                                      if self.evidence_deadline else None),
        }

    def snapshot(self, limit: int) -> list[dict]:
        visible = [dict(b) for b in self.bars[: self.visible_count()]]
        if self.cfg.malformed_event and self.phase in ("OPEN", "CLOSED") \
                and self.event == self.cfg.malformed_event:
            visible[-1]["close"] = None  # null close on the newly released bar
            visible[-2]["volume"] = -1000  # negative volume
            visible[-3]["high"], visible[-3]["low"] = visible[-3]["low"], visible[-3]["high"]
            visible.insert(-4, dict(visible[-5]))  # duplicate date
        return visible[-limit:]


def create_app(cfg: MockConfig | None = None) -> FastAPI:
    cfg = cfg or MockConfig.from_env()
    st = MockState(cfg)
    app = FastAPI(title="NVDA instructor API mock (dev only)")
    app.state.mock = st

    def auth(request: Request) -> JSONResponse | None:
        if request.headers.get("authorization") != f"Bearer {cfg.token}":
            return _err(401, "UNAUTHORIZED", "invalid or missing bearer token")
        return None

    @app.get("/v1/session")
    def session(request: Request):
        if (r := auth(request)) is not None:
            return r
        with st.lock:
            st.tick()
            return st.session()

    @app.get("/v1/bars")
    def bars(request: Request, limit: int = 750):
        if (r := auth(request)) is not None:
            return r
        if not 1 <= limit <= 1500:
            return _err(422, "INVALID_LIMIT", "limit must be 1..1500")
        with st.lock:
            st.tick()
            st.bars_calls += 1
            if (cfg.fail_503_event and st.event == cfg.fail_503_event
                    and st.phase == "OPEN" and not st.fail_503_done):
                st.fail_503_done = True
                return _err(503, "UNAVAILABLE", "temporary outage", {"Retry-After": "1"})
            return {"session_id": cfg.session_id, "event_id": st.event_id(),
                    "as_of": st.as_of(), "bars": st.snapshot(limit)}

    async def body_json(request: Request) -> tuple[Any, bytes]:
        raw = await request.body()
        try:
            return json.loads(raw), raw
        except ValueError:
            return None, raw

    def identity(p: dict) -> JSONResponse | None:
        if p.get("roll_no") != cfg.roll_no or p.get("session_id") != cfg.session_id:
            return _err(403, "IDENTITY_MISMATCH", "roll_no/session_id do not match")
        return None

    @app.post("/v1/predictions")
    async def predictions(request: Request):
        if (r := auth(request)) is not None:
            return r
        p, _ = await body_json(request)
        if not isinstance(p, dict) or set(p) != set(PRED_KEYS) or p["schema_version"] != "1.0":
            return _err(422, "INVALID_PAYLOAD", "missing/extra keys or bad schema_version")
        if (r := identity(p)) is not None:
            return r
        if p["status"] == "PREDICTED":
            prob = p["probability_up"]
            ok = (isinstance(prob, int | float) and not isinstance(prob, bool)
                  and math.isfinite(prob) and 0 <= prob <= 1
                  and p["direction"] == ("UP" if prob > 0.5 else "DOWN"))
        elif p["status"] == "ABSTAINED":
            ok = (p["direction"] is None and p["probability_up"] is None
                  and p["reason_code"] in ABSTAIN_REASONS)
        else:
            ok = False
        if not ok or not isinstance(p["drift_detected"], bool):
            return _err(422, "INVALID_PAYLOAD", "inconsistent status/direction/probability")
        key = (p["session_id"], p["roll_no"], p["event_id"])
        with st.lock:
            st.tick()
            if key in st.predictions:
                prev = st.predictions[key]
                if prev["payload"] == p:
                    return JSONResponse(prev["receipt"], 200)
                return _err(409, "CONFLICT", "a different payload was already accepted")
            if st.phase != "OPEN" or p["event_id"] != st.event_id():
                return _err(409, "EVENT_CLOSED", "event is not open")
            if p["as_of"] != st.as_of() or p["target_date"] != st.session()["next_session"]:
                return _err(422, "INVALID_DATES", "as_of/target_date do not match the event")
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(datetime.now(UTC)),
                       "status": "ACCEPTED"}
            st.predictions[key] = {"payload": p, "receipt": receipt}
            return JSONResponse(receipt, 201)

    @app.post("/v1/agent-events")
    async def agent_events(request: Request):
        if (r := auth(request)) is not None:
            return r
        p, raw = await body_json(request)
        if len(raw) > MAX_EVIDENCE_BYTES:
            return _err(413, "TOO_LARGE", "request body exceeds 64 KiB")
        if (not isinstance(p, dict) or set(p) != set(EVIDENCE_KEYS)
                or p["schema_version"] != "1.0" or p["action"] not in ACTIONS
                or not isinstance(p["details"], dict)
                or not isinstance(p["evidence_id"], str)
                or not 1 <= len(p["evidence_id"]) <= 128
                or not isinstance(p["outcome"], str) or not p["outcome"]):
            return _err(422, "INVALID_PAYLOAD", "evidence envelope invalid")
        if (r := identity(p)) is not None:
            return r
        key = (p["session_id"], p["roll_no"], p["evidence_id"])
        with st.lock:
            if key in st.evidence:
                prev = st.evidence[key]
                if prev["payload"] == p:
                    return JSONResponse(prev["receipt"], 200)
                return _err(409, "CONFLICT", "evidence_id reused with different content")
            receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(datetime.now(UTC)),
                       "status": "ACCEPTED"}
            st.evidence[key] = {"payload": p, "receipt": receipt}
            return JSONResponse(receipt, 201)

    @app.post("/mock/advance")
    def advance():
        with st.lock:
            st.advance()
            return st.session()

    @app.get("/mock/state")
    def state():
        with st.lock:
            return {"phase": st.phase, "event": st.event,
                    "predictions": [v["payload"] for v in st.predictions.values()],
                    "evidence_count": len(st.evidence), "bars_calls": st.bars_calls}

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("MOCK_PORT", 9000)))


if __name__ == "__main__":
    main()

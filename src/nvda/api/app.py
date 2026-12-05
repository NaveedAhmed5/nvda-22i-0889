"""FastAPI app (port 8000): health, readiness, latest prediction, metrics, agent status.

The lifespan loads the serving model and, when DATA_MODE=replay, starts the agent loop
in a daemon thread automatically (no manual command). Offline mode never starts it.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nvda.agent.runner import Agent
from nvda.api.metrics import Metrics
from nvda.config import Settings, load_settings

log = logging.getLogger("nvda.api")


def create_app(settings: Settings | None = None, agent: Agent | None = None,
               start_agent: bool | None = None) -> FastAPI:
    settings = settings or load_settings()
    agent = agent or Agent(settings)
    metrics = Metrics()
    agent.evidence.listeners.append(metrics.on_record)
    start = settings.is_replay if start_agent is None else start_agent

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        agent.serving.reload()
        thread = None
        if start:
            thread = threading.Thread(target=agent.run, name="agent", daemon=True)
            thread.start()
            log.info("replay agent thread started")
        yield
        agent.stop_event.set()
        if thread is not None:
            thread.join(timeout=10)

    app = FastAPI(title="nvda", lifespan=lifespan)
    app.state.agent, app.state.metrics = agent, metrics

    def model_version() -> str | None:
        cur = agent.serving.current
        return cur.version if cur else None

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "roll_no": settings.roll_no}

    @app.get("/ready")
    def ready() -> JSONResponse:
        ok = model_version() is not None and os.access(agent.dir, os.W_OK)
        return JSONResponse({"ready": ok, "model_version": model_version()},
                            status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def prediction_latest() -> JSONResponse:
        if agent.latest_payload is None:
            return JSONResponse({"detail": "no prediction attempted yet"}, status_code=404)
        return JSONResponse(agent.latest_payload)  # envelope only: no token/secret inside

    @app.get("/metrics")
    def prom() -> Response:
        metrics.set_model(model_version())
        try:
            metrics.evidence_pending.set(agent.store.outbox_counts().get("pending", 0))
        except Exception:  # noqa: BLE001 - a scrape must not fail on the store
            log.exception("outbox count failed")
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def agent_status() -> dict[str, Any]:
        return agent.status()

    return app


def main() -> None:  # pragma: no cover - container entry point
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=8000)


if __name__ == "__main__":  # pragma: no cover
    main()

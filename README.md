# NVDA Market Intelligence — next-session direction service

Self-operating ML service that estimates `P(close[t+1] > close[t])` for NVDA after each
completed trading session, submits one prediction (or justified abstention) per
instructor event, monitors drift and retrains/promotes models under a frozen policy.

> Status: **phase 0 — plan + skeleton.** Only configuration, policy constants and
> smoke tests exist. See [PLAN.md](PLAN.md) for phases and progress.
> Requirements: [docs/SPEC.md](docs/SPEC.md).

## Start

```bash
cp .env.example .env          # edit ROLL_NO; keep DATA_MODE=offline for development
docker compose up --build -d  # (compose.yaml arrives in phase 7)
```

Replay mode: set `DATA_MODE=replay` plus the instructor-supplied `MARKET_API_URL`,
`MARKET_API_TOKEN`, `SESSION_ID`. Same command; configuration-only switch.

## Test / train / lint

```bash
make test    # pytest
make train   # training entry point (phase 2; currently a stub that exits 2)
make lint    # ruff
```

No `make` on Windows? Run the same commands inside a container:
`docker run --rm -v "$PWD:/repo" -w /repo python:3.11-slim sh -c "apt-get update && apt-get install -y make && pip install -r requirements.txt && make test"`.

## Configuration

Runtime settings come from environment variables ([src/nvda/config.py](src/nvda/config.py)):

| Variable | Default | Rule |
|---|---|---|
| `ROLL_NO` | — | String, leading zeros preserved. Required in replay. |
| `DATA_MODE` | `offline` | `offline` or `replay` |
| `DATASET_PATH` | `/data/nvda.csv` | Development CSV inside the container |
| `MARKET_API_URL` | — | Replay only; base URL without `/v1` |
| `MARKET_API_TOKEN` | — | Replay only; secret, never logged |
| `SESSION_ID` | — | Replay only |
| `POLL_SECONDS` | `5` | Positive; server `poll_seconds` wins when present |
| `BARS_LIMIT` | `750` | Integer 1–1500 |
| `EVIDENCE_PATH` | `/evidence` | Persistent writable directory |
| `STATE_PATH` | `/state` | Durable agent state (receipts, registry pointer) |
| `SLACK_WEBHOOK_URL` | — | Alertmanager → Slack; secret |
| `MLFLOW_TRACKING_URI` | — | e.g. `http://mlflow:5000` |

Offline mode starts without central credentials and discards any provided.
Replay mode refuses to start if `ROLL_NO`, `MARKET_API_URL`, `MARKET_API_TOKEN` or
`SESSION_ID` is missing.

Drift thresholds, windows, minimum samples, cooldown and the quality gate are **not**
configurable at runtime: they are frozen constants in
[src/nvda/policy.py](src/nvda/policy.py), justified in [DECISIONS.md](DECISIONS.md).

## Architecture

See [PLAN.md §2](PLAN.md#2-architecture). One app container (FastAPI + background agent
thread) plus mlflow, prometheus, grafana, alertmanager, and a dev-only mock instructor API.

```
src/nvda/   config.py policy.py data/ ml/ agent/ api/ mock/
tests/      pytest suite
monitoring/ Prometheus, Grafana, Alertmanager configs
docker/     image build definitions
evidence/   exported traces, receipts, manifests
```

## Limitations

_(to be completed)_ Research signal only: daily direction of a single stock is close to a
coin flip; no guarantee of returns, not investment advice, no trade execution.
Uncertainty, data availability and drift limitations will be documented here.

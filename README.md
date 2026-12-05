# NVDA Market Intelligence — next-session direction service

Self-operating ML service that estimates `P(close[t+1] > close[t])` for NVDA after each
completed trading session, submits one prediction (or justified abstention) per
instructor event, monitors drift and retrains/promotes models under a frozen policy.

> Status: **phase 1 — data layer.** Configuration, frozen policy, data ingestion /
> validation / hashing / labels / history and DVC snapshots exist; no ML yet. See [PLAN.md](PLAN.md) for phases and progress.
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
make data-pull  # dvc checkout data/train.csv from the packaged cache
make data VERSION=v2  # rebuild data/train.csv from data/nvda.csv, dvc add + push
```

No `make` on Windows? Run the same commands inside a container:
`docker run --rm -v "$PWD:/repo" -w /repo python:3.11-slim sh -c "apt-get update && apt-get install -y make && pip install -r requirements.txt && make test"`.

## Data and versioning (DVC)

The raw development CSV (`data/nvda.csv`: 505 tickers, 619,040 rows, 29.6 MB) is **not**
in Git or DVC; its sha256 is recorded in the manifest. The loader keeps only `Name == NVDA`
rows when a `Name` column exists and passes data through unchanged when it does not
(replay API bars).

The training data is **one DVC-tracked path, `data/train.csv`, that changes over time**.
Each version is a Git commit + tag:

| Version | Git tag | Rows | Dates | DVC md5 |
|---|---|---|---|---|
| v1 (initial) | `data-v1` | 1,009 | 2013-02-08 → 2017-02-09 | `08e71526e36b29eb59ae7a9720831579` |
| v2 (changed) | `data-v2` | 1,259 | 2013-02-08 → 2018-02-07 | `42b763422347afac23e5491c4f9b03a7` |

v1 = NVDA rows except the last 250, v2 = all NVDA rows. sha256, row counts and validation
results per version: [evidence/data_manifest.json](evidence/data_manifest.json).

**Packaged cache, no network needed:** `dvc-storage/` is committed to Git and is both the
DVC cache (`cache.dir`) and the default remote `localstore`. In a fresh clone:

```bash
pip install dvc
git checkout data-v1 && dvc checkout   # data/train.csv = v1
git checkout data-v2 && dvc checkout   # data/train.csv = v2
# on main: dvc checkout  (or: make data-pull)
```

Verified offline in a fresh clone: [evidence/dvc_repro.md](evidence/dvc_repro.md).
Rebuild a version from the raw CSV (deterministic, same md5):
`make data VERSION=v1` (`python -m nvda.data.snapshots --version v1`, `dvc add`, `dvc push`).

Data layer ([src/nvda/data/](src/nvda/data/)): `loader` (CSV / API bars → DataFrame),
`validation` (per-row rules, invalid rows excluded and reported, never repaired),
`hashing` (spec-exact canonical `data_sha256`, file sha256), `labels` (next *valid* row,
ties DOWN, last row unlabeled), `history` (authoritative snapshot merge, raw snapshot
archive under `$EVIDENCE_PATH/snapshots/`).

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

## API (port 8000) and agent status

Run: `PYTHONPATH=src python -m nvda.api.app`. With `DATA_MODE=replay` the app lifespan
starts the agent thread automatically; offline mode never starts it.

| Endpoint | Response |
|---|---|
| `GET /health` | 200 `{status:"ok", roll_no}` |
| `GET /ready` | 200 if a model is loaded and the evidence dir is writable, else 503; `{ready, model_version}` |
| `GET /prediction/latest` | last attempted envelope; 404 before the first attempt |
| `GET /metrics` | Prometheus text |
| `GET /agent/status` | `{roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id}` |

`state` values: `IDLE` (offline, agent not running), `STARTING` (replay, before the first
poll), `WAITING` (session not open; warm-up bars fetched), `PROCESSING` (deciding/submitted
the current OPEN event), `OPEN_DONE` (repeat poll of an event already decided), `CLOSED`,
`FINISHED` (final label settle, evidence drain), `STOPPED` (loop ended).

`last_action` values (the last evidence record): `FETCH`, `VALIDATE`, `DRIFT_CHECK`,
`PREDICT`, `ABSTAIN`, `SUBMIT`, `RETRAIN_REQUESTED`, `TRAIN`, `QUALITY_CHECK`, `PROMOTE`,
`REJECT`, `ERROR`; `null` before the first record.

Metrics: `nvda_predictions_total{status}` (accepted receipts only),
`nvda_data_validation_failures_total`, `nvda_drift_detected`,
`nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds`,
`nvda_submission_failures_total`, plus `nvda_drift_statistic{feature}`,
`nvda_model_info{version}`, `nvda_last_event_timestamp`, `nvda_evidence_pending`.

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

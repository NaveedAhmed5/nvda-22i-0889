# PLAN — NVDA Market Intelligence service

Source of truth for requirements: [docs/SPEC.md](docs/SPEC.md) (student pack v2.0).
This file is the initial plan; later changes are appended under **Plan evolution**
so the history stays visible in Git.

## 1. Goal

A self-operating service that, for every instructor-released OPEN event, fetches the
visible NVDA daily bars, validates them, checks drift, predicts
`P(close[t+1] > close[t])`, submits exactly one prediction or justified abstention per
event before the deadline, records operational evidence, and retrains / promotes /
rejects models automatically under a frozen policy. Offline mode uses only the local CSV
and never touches the central API.

## 2. Architecture

```
                         docker compose (one network, named volumes)
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │  app  (single Python container, image built from docker/Dockerfile)          │
 │   ├─ FastAPI (uvicorn, :8000)  /health /ready /prediction/latest             │
 │   │                            /metrics /agent/status                        │
 │   └─ background agent thread (started on app startup)                        │
 │        loop: poll /v1/session → decide tool → FETCH → VALIDATE → DRIFT_CHECK  │
 │              → PREDICT|ABSTAIN → SUBMIT → (RETRAIN_REQUESTED → TRAIN →        │
 │              QUALITY_CHECK → PROMOTE|REJECT)                                   │
 │        state: /state (SQLite/JSON receipts + model registry pointer)          │
 │        evidence: /evidence (*.jsonl, raw snapshots, model manifest)           │
 │                                                                              │
 │  mlflow        tracking server (:5000), backend + artifacts on a volume      │
 │  prometheus    scrapes app:8000/metrics, evaluates alert rules               │
 │  alertmanager  routes data-quality / drift alerts to Slack webhook           │
 │  grafana       provisioned datasource + operational dashboard (:3000)        │
 │  mock          DEV-ONLY mock instructor server (compose profile "dev")       │
 └──────────────────────────────────────────────────────────────────────────────┘
        replay mode only:  app ──HTTPS + Bearer──▶ instructor MARKET_API_URL
```

Code layout (`src/nvda/`):

| Module | Responsibility |
|---|---|
| `config.py` | Runtime settings from env vars (mode, paths, URLs, secrets). Validation; replay requires creds. |
| `policy.py` | **Frozen** decision constants (drift thresholds, windows, min samples, cooldown, quality gate). Code, not env. |
| `data/` | CSV ingestion (filter NVDA), normalization, validation, canonical snapshot hashing, label construction, DVC snapshots. |
| `ml/` | Features (past-only), training, chronological evaluation, model registry (artifact + sha256 + manifest), MLflow logging, quality gate. |
| `agent/` | Event loop / state machine, tool dispatch, drift detection, retraining lifecycle, durable receipt store, evidence logging. |
| `api/` | FastAPI app + Prometheus metrics. |
| `mock/` | Contract-faithful mock of the instructor API (session/bars/predictions/agent-events) for dev + e2e tests. |

Design principles:
- **One app process** so the API, metrics and agent share in-memory state without IPC;
  the agent thread never blocks the API.
- **Persist before send**: envelope written to the durable store before POST; receipts
  attached after; restart resumes and never re-decides an accepted event.
- **Frozen policy** in `policy.py`; env vars cannot change decision criteria.
- **Offline is the default** and never constructs an HTTP client to the central API.

## 3. Phases

| # | Phase | Deliverables | Done when |
|---|---|---|---|
| 0 | Plan + skeleton | PLAN.md, layout, config, policy, env example, smoke tests | `make test` green |
| 1 | Data | NVDA filter/normalize, validation rules, canonical hash, labels, DVC snapshots (initial + changed) | data-quality, leakage, duplicate tests pass; `dvc status` clean |
| 2 | ML | Past-only features, walk-forward eval vs base-rate baseline (Brier, acc, balanced acc), model artifact + manifest, MLflow run | `make train` produces artifact + MLflow run + manifest |
| 3 | Drift / lifecycle | Data drift (feature distribution) + performance drift on matured labels; retrain trigger, blocked-retrain resume, quality gate, promote/reject, fallback | promotion **and** rejection demonstrated in tests |
| 4 | Mock + client | Mock instructor server; HTTP client with auth, retries (429/503, Retry-After), 401/403/409/422 handling, idempotent retries | respx + mock tests pass |
| 5 | Agent | State machine for WAITING/OPEN/CLOSED/FINISHED, event identity checks, one decision per event, durable receipts, evidence upload (agent-events) | restart test: no second decision for accepted event |
| 6 | API / metrics | 5 endpoints, required metric names, latency histogram | API contract tests pass |
| 7 | Compose / monitoring | Dockerfile, compose.yaml, Prometheus rules, Alertmanager→Slack, Grafana dashboard | `docker compose up --build -d` healthy; real Slack alert captured (redacted) |
| 8 | CI | GitHub Actions: tests + image build on push; publish versioned image to GHCR on main | green workflow run, image tag in GHCR |
| 9 | E2E evidence | Offline + mock replay run end-to-end; evidence/ exports, model manifest, submission.json final, README/DECISIONS final | evidence files present and referenced |

## 4. Key risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Dev CSV is multi-ticker** (505 tickers, extra `Name` column; NVDA = 1,259 rows, 2013-02-08→2018-02-07) | Training on mixed tickers silently corrupts the model | Ingestion filters `Name == "NVDA"` when the column exists, drops it, asserts schema; test it |
| Replay bars only ~750 rows and may be malformed (null close, dup dates, neg volume, bad OHLC) | Wrong prediction or crash | Strict validator; abstain with `INVALID_DATA` on unsafe target row; never fabricate; keep raw snapshot |
| Label / feature leakage | Inflated eval, poor replay skill | Features use only rows ≤ t; label from t+1 only for training rows with matured labels; leakage tests |
| Missing a deadline (training is slow, network flaky) | Brier loss 1 for the event | Retraining runs off the prediction path; predict with incumbent first; retry bounded by deadline |
| Duplicate / conflicting submissions after restart | 409s, lost receipts | Durable pending-envelope store keyed by (session, event); identical-retry only |
| Drift false alarms from malformed data | Spurious retrains | Drift computed on validated data only; data-quality failures counted separately |
| Retrain on insufficient labels | Bad model promoted | `MIN_TRAIN_SAMPLES` + quality gate vs incumbent and baseline; blocked attempts recorded and resumed |
| Secrets leakage (token, Slack webhook) | Grading deduction, security | `.env` gitignored; tokens never logged; redaction helper; CI uses GITHUB_TOKEN only |
| Weak signal (daily direction ≈ coin flip) | Low skill marks | Optimize Brier/calibration, not accuracy; shrink toward base rate; compare to the disclosed 60-label baseline |
| Windows dev host vs Linux container (no `make` locally) | "Works on my machine" | Run `make test` inside a container; CI on ubuntu |
| Time overrun (240 min) | Missing mandatory pieces | Time budget below; mandatory items first, Kubernetes bonus last/optional |

## 5. Time budget (240 min)

| Minutes | Phase |
|---|---|
| 0–20 | 0 Plan + skeleton |
| 20–50 | 1 Data + DVC |
| 50–85 | 2 ML + MLflow |
| 85–110 | 3 Drift / lifecycle |
| 110–135 | 4 Mock + client |
| 135–165 | 5 Agent |
| 165–180 | 6 API / metrics |
| 180–205 | 7 Compose / monitoring / Slack |
| 205–220 | 8 CI + GHCR |
| 220–240 | 9 E2E evidence, challenge.md, submission |

Individualized exercise: when issued, timebox ~15 min, taken from phase 9 slack.
Kubernetes bonus only if all mandatory phases are green.

## Plan evolution

_(append dated entries here as the plan changes)_

### 2026-12-05 — phase 0 complete
- Dev CSV found to be multi-ticker (505 tickers); phase 1 adds an NVDA filter (DECISIONS D-004).
- `make` absent on the Windows host; `make test` verified in `python:3.11-slim` (D-007).
- Pre-existing spec copy / instructor env file moved under `docs/` (D-005).

### 2026-12-05 — phase 1 (data) complete
- Data layer in `src/nvda/data/` (loader, validation, hashing, labels, history, snapshots).
- DVC with a Git-committed local remote `dvc-storage/` (packaged cache); v1 = 1,009 rows,
  v2 = 1,259 rows; `evidence/data_manifest.json`. Added `make data` / `make data-pull`.
- Agent (phase 5) must abstain `INVALID_DATA` when `canonical_sha256` returns `None` (D-012).

### 2026-12-05 — phase 1 revision
- DVC re-done as one tracked path `data/train.csv` (tags `data-v1`, `data-v2`);
  `dvc-storage/` is the committed cache + remote, so `git checkout <tag> && dvc checkout`
  works offline (DECISIONS D-019, D-020).
- Assistant commits and pushes after each phase (D-017). Registry: **GHCR** (phase 8).
- Phase 7 Dockerfile must install `make` (D-021).

### 2026-12-05 — phase 2 (ML) complete, time-boxed
- LogisticRegression only (HistGradientBoosting dropped), 3 walk-forward folds,
  baseline shrinkage. MLflow sqlite under ./mlruns. models/ registry with sha256 fallback.

### 2026-12-05 — phase 3 (drift/lifecycle) complete, time-boxed
- PSI data drift (threshold raised to 0.5 after measuring false alarms), matured-only
  performance drift, cooldown, BLOCKED/pending retrain, quality gate, hot-reload promotion.

### 2026-12-05 — phase 4 (mock + client) complete, time-boxed
- Mock with malformed/repair, vol shift, one 503; client with deadline-bounded retries and
  typed errors. 429/event-change mock scenarios skipped (client 429 handling tested via respx).

### 2026-12-05 — phase 5 (agent) complete, time-boxed
- `agent/runner.py` (state machine, background retrain), `agent/store.py` (SQLite
  state.db), `agent/evidence.py` (JSONL traces + outbox sender). DRIFT_UNSAFE never used
  (D-031). Lifecycle state save is now locked for the retrain thread.

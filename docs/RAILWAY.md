# Deploying the app service on Railway

Railway runs one service: the FastAPI app with its agent thread. It is built from
`docker/Dockerfile` according to `railway.toml`. The Prometheus, Grafana, Alertmanager and
MLflow services stay in `compose.yaml` and are not part of the Railway deployment.

## Steps

1. Railway → **New Project → Deploy from GitHub repo**, pick this repository. Railway
   reads `railway.toml`: it builds `docker/Dockerfile`, checks `/health`, and restarts on failure.
2. Service → **Settings → Volumes → Add volume**, mount path **`/evidence`**.
   Railway allows one volume per service, so models, `state.db`, history and evidence
   all live on that volume (see the variables below).
3. Service → **Variables**: set the variables listed below, then **Deploy**.
4. Service → **Settings → Networking → Generate domain**. Railway injects `$PORT`. The
   container listens on `${PORT:-8000}`, so no port variable is needed.
5. Check: `curl https://<domain>/health`, `/ready` (200 once a model is loaded),
   `/metrics`, `/agent/status`.

On first boot, the volume holds no model, so the container trains one from the image's
`data/train.csv`. That snapshot is restored from the committed DVC cache at build time, so
no `dvc pull` is needed. Later boots reuse `/evidence/models/current.json`, so the same
model version loads after a restart.

## Variables

| Variable | Value |
|---|---|
| `ROLL_NO` | your roll number, e.g. `22I-0889` |
| `DATA_MODE` | `offline` for now |
| `DATASET_PATH` | `/app/data/train.csv` (the NVDA snapshot baked into the image) |
| `EVIDENCE_PATH` | `/evidence` |
| `MODELS_DIR` | `/evidence/models` |
| `STATE_PATH` | `/evidence/state` |
| `POLL_SECONDS` | `5` |
| `BARS_LIMIT` | `750` |

For replay later, also set:

| Variable | Value |
|---|---|
| `DATA_MODE` | `replay` |
| `MARKET_API_URL` | instructor base URL (without `/v1`) |
| `MARKET_API_TOKEN` | your individual token |
| `SESSION_ID` | the exact session ID from the instructor |

- **Secrets:** put tokens (and any Slack webhook) **only in Railway variables, never
  in Git**. `railway.toml` holds no secrets.
- **Only one replay instance at a time.** Keep the service at 1 replica, and do not run
  the local compose stack in replay mode with the same credentials and session at the
  same time. Two agents would compete for the same events, which causes duplicate or
  conflicting submissions.

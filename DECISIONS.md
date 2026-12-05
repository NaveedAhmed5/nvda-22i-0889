# DECISIONS

Alternatives considered, risks, debugging notes and policy rationale. Newest entries
at the bottom. Each entry: context → decision → why → alternatives.

---

## D-001 — Single app container: FastAPI + background agent thread (phase 0)

- **Decision:** One Python process runs uvicorn/FastAPI and starts the agent loop as a
  daemon thread on startup. mlflow, prometheus, grafana, alertmanager are separate
  compose services; the mock instructor API is a dev-only compose profile.
- **Why:** The API, `/metrics` and `/agent/status` must reflect the agent's live state;
  sharing a process avoids IPC/DB polling and keeps one image to build/publish. Replay
  requires the listener to start automatically with the deployment; a startup hook does
  exactly that.
- **Alternatives:** separate agent and API containers (needs shared state store and
  cross-container metrics), Airflow (not required, heavy for 4 h).
- **Risk:** a long retrain could starve polling → training will run off the prediction
  path (phase 3/5) and the GIL-bound work kept small (CPU-friendly sklearn models).

## D-002 — Runtime configuration rules (`src/nvda/config.py`)

- `load_settings(env)` takes a mapping (defaults to `os.environ`) so tests don't mutate
  the process environment.
- **ROLL_NO** is never converted to a number; only surrounding whitespace is stripped.
  Required in replay (it is the identity on every payload). Optional in offline so the
  service can boot for development without an instructor `.env`.
- **Offline discards** `MARKET_API_URL/TOKEN/SESSION_ID` even when set. "Offline never
  contacts the central API" is then structural: there is nothing to connect with.
- **Replay requires** ROLL_NO, MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID; blank values
  (as in `.env.example`) count as missing. All problems are aggregated into one
  `ConfigError` naming every bad key, so a misconfigured replay fails once, clearly.
- **MARKET_API_URL** must be http(s). A trailing `/` or `/v1` is normalized away instead
  of rejected: the instructor may change the URL without source changes, and failing
  would mean missed events, while normalizing is unambiguous.
- **POLL_SECONDS** positive *finite* float (rejects `nan`, `inf`). **BARS_LIMIT** strict
  base-10 integer in [1, 1500] (rejects `7.5`, `1e3`).
- Secrets (`MARKET_API_TOKEN`, `SLACK_WEBHOOK_URL`) are excluded from `repr` and masked in
  `Settings.redacted()`; error messages never echo them.
- Extra keys beyond the spec: `MLFLOW_TRACKING_URI`, `STATE_PATH` (durable receipts and
  registry pointer, kept separate from exported evidence).
- `DATASET_PATH` existence is *not* checked in config: that is a readiness concern
  (`/ready` → 503), and the process should still start and expose `/health`.

## D-003 — Decision policy is frozen code (`src/nvda/policy.py`), not env vars

- **Context:** the spec says both "use configurable poll and drift settings" and
  "runtime settings must not override frozen decision criteria during replay";
  "source, thresholds and quality criteria are frozen".
- **Decision:** connection/operational settings (poll interval, bars limit, paths) are
  env vars; every *decision criterion* is a frozen dataclass constant in `policy.py`.
  "Configurable" means changeable in one reviewed place via a commit, which is visible
  in Git history and impossible after freeze. `policy.py` does not import `os`
  (enforced by an AST test), and `policy_snapshot()` emits the actual criteria into
  evidence `details`.
- **Alternatives:** env vars with defaults (rejected: an instructor `.env` or typo could
  change criteria mid-replay), a YAML policy file (rejected: mutable on a volume, not
  required by spec).
- **Initial values and rationale** (may be refined before freeze in phases 2–3; every
  change will be logged here):

| Constant | Value | Rationale |
|---|---|---|
| Data drift statistic | two-sample KS per feature | Distribution-free, valid for small recent samples, no binning choices (vs PSI) |
| Features monitored | 1-day log return, abs log return, log volume ratio (20d) | Cover the shifts the instructor may inject: return level, volatility, volume |
| Reference / recent window | 250 / 20 bars | ~1 trading year vs ~1 month; recent window short enough to react within a replay |
| Min reference / recent samples | 120 / 20 | No verdict on too little valid data → record "insufficient" instead |
| p-value | 0.01 family-wise, Bonferroni over 3 features | Limits false alarms from testing several features each event |
| Min KS statistic | 0.30 | Effect-size floor: with 250 ref samples tiny shifts can be "significant" |
| Performance drift | Brier on last 20 matured labels vs causal base rate, margin 0.03, min 10 | Matches the grading baseline; only matured labels (no future data) |
| Baseline | base rate over ≤60 labels, clipped [0.05, 0.95] | Identical to disclosed scoring baseline |
| Retrain cooldown | 5 events | Persistent drift should not retrain every event; a 0→1 transition always triggers |
| Min / max train samples | 250 / 1500 labeled rows | ≥1 year to fit; bounded by the API's max window |
| Quality gate holdout | last 60 labeled rows (min 40), chronological | Out-of-sample, most recent regime |
| Gate vs baseline | Brier ≤ baseline + 0.005 | Must not be meaningfully worse than the trivial causal forecaster |
| Gate vs incumbent | Brier ≤ incumbent + 0.002 | No regression; tiny tolerance avoids blocking equivalent refits |
| Probabilities | all finite, in [0, 1] | Contract requirement |
| Serving clip | [0.02, 0.98] | Caps Brier loss on confident misses |
| Min history to predict | 60 valid bars | Feature windows (≤20) plus buffer |
| Submit margin | 3 s before deadline | Stop retrying before the server closes the event |

## D-004 — Development CSV is multi-ticker

- **Observation:** `data/nvda.csv` has columns `date,open,high,low,close,volume,Name`,
  619,040 rows over **505 tickers** (2013-02-08 → 2018-02-07). NVDA = 1,259 rows, no blank
  OHLC. The spec says "exactly these required columns" and "all rows refer to NVDA" —
  this file does not.
- **Decision (phase 1):** ingestion filters `Name == "NVDA"` when a `Name` column exists,
  then drops it and validates the six-column contract. The 29.6 MB raw file is not
  committed to Git (`.gitignore`), it will be versioned with DVC.
- **Risk:** if the replay API serves a different price basis than this CSV (e.g. split
  adjustment), offline-trained features on raw price levels would break → features will
  be scale-free (returns/ratios).

## D-005 — Pre-existing files relocated, not deleted

- `README.md` was a markdown-formatted copy of the spec (verified: only formatting
  differs from `docs/SPEC.md`). Moved to `docs/SPEC.formatted.md`; `README.md` is now the
  project README.
- `env.example.txt` (instructor) moved to `docs/env.example.instructor.txt`, the path the
  phase brief refers to; `.env.example` is derived from it and a test asserts it keeps
  every instructor key.

## D-006 — LF line endings in the repo

- Git on this Windows host has `core.autocrlf`; Makefile recipes and files used in Linux
  containers need LF. `.gitattributes` sets `* text=auto eol=lf`.

## D-007 — `make` verification on a Windows host

- `make` is not installed locally. `make test` is verified in `python:3.11-slim`
  (`apt-get install make`), which also matches the Linux runtime/CI. Locally the
  identical recipe is `PYTHONPATH=src python -m pytest -q`.
- `src/` layout: the Makefile exports `PYTHONPATH=src` and pytest uses
  `pythonpath = ["src"]`, so no editable install is needed for tests.

## D-008 — Dependencies

- `requirements.txt` uses lower bounds only for now; a fully pinned lock will be produced
  from the Docker build in phase 7 (reproducible image), rather than guessing pins now.
- `ruff` added (not in the original list) because `make lint` needs a linter.

## D-009 — `make train` is an honest stub

- Until phase 2, `make train` exits with code 2 and a "not implemented yet" message
  instead of a fake success, so CI or an evaluator cannot mistake it for a real run.

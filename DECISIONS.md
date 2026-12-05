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

---

# Phase 1 — data layer

## D-010 — Loader normalises types, never values (`data/loader.py`)

- `date` stays the received string (object dtype; `None` if absent/non-string). Parsing
  is validation's job, so a malformed date is reported, not silently coerced.
- Prices and volume → `float64`; anything not representable (blank, text, `null`, JSON
  `true`) → `NaN`, which validation rejects. No rounding, filling or clipping.
- `volume` stays float in the loader: casting to int would truncate a malformed `12.5`
  into a "valid" `12`. Validation casts *valid* rows to `int64`.
- **API strictness:** bars must contain JSON numbers. Numeric *strings* and booleans
  are contract violations → invalid. CSV text is parsed with `float()` because CSV has
  no types.
- **Debugging note:** pandas 3 infers its new string dtype for a column of strings and
  turns `None` into `NaN`; the first test run failed on this
  (`test_api_bars_strict_types`). Fixed by building every column explicitly with
  `object`/`float64` dtype; the test now also asserts `date` dtype is `object`.

## D-011 — Validation rules and exclusion policy (`data/validation.py`)

- Rules exactly as SPEC §4, each with a reason code (table in the module docstring);
  all reasons on a row are collected, not just the first.
- **Duplicate dates → every copy excluded.** With two different rows for one session
  there is no safe way to know which is correct; keeping either would be guessing
  (fabrication by selection). This holds even if one copy is otherwise malformed.
- **Out-of-order dates → longest strictly ascending subsequence kept.** Alternatives:
  (a) flag every row whose date ≤ the previous row: one injected far-future date would
  wipe out all later rows; (b) sort the input: hides the contract violation and may
  move a corrupted date into the series. The longest-increasing-subsequence (O(n log n))
  excludes the minimum number of rows and is deterministic.
- **`as_of` check (optional):** rows dated after the snapshot's `as_of` are excluded as
  `date_after_as_of`, a direct guard against future data leakage.
- Zero volume is valid (SPEC). An integral float volume such as `2.5e8` is accepted (no
  fractional part); `12.5` is not.
- `first_date`/`last_date` in the report are over all *well-formed* dates (including
  invalid rows) because history merging needs to know what range the snapshot covers.

## D-012 — Canonical data hash exactly per SPEC (`data/hashing.py`)

- `sorted(bars, key=lambda b: b["date"])` (stable) then the reference `json.dumps` call,
  UTF-8, `hexdigest()` (lowercase). Computed over the **raw received bars**, not the
  normalised DataFrame, so the instructor reproduces it from the archived snapshot.
- Any failure (NaN/inf, `null` date not comparable with strings, missing `date` key,
  non-object bars) → `None`. The spec allows `data_sha256: null` only for `INVALID_DATA`
  abstentions; the agent (phase 5) must abstain with `INVALID_DATA` when it gets `None`.
- Test oracle is independent of Python's `json`: the canonical string was written by
  hand and hashed with `printf '%s' … | sha256sum`
  (`3b72051e…613845` for the SPEC example bars).

## D-013 — Labels from the next valid row (`data/labels.py`)

- `label(t) = 1 iff close(next valid row) > close(t)`; ties → 0; last row `<NA>`.
  Uses row adjacency after validation, never calendar arithmetic. If the row after
  `t` was excluded as invalid, the next *valid* close is used (SPEC "Ground truth UP iff
  next valid close > current valid close").
- `label_date` records which row produced the outcome, so training and evaluation can
  assert `label_date <= cutoff` (leakage test). `add_labels` refuses unvalidated or
  unsorted input rather than silently producing wrong labels.

## D-014 — Snapshot merge semantics (`data/history.py`)

- The snapshot is authoritative for **all dates from its earliest well-formed date
  onward** (`covered_from`). In that range, history = the snapshot's valid rows:
  repairs overwrite old values; a date the snapshot omits *or now reports as malformed*
  is removed. We do not fall back to an older value the authority no longer confirms.
  Older history (`< covered_from`) is kept, which lets training use more than the
  750-row API window.
- `covered_from` includes malformed rows' dates, so a malformed first row is still
  "covered" and cannot leave a stale old value in place.
- A snapshot with no parseable dates changes nothing. The merge returns
  added/replaced/removed/unchanged/kept_older for evidence `details`.
- Known limitation: a well-formed but bogus *early* date at the start of a snapshot
  would extend `covered_from` backwards and drop older history. The API is ascending and
  ≤1500 rows, so we accept this rather than add heuristics.
- History persisted as CSV via atomic `os.replace` (float repr round-trips exactly,
  tested) and re-validated on load.

## D-015 — Raw snapshot archive

- `save_raw_snapshot` writes the **response body bytes** unchanged (no re-serialisation)
  to `$EVIDENCE_PATH/snapshots/<event_id>.json`, or `<UTC timestamp>.json` when there is
  no event (WAITING warm-up). Exclusive create + fsync; never overwrites: identical bytes
  (a repeated poll) → same file, different bytes → `__2`, `__3`… so the original
  malformed snapshot survives a later repair.
- `event_id` comes from the server, so it is sanitised to `[A-Za-z0-9._-]` (path
  traversal test with `../../etc/passwd`).

## D-016 — DVC snapshots and packaged local remote

- v1 = NVDA rows minus the last 250 (1,009 rows, →2017-02-09), v2 = all 1,259 NVDA rows
  (→2018-02-07). "Last 250 rows" is taken over the **NVDA** series; taking it over the
  multi-ticker file would only remove ZTS rows.
- Snapshots copy the original CSV field text (six contract columns, `Name` dropped), so
  values are byte-identical to the source. Generation is deterministic (re-running gives
  the same md5, so `dvc status` stays clean), and the manifest has no timestamps.
- Remote `localstore` = `./dvc-storage`, **committed to Git** as the packaged cache
  (spec: "accessible DVC storage or packaged cache"): ~100 KB, no credentials, and works
  in CI and the evaluator's clone. Verified: in a scratch copy without the raw CSV,
  snapshots or `.dvc/cache`, `dvc pull` restored both files with the manifest sha256.
- The raw 29.6 MB multi-ticker CSV is *not* DVC-tracked: it would put 29.6 MB into the
  Git-committed remote, and the NVDA snapshots are the actual training inputs. Its sha256
  is recorded in the manifest for lineage.
- `.gitattributes`: `dvc-storage/** -text`, so Git never normalises line endings of
  content-addressed cache objects (that would break their md5).
- Two separate files, not one path changing over time: both versions stay available at
  any commit, and the `data-v1`/`data-v2` tags mark the commits that introduced them.
- DVC telemetry was disabled for our commands with `DVC_NO_ANALYTICS=1` (not written to
  repo config).
- `dvc init` auto-staged `.dvc/config`, `.dvc/.gitignore`, `.dvcignore`. They were
  unstaged again because the project's Git rules leave staging to the developer.

---

# Phase 1 revision — data versioning and repository policy

## D-017 — Git policy changed: commit and push after each phase

- The developer revoked the earlier no-commit rule (CLAUDE.md and `.claude/settings.json`
  deleted). The assistant now commits and pushes after each phase to
  `https://github.com/NaveedAhmed5/nvda-stock-predictor-` (remote `origin`). Roll number
  `22i-0889` (string, case and leading zeros preserved) in `submission.json`.

## D-018 — NVDA filter confirmed (supersedes the open question in D-004)

- Confirmed by the developer. The development CSV has **505 tickers / 619,040 rows**
  (NVDA = 1,259 rows, 2013-02-08 → 2018-02-07). `load_csv` filters `Name == "NVDA"` when the
  `Name` column exists and passes rows through unchanged when it is absent (replay API bars
  have no `Name`; tests cover both). The raw CSV stays out of Git **and** DVC; its sha256,
  row count and ticker count are in `evidence/data_manifest.json` (`source`).

## D-019 — One DVC-tracked path that changes over time (supersedes D-016 layout)

- **Before:** two files `data/snapshots/v1.csv` and `v2.csv` in one commit, with both tags
  on the same commit, so a tag did not identify a data state.
- **Now:** a single path `data/train.csv`. Commit "data: training snapshot v1" (tag
  `data-v1`) has `data/train.csv.dvc` pointing at v1; commit "data: training snapshot v2"
  (tag `data-v2`) points the same path at v2. This is how DVC is meant to version data:
  `git checkout <tag> && dvc checkout` reproduces each state, and training code reads one
  fixed path.
- The old `v1.csv`/`v2.csv` pointers were removed with `dvc remove`. No code depended on
  them, only the manifest test. The two old cache objects are reused unchanged: `train.csv`
  v1/v2 are byte-identical to the old v1/v2 files (same md5 `08e71526…`, `42b76342…`).
- The manifest now has `versions.{v1,v2}` (git tag, md5 = DVC object id, sha256, rows,
  dates, validation) and `current_version` = what `data/train.csv.dvc` points to *in that
  commit*. Each data commit also includes the updated manifest (one file beyond
  `.dvc`/`.gitignore`/`dvc-storage/`), so the evidence at each tag describes that tag.
  Manifest tests are written to pass at every commit (no version, v1 only, v1+v2).
- The published tags `data-v1`/`data-v2` (both on `59bd67f`) were deleted locally and on
  GitHub and recreated on the new data commits. Commit `59bd67f` itself stays in history.

## D-020 — `dvc-storage/` is both the DVC cache and the remote

- **Problem:** a fresh clone has no `.dvc/cache`, so the required
  `git checkout data-v1 && dvc checkout` would fail with "missing cache" unless `dvc pull`
  ran first.
- **Decision:** `cache.dir = ../dvc-storage` (in `.dvc/config`, committed) and remote
  `localstore` → the same directory. Both use DVC 3's `files/md5/<xx>/<rest>` layout, so
  the Git-committed objects are directly usable as cache: `dvc checkout` works right after
  clone, offline, with no credentials. `dvc push` remains valid (objects already present).
- **Pitfall hit:** `dvc config cache.dir ../dvc-storage` resolves the argument relative to
  the *current directory* and stored `../../dvc-storage` (outside the repo). Fixed by
  passing `dvc-storage` from the repo root, verified with `dvc cache dir`.
- **Risk:** `dvc gc` would delete objects from the committed storage. Do not run `dvc gc`
  without `--all-commits`.

## D-021 — `.gitattributes`: `* text=auto`, LF only where it matters

- As requested: `* text=auto` (normalised to LF in the repo, native endings on checkout)
  and `*.sh text eol=lf`. Added `Makefile`, `Dockerfile`, `docker/**` as `eol=lf`: a CRLF
  Makefile checked out on Windows and copied into a Linux image breaks recipes (`\r` in
  commands). Kept `*.csv -text` and `dvc-storage/** -text` (content-addressed bytes).
- The later Dockerfile must install `make` so `make test` / `make train` run inside the
  container (PLAN phase 7).

---

# Phase 2 — ML (time-boxed: minimum that meets SPEC)

## D-022 — Model: one candidate, shrunk toward the scoring baseline

- **Candidate:** `StandardScaler → LogisticRegression(C=0.05)` (strong L2; L2 is
  sklearn's default, so `penalty` is not passed, since sklearn 1.8 deprecates it).
  HistGradientBoosting was dropped to meet the time box; the selection code
  (`evaluate.select`, lowest mean walk-forward Brier) already accepts several candidates.
- **Shrinkage:** `p = clip(w·p_model + (1−w)·p_base, 0.02, 0.98)`, where `p_base` is the
  SPEC baseline (UP fraction of the last ≤60 matured labels, clipped [0.05, 0.95]).
  `w ∈ {0, 0.1, …, 1}` minimises Brier on the chronological last 20% (≥60 rows) of the
  training window, and ties go to the smaller `w`. Then the model is refit on all rows.
- **Why:** grading is `2 × clamp(1 − Brier_model / Brier_baseline, 0, 1)`. Daily direction
  is close to a coin flip, so an overconfident model easily loses to the baseline; a
  calibrated blend can only move away from the baseline when validation says it helps.
  The clip [0.02, 0.98] caps the loss on a confident miss (`policy.SERVING`).
- **Observed:** walk-forward mean Brier skill vs baseline is +0.41% (nvda-v1, data-v1) and
  +0.76% (nvda-v2, data-v2). Accuracy is ~0.55, balanced accuracy ~0.50: the model mostly
  tracks the base rate, as intended. No claim of a strong signal is made.

## D-023 — Features (past-only, scale-free)

- Log returns at lags 1–5; rolling 5/10/20 mean and volatility of log returns;
  `(high−low)/close`; 20-day z-score of `log1p(volume)` (zero volume allowed);
  `close / MA10 − 1`, `close / MA20 − 1`. Only trailing windows; the first 20 rows (warm-up)
  are dropped. Test: multiplying every row after t by 3 (volume ×7) leaves features ≤ t
  unchanged.
- Scale-free on purpose: the dev CSV and the replay basis may differ in price level.

## D-024 — Labels, cutoffs and evaluation

- Training rows = rows with a matured label (`label_date ≤ as_of`); the last visible row
  never qualifies. `trained_through` = max `label_date` (latest close used by any label),
  asserted `≤ as_of`. At most `RETRAIN.max_train_samples` (1500) most recent rows.
- Causal baseline per row t uses labels of rows < t only (label t−1 matures at close t).
- **Walk-forward:** first 50% of rows is the initial window, then 3 consecutive test blocks.
  Each fold trains on everything before its block (w chosen inside that window), no
  shuffling. Metrics per fold and mean: Brier, baseline Brier, Brier skill, log loss,
  accuracy, balanced accuracy (only when both classes are present).
- `data_sha256` in the model manifest = canonical SPEC hash of the validated training bars;
  `data_file_sha256` / `data_md5` identify the file, and `dvc_tag` is found by matching the
  md5 against `evidence/data_manifest.json`.

## D-025 — Registry, artifacts, MLflow

- `models/<version>.joblib` (immutable, `nvda-v1`, `nvda-v2`, …), `models/manifest.json`
  (all versions: path, sha256, trained_through, data hashes, DVC tag, MLflow run id,
  metrics, folds) and `models/current.json` (pointer + previous). The training reference
  feature window (last 250 rows) is stored inside the artifact for drift checks.
- `Registry.load()` verifies the sha256 and unpickles; if `current` is missing, corrupt or
  unknown, it falls back to the newest **older** valid version (never to a newer,
  unpromoted candidate). If none is valid it raises `ModelUnavailable` (→
  `MODEL_UNAVAILABLE` abstention later).
- `models/` is committed (two ~38 KB artifacts) so the deployed model and its fallback ship
  with the repo; `submission.json.model_manifest_path = models/manifest.json`.
- **MLflow:** 3.17 refuses the plain `./mlruns` file store (maintenance mode). The default is
  `sqlite:///mlruns/mlflow.db` with artifacts in `./mlruns/artifacts`, still all under
  `./mlruns` (gitignored); `MLFLOW_TRACKING_URI` overrides it (compose: the mlflow
  service). Runs log params, cv metrics, DVC tag/data hashes, model version/sha256 tags,
  the joblib artifact and the manifest entry. Two real runs (data-v1 → nvda-v1, data-v2 →
  nvda-v2) are exported to `evidence/mlflow_runs.json` (`python -m nvda.ml.mlflow_export`).
- Training auto-promotes for now; the quality gate (promote/reject) is the lifecycle phase.

---

# Phase 3 — drift and model lifecycle (time-boxed)

## D-026 — Data drift: PSI, 5 quantile bins, threshold 0.5 (supersedes KS in D-003)

- PSI of log-return, abs log-return and log(1+volume) over the **last 30 valid sessions**
  vs the serving model's training reference window (last 250 bars up to its
  `trained_through`). Flag if **any** PSI > threshold. Fewer than 20 recent or 120
  reference samples → `insufficient` (no verdict). Bins are reference quantiles; empty
  bins are floored at 1e-4.
- **Threshold changed from the suggested 0.25 to 0.5, based on measurement:** with n=30 the
  sampling error alone is large. Simulated i.i.d. data (1,000 draws, 2 variables):
  threshold 0.25 → **33% false alarms** on unchanged data; 0.5 → **4.9%**, while still
  detecting a 2× volatility shift 85% of the time in a single window (and more as the shift
  persists over events). 10 bins was worse (on real NVDA windows 99% flagged at 0.25).
- On real NVDA history (rolling 30 vs prior 250), 41% of windows still flag at 0.5, almost
  all from **log-volume level**, which genuinely trends over 2013–2018. This is real
  distribution change; the cooldown bounds the retrain rate and the gate protects serving.
- Reference: new artifacts store `reference_drift`; older ones (nvda-v1/v2) are rebuilt
  from the history up to their `trained_through`.

## D-027 — Performance drift, invalid rows, actionable alerts

- Performance: last 20 **matured** predictions (label known); flag if
  `Brier(model) − Brier(baseline on the same events) > 0.03`; fewer than 15 → insufficient.
  Unmatured records are ignored.
- Invalid rows are excluded by validation *before* any drift statistic, so malformed data
  is a data-quality failure, not drift (tested with null close, negative volume and a
  duplicate date inside the recent window).
- Actionable = detected AND (newly detected OR ≥ 5 events since the last trigger). State
  (event count, previous flag, last trigger, pending retrain) is persisted atomically in
  JSON, so it survives restarts.
- DRIFT_CHECK outcome: DETECTED / OK / INSUFFICIENT (only when *both* checks lack data).
  Bug found while checking real data: the first version reported INSUFFICIENT whenever
  performance lacked matured labels, even though data drift ran fine. Fixed and tested.

## D-028 — Retraining, quality gate, promotion

- **BLOCKED:** fewer than `min_train_samples + holdout` = 250 + 60 matured labeled rows →
  TRAIN/BLOCKED, the trigger is kept as `pending_retrain`, and every later event retries
  automatically until it succeeds (tested across a Lifecycle restart).
- **Candidate:** fit on matured rows up to `as_of`, **excluding the most recent K=60
  labeled sessions**, which form the gate holdout. The gated artifact is exactly the one
  deployed (no unvalidated refit after the gate); its `trained_through` = max label date of
  its fit rows, so it is ≤ as_of.
- **Gate (`policy.QUALITY_GATE`):** all holdout probabilities finite and in [0,1];
  required metrics present with ≥40 holdout rows; Brier(candidate) ≤ Brier(baseline);
  Brier(candidate) ≤ Brier(incumbent) + 0.005 (skipped only if there is no incumbent).
  Tolerances changed from D-003 (0.005 / 0.002) to the developer's 0 / 0.005.
- Known bias: in development the incumbent may have been trained on the holdout rows,
  which favours the incumbent. This is conservative (a candidate is rejected more easily,
  never promoted more easily); in replay the holdout is newer than the incumbent's data.
- **PASS:** new immutable version + manifest entry, `current.json` replaced atomically
  (`os.replace`), `ServingModel.reload()` swaps the live model under a lock; the PROMOTE
  record proves `serving_version == new_version` and includes old/new sha256.
  **FAIL:** REJECT; the candidate artifact is saved to `models/candidates/` (sha256 in the
  record) but never enters the manifest, so registry fallback can never load it.
  **Exception:** TRAIN/FAILED with error text; the incumbent keeps serving. Not left pending
  (a deterministic bug would otherwise loop every event); the next actionable alert retries.
- Every record uses the agent action enum and carries trigger, statistic, threshold,
  window, data version, label cutoff, candidate/incumbent/baseline metrics, gate criteria,
  decision, old/new version and sha256, ready for agent_events.jsonl and /v1/agent-events.

---

# Phase 4 — mock instructor API and HTTP client (time-boxed)

## D-029 — Mock server (`src/nvda/mock/server.py`, dev only)

- FastAPI app implementing the contract: `GET /v1/session`, `GET /v1/bars?limit=` (1–1500,
  else 422), `POST /v1/predictions` (201 new, 200 identical retry with the original
  receipt, also after CLOSED; 409 conflicting or event not open; 422 schema/consistency;
  403 roll/session mismatch), `POST /v1/agent-events` (same idempotency keyed on
  `evidence_id`; 413 over 64 KiB; 422 schema), bearer check (401) on every route, error
  body `{error_code, message}`.
- Replays the last `N+1` rows of a CSV: WAITING (warm-up bars, null event_id/as_of) →
  OPEN evt-0001 … → CLOSED → … → FINISHED (null event_id, next_session, deadline_utc;
  final bar visible; `evidence_deadline_utc` set). `next_session` is the next row's date,
  never date + 1. Deadline and auto-advance interval are configurable; `advance_seconds=0`
  means manual stepping via the dev-only `POST /mock/advance` (used by tests).
- Scenarios, per the time box only: malformed snapshot at event k (null close on the
  newly released bar, negative volume, high<low, duplicate date) repaired at k+1;
  volatility shift (returns ×3) from event k; one 503 with `Retry-After: 1` on the first
  bars call of event k. 429 and event-change scenarios were skipped as instructed; 429
  handling is covered in the client tests with respx instead.
- Never used in replay: the app only runs from `python -m nvda.mock.server` / tests.

## D-030 — HTTP client (`src/nvda/agent/client.py`)

- Base URL + `/v1`, `Authorization: Bearer` on every request, `Content-Type:
  application/json` on POST. The same `httpx.Client` interface works against a
  `TestClient`, so tests use the real mock app without a network port.
- **Retry policy:** network errors, 503, 429 (and 502/504) are retried with
  `Retry-After` when given, else exponential backoff 0.5→5 s, at most 5 attempts, and
  never past `deadline − 3 s` (`policy.SERVING.submit_deadline_margin_seconds`), raising
  `TransientError`. 401/403 → `ConfigurationError`, 422/413 → `ContractError`, 409 →
  `ConflictError`, none retried. Retries resend the **identical** payload object.
- `on_attempt` hook reports every attempt (attempt_no, http_status or None, body, error)
  so the agent can write one predictions.jsonl / agent_receipts.jsonl line per attempt.
- Token hygiene: header built per request, never logged (logs show method, path, attempt,
  status), excluded from `repr` and exception messages; tests assert it never appears in
  captured logs at DEBUG, including httpx's own logging.

## D-031 — Agent state machine (`src/nvda/agent/runner.py`)

- **One decision per event, persisted first.** For a new OPEN event the envelope is
  written to `state.db` (`events`, status `pending`) *before* the first POST; the receipt
  is attached on 201/200 (`accepted`). Any later poll of that event (repeated poll, CLOSED,
  restart) looks the row up and never decides again: `accepted` → nothing; `pending` →
  resend the **same stored payload** (identical retry; also recovers a receipt after
  CLOSED). 409/422 → `failed` (no blind retry); 401/403 and transient give-up stay
  `pending` and are retried with the same payload on the next poll.
- **Identity check:** bars `session_id/event_id/as_of` must equal the session response
  and the configured `SESSION_ID`; otherwise the response is discarded
  (`FETCH MISMATCH_DISCARDED`) and the session is re-polled. Nothing is stored for the
  event, so the next poll processes it cleanly.
- **Abstention only for** `INVALID_DATA` (as_of row invalid/missing after validation, or
  `data_sha256` not computable), `INSUFFICIENT_DATA` (< 60 valid bars or no feature row
  for as_of), `MODEL_UNAVAILABLE` (no loadable model, prediction error/non-finite, or the
  model's `trained_through` > as_of — a leakage guard). `DRIFT_UNSAFE` is **never** used:
  the model is shrunk toward the base rate (D-022), so predicting under drift costs less
  Brier than an abstention (scored as loss 1); drift instead triggers retraining.
- **Retraining in a background thread** (`_start_retrain`): DRIFT_CHECK runs inline (cheap);
  an actionable alert or a pending BLOCKED attempt starts `Lifecycle.request_retrain` in a
  daemon thread, so polling and predictions continue. One retrain at a time; a new trigger
  while one runs is recorded `RETRAIN_REQUESTED DEFERRED_RUNNING` and kept as
  `pending_retrain`, so it resumes automatically. Promotion hot-reloads `ServingModel`.
  `Lifecycle._save_state` now takes a lock (two threads write the state file).
- **Labels** are settled from the merged validated history (`add_labels`: next *valid*
  close), only for PREDICTED events; matured outcomes feed performance drift.
- **FINISHED:** fetch the final bars, settle the last label, stop prediction polling, keep
  flushing evidence until the outbox is empty (and no retrain is running) or
  `evidence_deadline_utc` passes; then `STOPPED`.
- **Offline:** no `MarketClient` is constructed (`client is None`); state `IDLE`; test
  asserts zero HTTP calls via respx.
- State files live under `EVIDENCE_PATH`: `state.db`, `history.csv`,
  `lifecycle_state.json`, `snapshots/`. Models come from `MODELS_DIR` (default `models`).

## D-032 — Durable store and evidence outbox (`store.py`, `evidence.py`)

- SQLite (WAL, `synchronous=FULL`, one lock-guarded connection shared across threads)
  instead of JSON files: atomic `INSERT OR IGNORE` makes "persist before send" race-free
  and survives a crash between write and POST.
- `agent_events.jsonl` records every step. Centrally sent (outbox): DRIFT_CHECK (every
  processed event), VALIDATE when any row failed, RETRAIN_REQUESTED/TRAIN/QUALITY_CHECK/
  PROMOTE/REJECT, ABSTAIN, ERROR, and SUBMIT failures. FETCH/PREDICT/accepted SUBMIT stay
  local (the prediction itself is the central record).
- `evidence_id = <event_id|session>-<seq:06d>-<action>` (≤128 chars); `seq` is a persisted
  counter, so ids stay unique across restarts and retries resend the same envelope (200 +
  original receipt). Retrain records carry the triggering event's id plus
  `trigger_evidence_id` of the DRIFT_CHECK that fired.
- Size: envelopes over 60 KiB drop detail values larger than 2 KiB and point to the full
  local record (`truncated: true`), keeping the body under the 64 KiB limit.
- Delivery runs in its own `evidence-sender` thread (woken on each new record), never on
  the prediction path; transient failures stay pending until `evidence_deadline_utc`;
  4xx contract/conflict errors are marked `failed`. Every attempt goes to
  `agent_receipts.jsonl`.
- Verified on the real CSV through the mock: with nvda-v1 serving, 4 events PREDICTED and
  the malformed event abstained INVALID_DATA. With nvda-v2 (trained through the mock's
  replay dates) every event abstained MODEL_UNAVAILABLE because of the leakage guard.
  This is expected in dev only: the real replay continues after the CSV's last date.

## D-033 — Repository renamed to `nvda-22i-0889`

- The GitHub repository was renamed from `nvda-stock-predictor-` to `nvda-22i-0889` to
  match the required `nvda-<ROLL_NO>` name (SPEC "Submission"). `origin` and
  `submission.json` `repo_url` now point to `https://github.com/NaveedAhmed5/nvda-22i-0889`.
  The old URL in D-017 is kept as history.

## D-034 — API and Prometheus metrics (`src/nvda/api/`)

- **Metrics come from the evidence records.** `Evidence.record` gets a `listeners` hook;
  `Metrics.on_record` maps (action, outcome) to counters. Each agent step is counted once,
  where it is recorded, and the agent code needs no Prometheus calls. A failing listener
  is logged and swallowed so metrics can never break a decision.
- **`nvda_predictions_total` counts accepted records only** (SUBMIT `ACCEPTED`, labelled by
  the envelope status), as the SPEC requires. A SUBMIT that is not accepted (REJECTED or
  RETRY_LATER) adds 1 to `nvda_submission_failures_total`. This counts failed submit
  outcomes, not every HTTP retry inside the client.
- **Latency** = `processing_seconds` from fetch to submit for a new event. Polling
  intervals and identical resends after a restart are not counted.
- **Retrain outcomes**: PROMOTE -> promoted, REJECT -> rejected, TRAIN FAILED or
  ERROR RETRAIN_CRASHED -> failed. A TRAIN BLOCKED (too few labels) is not an attempt.
- **All label combinations are created at startup**, so every series exists at 0 before
  the first event. `nvda_model_info` and `nvda_evidence_pending` are set when /metrics is
  scraped, from the live serving model and the outbox.
- **/ready** = a model is loaded and the evidence directory is writable. The lifespan
  loads the model in both modes, so offline mode is ready too. **/prediction/latest**
  returns the stored envelope, which never contains the token; after a restart it shows
  the stored envelope for the current event again.
- Each app has its own `CollectorRegistry`, so tests can build several apps without
  duplicate-metric errors.


## D-035 — Compose stack and monitoring (phase 7)

- One image (`docker/Dockerfile`, python:3.11-slim, non-root uid 10001, `make` installed) is
  used by app, mlflow and the dev-only mock, so the client and server MLflow versions match.
- Named volumes: evidence, models, state, mlflow, prometheus, alertmanager, grafana.
  `docker compose down` keeps them. The image seeds the empty `models` volume.
- `mock` uses profile `dev` only, so the instructor's plain `up` never starts it.
- The Slack webhook is never in Git. Alertmanager's entrypoint writes `$SLACK_WEBHOOK_URL`
  to `/tmp/slack_webhook_url`, which `api_url_file` reads.
- Alerts: NVDADriftDetected, NVDAValidationFailures (increase over 5m > 0),
  NVDASubmissionFailures, AppDown (`up == 0` for 1m).
- Grafana: 7 panels. The prompt asked for 6 but also listed "current model version",
  so that one is a 7th, small stat panel.
- Fixes: `make train` now reads `MODELS_DIR`, the variable the runner reads, with
  `MODELS_PATH` as a fallback; in replay it uses the agent's history under `EVIDENCE_PATH`.

## D-036 — Railway (single service, one volume)

- `$PORT`: CMD `serve` → entrypoint execs uvicorn on `${PORT:-8000}`; compose unchanged.
- One volume at `/evidence`: `state.db` already lives there; set `MODELS_DIR=/evidence/models`,
  `STATE_PATH=/evidence/state`. Defaults (`/models`, `/state`) unchanged.
- `data/train.csv` is restored at build time from the committed DVC cache (`dvc-storage/`)
  and md5-verified, so Railway's Git-only build context has it and no `dvc pull` runs.
- First boot with no model trains from `DATASET_PATH` or else the baked-in snapshot.
- Only one replay instance at a time (duplicate agents would race on the same events).

## D-037 — CI (`.github/workflows/ci.yml`)

- Every push and every PR runs `dvc pull` (from the committed `dvc-storage/`), then `make test`, then `docker build`.
- Only pushes to `main` and `v*` tags publish `ghcr.io/<owner>/nvda-22i-0889` (lowercased) with the tags SHA,
  `latest`, and the version tag. The login uses `GITHUB_TOKEN` with `packages: write`, so the repository holds no
  registry secrets.
- Docker fix: the image build now strips CR when it reads the md5 from `train.csv.dvc`, because a Windows
  checkout has CRLF line endings.

## Final decisions (summary)

- **Data drift:** PSI of log-return, |log-return| and log-volume, last 30 valid sessions
  vs the model's 250-bar reference window, 5 quantile bins, **threshold 0.5**. Simulation
  (1,000 i.i.d. draws): 0.25 → 33% false alarms; **0.5 → 4.9% false alarms, 85% detection of
  a 2× volatility shift** in one window (D-026).
- **Performance drift:** last 20 matured predictions, Brier(model) − Brier(baseline) > 0.03;
  < 15 → insufficient. Actionable = newly detected or ≥ 5 events since last trigger (D-027).
- **Quality gate (`policy.QUALITY_GATE`):** ≥ 250 training + 60 holdout matured rows (else
  BLOCKED, retried); holdout ≥ 40 rows; probabilities finite in [0,1];
  Brier(candidate) ≤ Brier(baseline); Brier(candidate) ≤ Brier(incumbent) + 0.005.
  Pass → PROMOTE + hot reload; fail → REJECT, incumbent keeps serving (D-028).

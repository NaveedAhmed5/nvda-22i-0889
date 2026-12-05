"""Training entry point (``make train``).

Data source, in order: ``--data PATH``; in replay mode the stored visible history
(``$STATE_PATH/history.csv``); else ``data/train.csv`` (DVC) if present; else
``$DATASET_PATH``. Steps: load -> validate (rows after ``as_of`` rejected) -> labels
(next valid row; last row unlabeled) -> past-only features -> walk-forward evaluation
-> fit -> save versioned artifact (+ reference feature window) -> MLflow run ->
registry manifest, ``current`` pointer.

``trained_through`` = latest date whose close is used by any training label
(= max ``label_date``); asserted ``<= as_of``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nvda.data.hashing import canonical_sha256, sha256_file
from nvda.data.history import load_history
from nvda.data.labels import add_labels
from nvda.data.loader import load_csv, to_bars
from nvda.data.validation import validate_bars
from nvda.ml import evaluate as E
from nvda.ml import model as M
from nvda.ml.baseline import causal_baseline
from nvda.ml.drift import drift_features
from nvda.ml.features import FEATURES, build_features
from nvda.ml.registry import Registry
from nvda.policy import DATA_DRIFT, RETRAIN

DATA_MANIFEST = Path("evidence/data_manifest.json")
DEFAULT_TRAIN_CSV = Path("data/train.csv")
EXPERIMENT = "nvda-direction"


def prepare(valid: pd.DataFrame, as_of: str) -> tuple[pd.DataFrame, str]:
    """Training table (date, FEATURES, label, label_date, p_base) and trained_through.

    Only rows whose label is matured by ``as_of`` are kept; the last visible row has no
    label and is therefore never a training row.
    """
    labeled = add_labels(valid)
    labeled = labeled[labeled["label"].notna()]  # drops the last row (label_date None)
    labeled = labeled[labeled["label_date"] <= as_of].reset_index(drop=True)
    labeled = labeled.assign(p_base=causal_baseline(labeled["label"]).to_numpy())
    feats = build_features(valid)
    table = feats.merge(labeled[["date", "label", "label_date", "p_base"]], on="date",
                        how="inner").reset_index(drop=True)
    table["label"] = table["label"].astype(int)
    table = table.tail(RETRAIN.max_train_samples).reset_index(drop=True)
    trained_through = str(table["label_date"].max())
    if trained_through > as_of:
        raise AssertionError(f"trained_through {trained_through} > as_of {as_of}")
    return table, trained_through


def reference_window(valid: pd.DataFrame, trained_through: str) -> pd.DataFrame:
    """Drift reference = drift variables of the last bars used in training."""
    upto = valid[valid["date"] <= trained_through]
    return drift_features(upto).tail(DATA_DRIFT.reference_window).reset_index(drop=True)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()


def data_version(path: Path | None) -> dict[str, Any]:
    """Match the data file against evidence/data_manifest.json to find its DVC tag."""
    if path is None or not path.is_file():
        return {"dvc_tag": None, "data_md5": None}
    md5 = _md5(path)
    tag = None
    if DATA_MANIFEST.is_file():
        man = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))
        tag = next((v["git_tag"] for v in man.get("versions", {}).values()
                    if v.get("md5") == md5), None)
    return {"dvc_tag": tag, "data_md5": md5}


def train(
    valid: pd.DataFrame,
    models_dir: str | Path,
    as_of: str | None = None,
    data_info: dict[str, Any] | None = None,
    mlflow_uri: str | None = None,
    use_mlflow: bool = True,
    promote: bool = True,
) -> dict[str, Any]:
    as_of = as_of or str(valid["date"].iloc[-1])
    table, trained_through = prepare(valid, as_of)
    if len(table) < RETRAIN.min_train_samples:
        raise ValueError(f"insufficient labeled rows: {len(table)} < "
                         f"{RETRAIN.min_train_samples}")
    X, y, pb = table[["date", *FEATURES]], table["label"].to_numpy(), table["p_base"].to_numpy()

    cv = E.select([E.walk_forward(X, y, pb)])
    model = M.fit(X, y, pb)
    model.reference_features = build_features(valid).tail(DATA_DRIFT.reference_window)
    model.reference_drift = reference_window(valid, trained_through)
    p_train = model.predict_proba(X, pb)
    if not np.all(np.isfinite(p_train)) or p_train.min() < 0 or p_train.max() > 1:
        raise AssertionError("non-finite or out-of-range probabilities")

    data_info = dict(data_info or {})
    data_info["data_sha256"] = canonical_sha256(to_bars(valid))
    registry = Registry(models_dir)
    version = registry.next_version()
    metrics = {k: v for k, v in cv.items() if k.startswith("cv_")}
    entry: dict[str, Any] = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "candidate": cv["candidate"],
        "params": {**M.PARAMS, "weight": model.weight},
        "features": list(FEATURES),
        "as_of": as_of,
        "trained_through": trained_through,
        "train_rows": int(len(table)),
        "train_from": str(table["date"].iloc[0]),
        "train_to": str(table["date"].iloc[-1]),
        **data_info,
        "metrics": metrics,
        "folds": cv["folds"],
        "mlflow_run_id": None,
    }
    model.info.update({"version": version, "trained_through": trained_through,
                       "as_of": as_of})
    saved = registry.save(model, entry, version)

    if use_mlflow:
        saved["mlflow_run_id"] = log_mlflow(saved, registry, mlflow_uri)
        man = registry.manifest()
        man["versions"][version]["mlflow_run_id"] = saved["mlflow_run_id"]
        registry.manifest_path.write_text(json.dumps(man, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")
    if promote:
        registry.promote(version)
    return saved


def log_mlflow(entry: dict[str, Any], registry: Registry, uri: str | None) -> str:
    import mlflow

    uri = uri or "sqlite:///mlruns/mlflow.db"
    if uri.startswith("sqlite:///mlruns/"):
        Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        loc = (Path("mlruns/artifacts").resolve().as_uri()
               if uri.startswith("sqlite:") else None)
        mlflow.create_experiment(EXPERIMENT, artifact_location=loc)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=entry["version"]) as run:
        mlflow.log_params({
            **{k: v for k, v in entry["params"].items()},
            "candidate": entry["candidate"], "n_features": len(entry["features"]),
            "n_folds": len(entry["folds"]), "train_rows": entry["train_rows"],
            "trained_through": entry["trained_through"], "as_of": entry["as_of"],
            "dvc_tag": entry.get("dvc_tag"), "data_md5": entry.get("data_md5"),
            "data_sha256": entry.get("data_sha256"), "data_path": entry.get("data_path"),
        })
        mlflow.log_metrics({k: v for k, v in entry["metrics"].items() if v is not None})
        mlflow.set_tags({"model_version": entry["version"],
                         "model_sha256": entry["sha256"],
                         "data_version": entry.get("dvc_tag") or "unversioned"})
        mlflow.log_artifact(entry["path"], artifact_path="model")
        mlflow.log_dict(entry, "model_manifest_entry.json")
        return run.info.run_id


def _resolve_data(args: argparse.Namespace) -> tuple[pd.DataFrame, Path | None]:
    if args.data:
        path = Path(args.data)
        return load_csv(path), path
    from nvda.config import load_settings

    settings = load_settings()
    # the replay agent keeps its validated history under EVIDENCE_PATH (older: STATE_PATH)
    for hist in (Path(settings.evidence_path) / "history.csv",
                 Path(settings.state_path) / "history.csv"):
        if settings.is_replay and hist.is_file():
            return load_history(hist), hist
    path = DEFAULT_TRAIN_CSV if DEFAULT_TRAIN_CSV.is_file() else Path(settings.dataset_path)
    return load_csv(path), path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train an NVDA direction model.")
    ap.add_argument("--data", help="bars CSV (default: replay history, data/train.csv, "
                                   "then DATASET_PATH)")
    ap.add_argument("--as-of", help="latest visible date (default: last valid row)")
    ap.add_argument("--models-dir", default=os.environ.get(
        "MODELS_DIR", os.environ.get("MODELS_PATH", "models")))
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-promote", action="store_true")
    args = ap.parse_args(argv)

    raw, path = _resolve_data(args)
    report = validate_bars(raw, as_of=args.as_of)
    info = {"data_path": path.as_posix() if path else None,
            "data_file_sha256": sha256_file(path) if path else None,
            "invalid_rows": report.n_invalid, **data_version(path)}
    entry = train(report.valid_rows, args.models_dir, args.as_of, info,
                  os.environ.get("MLFLOW_TRACKING_URI"), not args.no_mlflow,
                  not args.no_promote)
    print(json.dumps({k: entry[k] for k in ("version", "sha256", "trained_through",
                                            "dvc_tag", "mlflow_run_id", "metrics")},
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

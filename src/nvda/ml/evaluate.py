"""Walk-forward evaluation: expanding window, chronological folds, no shuffling.

The first half of the rows is the initial training window; the rest is split into
``n_folds`` consecutive test blocks. Fold k trains on every row before its block
(choosing w on that training window's own tail) and predicts the block.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, log_loss

from nvda.ml import model as M

N_FOLDS = 3
INITIAL_TRAIN_FRACTION = 0.5


def metrics(y: np.ndarray, p: np.ndarray, p_base: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    brier = float(np.mean((p - y) ** 2))
    brier_base = float(np.mean((p_base - y) ** 2))
    pred = (p > 0.5).astype(int)
    return {
        "n": int(len(y)),
        "brier": brier,
        "brier_baseline": brier_base,
        "brier_skill": 1.0 - brier / brier_base if brier_base > 0 else None,
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "accuracy": float(np.mean(pred == y)),
        "balanced_accuracy": (float(balanced_accuracy_score(y, pred))
                              if len(set(y.tolist())) == 2 else None),
        "up_rate": float(np.mean(y)),
    }


def walk_forward(X: pd.DataFrame, y: np.ndarray, p_base: np.ndarray,
                 n_folds: int = N_FOLDS) -> dict[str, Any]:
    n = len(X)
    start = int(n * INITIAL_TRAIN_FRACTION)
    edges = np.linspace(start, n, n_folds + 1).astype(int)
    folds = []
    for k in range(n_folds):
        a, b = edges[k], edges[k + 1]
        m = M.fit(X.iloc[:a], y[:a], p_base[:a])
        p = m.predict_proba(X.iloc[a:b], p_base[a:b])
        folds.append({
            "fold": k + 1,
            "train_rows": int(a),
            "test_from": str(X["date"].iloc[a]) if "date" in X else int(a),
            "test_to": str(X["date"].iloc[b - 1]) if "date" in X else int(b - 1),
            "weight": m.weight,
            **metrics(y[a:b], p, p_base[a:b]),
        })
    keys = ("brier", "brier_baseline", "brier_skill", "log_loss", "accuracy",
            "balanced_accuracy")
    mean = {f"cv_{k}": float(np.mean([f[k] for f in folds if f[k] is not None]))
            for k in keys}
    return {"candidate": M.CANDIDATE, "n_folds": n_folds, "folds": folds, **mean}


def select(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Candidate with the best (lowest) mean walk-forward Brier."""
    return min(results, key=lambda r: r["cv_brier"])

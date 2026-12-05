"""Candidate model and baseline shrinkage.

Only candidate: StandardScaler + LogisticRegression with strong L2 (C=0.05).
Final probability = clip(w * p_model + (1 - w) * p_base, 0.02, 0.98), with w picked on a
chronological validation tail by Brier score (DECISIONS D-022).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nvda.ml.features import FEATURES
from nvda.policy import SERVING

CANDIDATE = "logreg_l2"
PARAMS: dict[str, Any] = {"C": 0.05, "max_iter": 1000}  # L2 is the default penalty
W_GRID = tuple(round(x, 2) for x in np.linspace(0.0, 1.0, 11))
CLIP_LO, CLIP_HI = SERVING.probability_clip
VAL_FRACTION = 0.2
MIN_VAL = 60


def make_pipeline() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(**PARAMS))])


def blend(p_model: np.ndarray, p_base: np.ndarray, w: float) -> np.ndarray:
    p = w * np.asarray(p_model, dtype=float) + (1.0 - w) * np.asarray(p_base, dtype=float)
    return np.clip(p, CLIP_LO, CLIP_HI)


def choose_weight(p_model: np.ndarray, p_base: np.ndarray, y: np.ndarray) -> float:
    """Grid w in [0, 1] minimising Brier; ties go to the smaller w (closer to baseline)."""
    scores = [float(np.mean((blend(p_model, p_base, w) - y) ** 2)) for w in W_GRID]
    return float(W_GRID[int(np.argmin(scores))])


@dataclass
class NvdaModel:
    pipeline: Pipeline
    weight: float
    features: tuple[str, ...] = FEATURES
    info: dict[str, Any] = field(default_factory=dict)
    reference_features: pd.DataFrame | None = None  # training window for drift checks
    reference_drift: pd.DataFrame | None = None  # drift_features of the training window

    def predict_proba(self, X: pd.DataFrame, p_base: np.ndarray | float) -> np.ndarray:
        p_model = self.pipeline.predict_proba(X[list(self.features)].to_numpy())[:, 1]
        base = np.broadcast_to(np.asarray(p_base, dtype=float), p_model.shape)
        return blend(p_model, base, self.weight)


def fit(X: pd.DataFrame, y: np.ndarray, p_base: np.ndarray) -> NvdaModel:
    """Choose w on the chronological last 20% (>= 60 rows), then refit on all rows."""
    n = len(X)
    n_val = max(MIN_VAL, int(n * VAL_FRACTION))
    if n - n_val < MIN_VAL:
        raise ValueError(f"not enough rows to fit: {n}")
    Xa = X[list(FEATURES)].to_numpy()
    inner = make_pipeline().fit(Xa[:-n_val], y[:-n_val])
    w = choose_weight(inner.predict_proba(Xa[-n_val:])[:, 1], p_base[-n_val:], y[-n_val:])
    final = make_pipeline().fit(Xa, y)
    return NvdaModel(pipeline=final, weight=w, info={"candidate": CANDIDATE, **PARAMS,
                                                     "n_val_for_weight": n_val})

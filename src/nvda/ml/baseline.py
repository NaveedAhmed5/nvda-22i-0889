"""SPEC scoring baseline: historical UP fraction over up to the last 60 valid labeled
transitions, clipped to [0.05, 0.95]. Constants come from the frozen policy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from nvda.policy import PERFORMANCE_DRIFT

WINDOW = PERFORMANCE_DRIFT.baseline_label_window
LO, HI = PERFORMANCE_DRIFT.baseline_clip
NO_LABELS = 0.5  # no matured label yet: uninformative prior


def baseline_prob(labels: Sequence[int]) -> float:
    """Baseline from matured labels in chronological order (only the last 60 are used)."""
    last = [int(x) for x in list(labels)[-WINDOW:]]
    if not last:
        return NO_LABELS
    return float(np.clip(np.mean(last), LO, HI))


def causal_baseline(labels: pd.Series) -> pd.Series:
    """Per row t: baseline using labels of rows < t only (label t-1 matures at close t)."""
    prior = labels.astype("float64").shift(1).rolling(WINDOW, min_periods=1).mean()
    return prior.fillna(NO_LABELS).clip(LO, HI)

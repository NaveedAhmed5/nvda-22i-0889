"""Drift statistics. Inputs are VALIDATED rows only: invalid rows are data-quality
failures (counted elsewhere), never evidence of drift.

- Data drift: PSI of log-return, abs log-return and log-volume over the last
  ``recent_window`` valid sessions vs the serving model's training reference window.
- Performance drift: Brier on the last ``window`` MATURED predictions vs the baseline
  Brier on the same events.
All criteria come from ``nvda.policy`` (frozen).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from nvda.policy import DATA_DRIFT, PERFORMANCE_DRIFT

DRIFT_COLUMNS = ("log_return", "abs_return", "log_volume")
EPS = 1e-4  # floor for empty-bin proportions


def drift_features(valid: pd.DataFrame) -> pd.DataFrame:
    """Per-row drift variables from validated bars (first row has no return; dropped)."""
    r = np.log(valid["close"].astype("float64")).diff()
    out = pd.DataFrame({
        "date": valid["date"].astype(str).to_numpy(),
        "log_return": r.to_numpy(),
        "abs_return": r.abs().to_numpy(),
        "log_volume": np.log1p(valid["volume"].astype("float64")).to_numpy(),
    })
    return out.dropna().reset_index(drop=True)


def psi(reference: np.ndarray, recent: np.ndarray, bins: int = DATA_DRIFT.bins) -> float:
    """Population stability index with quantile bins taken from the reference."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(recent, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate([[-np.inf], edges, [np.inf]])
    e = np.histogram(ref, edges)[0] / len(ref)
    a = np.histogram(cur, edges)[0] / len(cur)
    e, a = np.maximum(e, EPS), np.maximum(a, EPS)
    return float(np.sum((a - e) * np.log(a / e)))


def data_drift(reference: pd.DataFrame, recent_valid: pd.DataFrame) -> dict[str, Any]:
    """``reference`` = drift_features of the training window; ``recent_valid`` = bars."""
    p = DATA_DRIFT
    ref = reference.tail(p.reference_window)
    cur = drift_features(recent_valid).tail(p.recent_window)
    rec: dict[str, Any] = {
        "kind": "data", "statistic": "psi", "threshold": p.psi_threshold, "bins": p.bins,
        "window": {"recent": p.recent_window, "reference": p.reference_window,
                   "recent_n": len(cur), "reference_n": len(ref),
                   "recent_from": cur["date"].iloc[0] if len(cur) else None,
                   "recent_to": cur["date"].iloc[-1] if len(cur) else None,
                   "reference_to": str(ref["date"].iloc[-1]) if len(ref) else None},
        "min_samples": {"recent": p.min_recent_samples, "reference": p.min_reference_samples},
    }
    if len(cur) < p.min_recent_samples or len(ref) < p.min_reference_samples:
        return {**rec, "result": "insufficient", "detected": False, "psi": {}}
    values = {c: psi(ref[c].to_numpy(), cur[c].to_numpy()) for c in DRIFT_COLUMNS}
    flagged = [c for c, v in values.items() if v > p.psi_threshold]
    return {**rec, "psi": values, "statistic_max": max(values.values()),
            "flagged": flagged, "detected": bool(flagged),
            "result": "detected" if flagged else "ok"}


def performance_drift(matured: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """``matured``: chronological dicts with ``p`` (submitted prob), ``p_base`` and ``y``."""
    p = PERFORMANCE_DRIFT
    last = [m for m in matured if m.get("y") is not None and m.get("p") is not None][-p.window:]
    rec: dict[str, Any] = {"kind": "performance", "statistic": "brier_minus_baseline",
                           "threshold": p.brier_margin_vs_baseline,
                           "window": p.window, "n": len(last),
                           "min_samples": p.min_matured_samples}
    if len(last) < p.min_matured_samples:
        return {**rec, "result": "insufficient", "detected": False}
    y = np.array([int(m["y"]) for m in last])
    bm = float(np.mean((np.array([m["p"] for m in last]) - y) ** 2))
    bb = float(np.mean((np.array([m["p_base"] for m in last]) - y) ** 2))
    detected = bm - bb > p.brier_margin_vs_baseline
    return {**rec, "brier_model": bm, "brier_baseline": bb, "statistic_value": bm - bb,
            "detected": bool(detected), "result": "detected" if detected else "ok"}

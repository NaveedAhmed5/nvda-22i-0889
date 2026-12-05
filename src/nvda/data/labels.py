"""Supervised labels: UP (1) iff the next valid row closes higher; ties are DOWN (0).

``label(t) = 1 if close(t+1) > close(t) else 0`` where ``t+1`` is the **next row of the
validated data**, never ``date + 1 day``: weekends and holidays are not missing rows,
and an excluded invalid row is skipped so the next valid close is used (SPEC: "Ground
truth UP iff next valid close > current valid close").

The last visible row has no label (``<NA>``): its next close is in the future.
``label_date`` records which row supplied the outcome, so training code can check that
every label it uses was observable by its cutoff.
"""

from __future__ import annotations

import pandas as pd

from nvda.data.validation import parse_iso_date


def add_labels(valid: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of validated bars with ``label`` (nullable Int8) and ``label_date``."""
    dates = valid["date"].tolist()
    parsed = [parse_iso_date(d) for d in dates]
    if any(d is None for d in parsed):
        raise ValueError("add_labels expects validated rows (invalid date found)")
    if any(b <= a for a, b in zip(parsed, parsed[1:], strict=False)):
        raise ValueError("add_labels expects strictly ascending unique dates")

    out = valid.copy().reset_index(drop=True)
    next_close = out["close"].shift(-1)
    label = (next_close > out["close"]).astype("Int8")
    label[next_close.isna()] = pd.NA
    out["label"] = label
    out["label_date"] = pd.Series(dates[1:] + [None], dtype=object)
    return out


def labeled_rows(valid: pd.DataFrame) -> pd.DataFrame:
    """Only rows whose outcome is already observable (drops the last row)."""
    out = add_labels(valid)
    return out[out["label"].notna()].reset_index(drop=True)

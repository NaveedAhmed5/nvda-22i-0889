"""Per-row validation of daily bars (docs/SPEC.md section 4).

Rules, each producing a reason code on the offending row:

| reason                     | rule |
|----------------------------|------|
| ``date_invalid``           | not a real calendar date in strict ``YYYY-MM-DD`` form |
| ``date_after_as_of``       | later than the snapshot's ``as_of`` (future data) |
| ``date_duplicate``         | the same date appears more than once: **every** copy is excluded |
| ``date_out_of_order``      | breaks strictly ascending order (see below) |
| ``<price>_not_finite``     | open/high/low/close missing, non-numeric, NaN or infinite |
| ``<price>_not_positive``   | open/high/low/close <= 0 |
| ``high_below_low``         | high < low |
| ``open_outside_range``     | open not within [low, high] |
| ``close_outside_range``    | close not within [low, high] |
| ``volume_not_finite``      | volume missing, non-numeric, NaN or infinite |
| ``volume_negative``        | volume < 0 (zero is allowed) |
| ``volume_not_integer``     | volume has a fractional part |

Invalid rows are excluded and reported. Nothing is repaired, filled or fabricated.

Duplicates: when two rows share a date we cannot know which is correct, so all copies
are excluded rather than guessing (DECISIONS D-011).

Ordering: among rows with a valid, unique date, we keep the longest strictly ascending
subsequence in received order and flag the rest as ``date_out_of_order``. This excludes
the fewest rows: one misplaced date flags that row only, not every row after it.
"""

from __future__ import annotations

import bisect
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date as Date
from typing import Any

import pandas as pd

from nvda.data.loader import COLUMNS

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")


def parse_iso_date(value: Any) -> Date | None:
    """Strict ``YYYY-MM-DD`` -> ``date``; anything else -> ``None``."""
    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        return None
    try:
        return Date.fromisoformat(value)
    except ValueError:
        return None


@dataclass
class ValidationReport:
    valid_rows: pd.DataFrame
    invalid_rows: list[dict[str, Any]] = field(default_factory=list)
    n_input: int = 0
    first_date: str | None = None  # earliest well-formed date in the input (valid or not)
    last_date: str | None = None

    @property
    def n_valid(self) -> int:
        return len(self.valid_rows)

    @property
    def n_invalid(self) -> int:
        return len(self.invalid_rows)

    def reason_counts(self) -> dict[str, int]:
        c = Counter(r for row in self.invalid_rows for r in row["reasons"])
        return dict(sorted(c.items()))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable summary for evidence (valid rows as a count)."""
        return {
            "n_input": self.n_input,
            "n_valid": self.n_valid,
            "n_invalid": self.n_invalid,
            "first_date": self.first_date,
            "last_date": self.last_date,
            "reason_counts": self.reason_counts(),
            "invalid_rows": self.invalid_rows,
        }


def _longest_increasing(positions: list[int], keys: list[Date]) -> set[int]:
    """Positions forming the longest strictly increasing subsequence of ``keys``."""
    tails: list[Date] = []  # smallest tail key of an increasing run of each length
    tail_idx: list[int] = []  # index into ``keys`` of that tail
    prev: list[int] = [-1] * len(keys)
    for i, k in enumerate(keys):
        j = bisect.bisect_left(tails, k)
        if j == len(tails):
            tails.append(k)
            tail_idx.append(i)
        else:
            tails[j] = k
            tail_idx[j] = i
        prev[i] = tail_idx[j - 1] if j > 0 else -1
    keep: set[int] = set()
    i = tail_idx[-1] if tail_idx else -1
    while i >= 0:
        keep.add(positions[i])
        i = prev[i]
    return keep


def validate_bars(df: pd.DataFrame, as_of: str | None = None) -> ValidationReport:
    """Validate loader output. ``as_of`` (optional) rejects rows dated after it."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    as_of_date = parse_iso_date(as_of) if as_of is not None else None
    if as_of is not None and as_of_date is None:
        raise ValueError(f"as_of is not a valid ISO date: {as_of!r}")

    n = len(df)
    reasons: list[list[str]] = [[] for _ in range(n)]
    dates: list[Date | None] = [parse_iso_date(v) for v in df["date"].tolist()]

    # --- dates: format, future, duplicates, order -----------------------------
    for i, d in enumerate(dates):
        if d is None:
            reasons[i].append("date_invalid")
        elif as_of_date is not None and d > as_of_date:
            reasons[i].append("date_after_as_of")
    counts = Counter(d for d in dates if d is not None)
    for i, d in enumerate(dates):
        if d is not None and counts[d] > 1:
            reasons[i].append("date_duplicate")
    unique_pos = [i for i, d in enumerate(dates) if d is not None and counts[d] == 1]
    in_order = _longest_increasing(unique_pos, [dates[i] for i in unique_pos])
    for i in unique_pos:
        if i not in in_order:
            reasons[i].append("date_out_of_order")

    # --- prices and volume ------------------------------------------------------
    cols = {c: df[c].tolist() for c in (*PRICE_COLUMNS, "volume")}
    for i in range(n):
        p = {c: cols[c][i] for c in PRICE_COLUMNS}
        finite = {c: isinstance(v, float | int) and math.isfinite(v) for c, v in p.items()}
        for c in PRICE_COLUMNS:
            if not finite[c]:
                reasons[i].append(f"{c}_not_finite")
            elif p[c] <= 0:
                reasons[i].append(f"{c}_not_positive")
        if finite["high"] and finite["low"] and p["high"] < p["low"]:
            reasons[i].append("high_below_low")
        if finite["high"] and finite["low"]:
            for c in ("open", "close"):
                if finite[c] and not (p["low"] <= p[c] <= p["high"]):
                    reasons[i].append(f"{c}_outside_range")

        v = cols["volume"][i]
        if not (isinstance(v, float | int) and math.isfinite(v)):
            reasons[i].append("volume_not_finite")
        else:
            if v < 0:
                reasons[i].append("volume_negative")
            if v != math.floor(v):
                reasons[i].append("volume_not_integer")

    valid_mask = [not r for r in reasons]
    valid = df.loc[valid_mask, list(COLUMNS)].copy().reset_index(drop=True)
    valid["volume"] = valid["volume"].astype("int64")
    invalid = [
        {
            "index": i,
            "date": df["date"].iat[i] if isinstance(df["date"].iat[i], str) else None,
            "reasons": reasons[i],
        }
        for i in range(n)
        if reasons[i]
    ]
    well_formed = sorted(d for d in dates if d is not None)
    return ValidationReport(
        valid_rows=valid,
        invalid_rows=invalid,
        n_input=n,
        first_date=well_formed[0].isoformat() if well_formed else None,
        last_date=well_formed[-1].isoformat() if well_formed else None,
    )

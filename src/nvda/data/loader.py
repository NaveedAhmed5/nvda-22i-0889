"""Load daily bars from the development CSV or an API ``bars`` list.

Output: a DataFrame with exactly ``date, open, high, low, close, volume``.

"Normalise types without altering values":
- ``date`` stays the original string (``None`` if absent or not a string). It is not
  parsed or reformatted here; ``validation`` decides whether it is a valid ISO date.
- prices and volume become ``float64``. A value that cannot be represented as a number
  (missing, blank, non-numeric text, JSON ``true``/``false``) becomes ``NaN`` and is
  rejected later by validation. Nothing is rounded, clipped, filled or interpolated.
- ``volume`` is kept as float here on purpose: casting to int would silently truncate
  a malformed fractional volume such as ``12.5``, which validation must reject.
  ``validation`` casts the *valid* rows to ``int64``.

Row order is preserved exactly as received; no sorting, deduplication or filtering
other than selecting one symbol from a multi-ticker CSV (DECISIONS D-004).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

COLUMNS: tuple[str, ...] = ("date", "open", "high", "low", "close", "volume")
NUMERIC_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
SYMBOL_COLUMN = "Name"  # extra column in the multi-ticker development CSV
DEFAULT_SYMBOL = "NVDA"


class LoaderError(ValueError):
    """The input does not have the required structure (not a per-row data problem)."""


def _csv_number(text: str) -> float:
    s = text.strip()
    if not s:
        return math.nan
    try:
        return float(s)
    except ValueError:
        return math.nan


def _api_number(value: Any) -> float:
    # The contract says "numbers": bool is an int subclass in Python but is not a
    # number in JSON, and numeric strings are a contract violation -> NaN (invalid).
    if isinstance(value, bool) or not isinstance(value, int | float):
        return math.nan
    try:
        return float(value)
    except OverflowError:  # int too large for float
        return math.nan


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    # Build each column explicitly: pandas >= 3 would infer its string dtype for
    # ``date`` and turn ``None`` into ``NaN``; plain ``object`` keeps the value as received.
    data: dict[str, pd.Series] = {
        "date": pd.Series([r["date"] for r in rows], dtype=object),
        **{c: pd.Series([r[c] for r in rows], dtype="float64") for c in NUMERIC_COLUMNS},
    }
    return pd.DataFrame(data, columns=list(COLUMNS))


def load_csv(path: str | Path, symbol: str = DEFAULT_SYMBOL) -> pd.DataFrame:
    """Read a bars CSV. If it has a ``Name`` column, keep only ``symbol`` rows."""
    path = Path(path)
    if not path.is_file():
        raise LoaderError(f"dataset not found: {path}")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False)
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise LoaderError(f"{path}: missing required column(s): {', '.join(missing)}")
    if SYMBOL_COLUMN in raw.columns:
        raw = raw[raw[SYMBOL_COLUMN] == symbol]
        if raw.empty:
            raise LoaderError(f"{path}: no rows for symbol {symbol!r}")
    rows = [
        {
            "date": r["date"],
            **{c: _csv_number(r[c]) for c in NUMERIC_COLUMNS},
        }
        for r in raw[list(COLUMNS)].to_dict("records")
    ]
    return _frame(rows)


def load_api_bars(bars: Iterable[Any]) -> pd.DataFrame:
    """Convert the API ``bars`` list. Malformed entries become invalid rows, never errors."""
    if isinstance(bars, str | bytes | Mapping) or not isinstance(bars, Iterable):
        raise LoaderError("bars must be a JSON array")
    rows = []
    for bar in bars:
        if not isinstance(bar, Mapping):
            rows.append({"date": None, **{c: math.nan for c in NUMERIC_COLUMNS}})
            continue
        date = bar.get("date")
        rows.append(
            {
                "date": date if isinstance(date, str) else None,
                **{c: _api_number(bar.get(c)) for c in NUMERIC_COLUMNS},
            }
        )
    return _frame(rows)


def to_bars(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Valid DataFrame -> list of contract bars (``float`` prices, ``int`` volume)."""
    return [
        {
            "date": str(r["date"]),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": int(r["volume"]),
        }
        for r in df[list(COLUMNS)].to_dict("records")
    ]

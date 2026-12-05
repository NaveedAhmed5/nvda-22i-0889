"""Hashes for submission provenance (docs/SPEC.md "Prediction submission").

``data_sha256`` = lowercase SHA-256 hex of the canonical input snapshot:

    bars sorted by date (stable for duplicate dates), then
    json.dumps(bars, sort_keys=True, separators=(',', ':'),
               ensure_ascii=False, allow_nan=False)
    encoded as UTF-8.

It must be computed over the bars **as received** from the API (the raw parsed JSON
list), not over the validated/normalized DataFrame, so the instructor can reproduce it.

If sorting or serialization fails (e.g. a ``null`` date cannot be compared with a
string, or a NaN is present), the result is ``None``. The spec allows a null
``data_sha256`` only for ``INVALID_DATA`` abstentions; the agent must enforce that.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20


def canonical_json(bars: list[Any]) -> str:
    """Canonical serialization; raises on unsortable or non-serializable input."""
    ordered = sorted(bars, key=lambda b: b["date"])  # sorted() is stable
    return json.dumps(
        ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def canonical_sha256(bars: list[Any]) -> str | None:
    try:
        text = canonical_json(bars)
    except (TypeError, ValueError, KeyError, AttributeError, IndexError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Lowercase SHA-256 hex of a file's bytes (model artifacts, snapshots)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()

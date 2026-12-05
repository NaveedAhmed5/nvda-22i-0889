"""Stored bar history, snapshot merging and raw-snapshot archiving.

Merge rule (SPEC: "latest snapshot authoritative, including corrections"; "do not
blindly append the whole window"; "keep sufficient earlier valid history"):

- The snapshot covers every date from its earliest well-formed date onward
  (``covered_from``). For that range the snapshot's *valid* rows replace history:
  repaired values overwrite old ones, and a history date the snapshot omits or now
  reports as malformed is dropped. We never fall back to an old value the authority
  no longer confirms.
- History strictly before ``covered_from`` is kept unchanged (older than the window).

The raw snapshot is archived byte-for-byte *before* any parsing, so the original is
preserved even if a later snapshot repairs it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from nvda.data.loader import COLUMNS, load_csv
from nvda.data.validation import validate_bars

SNAPSHOT_DIR = "snapshots"
_SAFE = re.compile(r"[^A-Za-z0-9._-]")


@dataclass
class MergeResult:
    history: pd.DataFrame
    covered_from: str | None
    added: list[str] = field(default_factory=list)
    replaced: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    kept_older: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "covered_from": self.covered_from,
            "n_history": len(self.history),
            "added": self.added,
            "replaced": self.replaced,
            "removed": self.removed,
            "unchanged": self.unchanged,
            "kept_older": self.kept_older,
        }


def empty_history() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNS})
    df["date"] = df["date"].astype(object)
    df["volume"] = df["volume"].astype("int64")
    return df


def merge_snapshot(
    history: pd.DataFrame, snapshot_valid: pd.DataFrame, covered_from: str | None
) -> MergeResult:
    """Merge validated snapshot rows into validated history (both ascending, unique).

    ``covered_from`` is the earliest well-formed date in the *raw* snapshot
    (``ValidationReport.first_date``), so a malformed first row still counts as covered.
    """
    snap = snapshot_valid[list(COLUMNS)].copy()
    if covered_from is None and not snap.empty:
        covered_from = str(snap["date"].iloc[0])
    if covered_from is None:  # snapshot carries no dates at all: nothing authoritative
        return MergeResult(history=history.copy().reset_index(drop=True), covered_from=None,
                           kept_older=len(history))

    hist = history[list(COLUMNS)]
    older = hist[hist["date"] < covered_from]
    in_range = hist[hist["date"] >= covered_from].set_index("date")
    snap_idx = snap.set_index("date")

    result = MergeResult(history=pd.DataFrame(), covered_from=covered_from,
                         kept_older=len(older))
    for d, row in snap_idx.iterrows():
        if d not in in_range.index:
            result.added.append(d)
        elif not row.equals(in_range.loc[d]):
            result.replaced.append(d)
        else:
            result.unchanged += 1
    result.removed = [d for d in in_range.index if d not in snap_idx.index]

    merged = pd.concat([older, snap], ignore_index=True)
    merged["volume"] = merged["volume"].astype("int64")
    result.history = merged.sort_values("date", kind="stable").reset_index(drop=True)
    return result


def save_history(df: pd.DataFrame, path: str | Path) -> Path:
    """Atomically write validated history as CSV (float repr round-trips exactly)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df[list(COLUMNS)].to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)
    return path


def load_history(path: str | Path) -> pd.DataFrame:
    """Read stored history; re-validated so a corrupted file cannot inject bad rows."""
    path = Path(path)
    if not path.is_file():
        return empty_history()
    report = validate_bars(load_csv(path))
    if report.n_invalid:
        raise ValueError(f"stored history {path} has {report.n_invalid} invalid rows")
    return report.valid_rows


def _snapshot_stem(event_id: str | None, now: datetime | None) -> str:
    if event_id:
        stem = _SAFE.sub("_", event_id).strip("._") or "event"
        return stem[:120]
    ts = (now or datetime.now(UTC)).astimezone(UTC)
    return ts.strftime("%Y%m%dT%H%M%S.%fZ")


def save_raw_snapshot(
    raw: bytes | str,
    evidence_path: str | Path,
    event_id: str | None = None,
    now: datetime | None = None,
) -> Path:
    """Archive the raw response body unchanged to ``<evidence>/snapshots/<name>.json``.

    ``<name>`` is the sanitized ``event_id`` or, without one, a UTC timestamp. Files are
    never overwritten: identical content returns the existing file (repeated poll);
    different content for the same name gets a ``__2``, ``__3`` ... suffix.
    """
    data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
    folder = Path(evidence_path) / SNAPSHOT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    stem = _snapshot_stem(event_id, now)
    n = 1
    while True:
        target = folder / (f"{stem}.json" if n == 1 else f"{stem}__{n}.json")
        try:
            with target.open("xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            return target
        except FileExistsError:
            if target.read_bytes() == data:
                return target
            n += 1

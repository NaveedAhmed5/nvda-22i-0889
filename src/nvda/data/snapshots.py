"""Build the DVC-versioned training snapshots and ``evidence/data_manifest.json``.

    python -m nvda.data.snapshots            # or: make data

- v1 = NVDA rows of the development CSV excluding the last 250 rows (initial snapshot)
- v2 = all NVDA rows (changed snapshot: +250 newer sessions)

Rows are copied with their original field text (only the six contract columns, the
``Name`` column dropped), so the snapshot values are byte-identical to the source.
Then: ``dvc add data/snapshots/v1.csv data/snapshots/v2.csv && dvc push``.
The manifest is deterministic (no timestamps), so re-running it is a no-op diff.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from nvda.data.hashing import sha256_file
from nvda.data.loader import COLUMNS, DEFAULT_SYMBOL, SYMBOL_COLUMN, load_csv
from nvda.data.validation import validate_bars

V1_EXCLUDE_LAST = 250
SNAPSHOT_NAMES = ("v1", "v2")


def _md5(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    h.update(path.read_bytes())
    return h.hexdigest()


def _read_symbol_rows(source: Path, symbol: str) -> list[list[str]]:
    with source.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        has_symbol = SYMBOL_COLUMN in (reader.fieldnames or [])
        return [
            [r[c] for c in COLUMNS]
            for r in reader
            if not has_symbol or r[SYMBOL_COLUMN] == symbol
        ]


def _write(rows: list[list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)


def _describe(path: Path) -> dict[str, Any]:
    report = validate_bars(load_csv(path))
    v = report.valid_rows
    return {
        "path": path.as_posix(),
        "dvc_file": f"{path.as_posix()}.dvc",
        "rows": report.n_input,
        "first_date": str(v["date"].iloc[0]) if len(v) else None,
        "last_date": str(v["date"].iloc[-1]) if len(v) else None,
        "sha256": sha256_file(path),
        "md5": _md5(path),
        "validation": {
            "n_valid": report.n_valid,
            "n_invalid": report.n_invalid,
            "reason_counts": report.reason_counts(),
        },
    }


def build(source: Path, out_dir: Path, manifest: Path, symbol: str = DEFAULT_SYMBOL) -> dict:
    rows = _read_symbol_rows(source, symbol)
    if len(rows) <= V1_EXCLUDE_LAST:
        raise ValueError(f"need more than {V1_EXCLUDE_LAST} {symbol} rows, got {len(rows)}")
    paths = {name: out_dir / f"{name}.csv" for name in SNAPSHOT_NAMES}
    _write(rows[:-V1_EXCLUDE_LAST], paths["v1"])
    _write(rows, paths["v2"])

    with source.open(newline="", encoding="utf-8") as f:
        source_rows = sum(1 for _ in f) - 1
    data: dict[str, Any] = {
        "generator": "python -m nvda.data.snapshots",
        "symbol": symbol,
        "source": {
            "path": source.as_posix(),
            "sha256": sha256_file(source),
            "rows_total": source_rows,
            "rows_symbol": len(rows),
        },
        "dvc_remote": {"name": "localstore", "url": "dvc-storage", "committed_to_git": True},
        "snapshots": {
            "v1": {
                **_describe(paths["v1"]),
                "description": f"initial: {symbol} rows excluding the last {V1_EXCLUDE_LAST}",
                "git_tag": "data-v1",
            },
            "v2": {
                **_describe(paths["v2"]),
                "description": f"changed: all {symbol} rows (+{V1_EXCLUDE_LAST} newer sessions)",
                "git_tag": "data-v2",
            },
        },
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=Path("data/nvda.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/snapshots"))
    ap.add_argument("--manifest", type=Path, default=Path("evidence/data_manifest.json"))
    ap.add_argument("--symbol", default=DEFAULT_SYMBOL)
    args = ap.parse_args(argv)
    data = build(args.source, args.out_dir, args.manifest, args.symbol)
    for name, s in data["snapshots"].items():
        print(f"{name}: {s['rows']} rows {s['first_date']}..{s['last_date']} sha256={s['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

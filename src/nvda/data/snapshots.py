"""Build the DVC-tracked training file ``data/train.csv`` and its manifest entry.

One tracked path that changes over time; each version is a Git commit + tag:

    python -m nvda.data.snapshots --version v1   # NVDA rows except the last 250
    dvc add data/train.csv && dvc push            # commit, tag data-v1
    python -m nvda.data.snapshots --version v2   # all NVDA rows
    dvc add data/train.csv && dvc push            # commit, tag data-v2

(``make data VERSION=v1|v2`` runs both steps.)

Rows keep their original CSV field text (the six contract columns; ``Name`` dropped),
so values are byte-identical to the source and the output is deterministic.
``evidence/data_manifest.json`` keeps one entry per version (md5 = the DVC object id,
sha256, rows, dates, validation, git tag) plus ``current_version`` = the version
``data/train.csv.dvc`` points to in this commit. No timestamps, so re-running is a
no-op diff.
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

TRAIN_PATH = Path("data/train.csv")
MANIFEST_PATH = Path("evidence/data_manifest.json")
SOURCE_PATH = Path("data/nvda.csv")

VERSIONS: dict[str, dict[str, Any]] = {
    "v1": {"exclude_last": 250, "description": "initial: NVDA rows except the last 250"},
    "v2": {"exclude_last": 0, "description": "changed: all NVDA rows (+250 newer sessions)"},
}


def md5_file(path: Path) -> str:
    """Plain MD5 of the file bytes = DVC 3 object id for a single file."""
    h = hashlib.md5(usedforsecurity=False)
    h.update(path.read_bytes())
    return h.hexdigest()


def read_source(source: Path, symbol: str) -> tuple[list[list[str]], dict[str, Any]]:
    """Original field text of ``symbol`` rows, plus facts about the source file."""
    with source.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        has_symbol = SYMBOL_COLUMN in (reader.fieldnames or [])
        symbols: set[str] = set()
        rows: list[list[str]] = []
        total = 0
        for r in reader:
            total += 1
            if has_symbol:
                symbols.add(r[SYMBOL_COLUMN])
                if r[SYMBOL_COLUMN] != symbol:
                    continue
            rows.append([r[c] for c in COLUMNS])
    info = {
        "path": source.as_posix(),
        "sha256": sha256_file(source),
        "rows_total": total,
        "symbol_column": SYMBOL_COLUMN if has_symbol else None,
        "symbols": len(symbols) if has_symbol else 1,
        "rows_symbol": len(rows),
        "tracked_in_git": False,
        "tracked_in_dvc": False,
    }
    return rows, info


def write_rows(rows: list[list[str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)


def describe(path: Path) -> dict[str, Any]:
    report = validate_bars(load_csv(path))
    v = report.valid_rows
    return {
        "rows": report.n_input,
        "first_date": str(v["date"].iloc[0]) if len(v) else None,
        "last_date": str(v["date"].iloc[-1]) if len(v) else None,
        "md5": md5_file(path),
        "sha256": sha256_file(path),
        "validation": {
            "n_valid": report.n_valid,
            "n_invalid": report.n_invalid,
            "reason_counts": report.reason_counts(),
        },
    }


def _load_manifest(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def write_manifest(
    manifest_path: Path,
    source_info: dict[str, Any],
    symbol: str,
    train_path: Path,
    version: str | None = None,
    entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    old = _load_manifest(manifest_path)
    versions = dict(old.get("versions", {}))
    if version is not None and entry is not None:
        versions[version] = entry
    data = {
        "generator": "python -m nvda.data.snapshots",
        "symbol": symbol,
        "source": source_info,
        "dvc": {
            "tracked_path": train_path.as_posix(),
            "dvc_file": f"{train_path.as_posix()}.dvc",
            "remote": {"name": "localstore", "url": "dvc-storage"},
            "cache_dir": "dvc-storage",
            "packaged_in_git": True,
        },
        "current_version": version if version is not None else old.get("current_version"),
        "versions": {k: versions[k] for k in sorted(versions)},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return data


def build(
    version: str,
    source: Path = SOURCE_PATH,
    train_path: Path = TRAIN_PATH,
    manifest_path: Path = MANIFEST_PATH,
    symbol: str = DEFAULT_SYMBOL,
) -> dict[str, Any]:
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}; expected one of {sorted(VERSIONS)}")
    spec = VERSIONS[version]
    rows, source_info = read_source(source, symbol)
    n = spec["exclude_last"]
    if len(rows) <= n:
        raise ValueError(f"need more than {n} {symbol} rows, got {len(rows)}")
    write_rows(rows[: len(rows) - n], train_path)
    entry = {
        "git_tag": f"data-{version}",
        "description": spec["description"],
        "excluded_last_rows": n,
        **describe(train_path),
    }
    return write_manifest(manifest_path, source_info, symbol, train_path, version, entry)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build data/train.csv for a data version.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--version", choices=sorted(VERSIONS))
    group.add_argument("--manifest-only", action="store_true",
                       help="refresh source info in the manifest; keep versions unchanged")
    ap.add_argument("--source", type=Path, default=SOURCE_PATH)
    ap.add_argument("--train-path", type=Path, default=TRAIN_PATH)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--symbol", default=DEFAULT_SYMBOL)
    args = ap.parse_args(argv)
    if args.manifest_only:
        _, info = read_source(args.source, args.symbol)
        write_manifest(args.manifest, info, args.symbol, args.train_path)
        print(f"manifest refreshed: {args.manifest}")
        return 0
    data = build(args.version, args.source, args.train_path, args.manifest, args.symbol)
    e = data["versions"][args.version]
    print(f"{args.version} -> {args.train_path}: {e['rows']} rows "
          f"{e['first_date']}..{e['last_date']} md5={e['md5']} sha256={e['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

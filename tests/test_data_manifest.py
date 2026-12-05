"""data/train.csv.dvc, the packaged DVC cache and evidence/data_manifest.json agree.

Written to hold at every commit: before any version is tracked, at data-v1 (one
version) and at data-v2 (both versions).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from nvda.data.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evidence" / "data_manifest.json"
STORE = ROOT / "dvc-storage" / "files" / "md5"


@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _cached(md5: str) -> Path:
    return STORE / md5[:2] / md5[2:]


def _dvc_md5(dvc_file: Path) -> str:
    m = re.search(r"md5: ([0-9a-f]{32})", dvc_file.read_text(encoding="utf-8"))
    assert m, f"no md5 in {dvc_file}"
    return m.group(1)


def test_source_recorded_but_not_versioned(manifest):
    src = manifest["source"]
    assert re.fullmatch(r"[0-9a-f]{64}", src["sha256"])
    assert src["rows_symbol"] > 250 and src["symbols"] >= 1
    assert src["tracked_in_git"] is False and src["tracked_in_dvc"] is False
    assert not (ROOT / "data" / "nvda.csv.dvc").exists()


def test_each_version_is_in_the_packaged_cache(manifest):
    for name, v in manifest["versions"].items():
        assert v["git_tag"] == f"data-{name}"
        assert re.fullmatch(r"[0-9a-f]{32}", v["md5"])
        assert v["validation"]["n_invalid"] == 0
        cached = _cached(v["md5"])
        assert cached.is_file(), f"{name}: DVC object missing from dvc-storage (dvc push)"
        assert sha256_file(cached) == v["sha256"]


def test_dvc_pointer_matches_current_version(manifest):
    dvc_file = ROOT / manifest["dvc"]["dvc_file"]
    current = manifest["current_version"]
    if not dvc_file.exists():
        assert current is None
        return
    assert current in manifest["versions"]
    assert _dvc_md5(dvc_file) == manifest["versions"][current]["md5"]


def test_workspace_train_csv_matches_current_version(manifest):
    path = ROOT / manifest["dvc"]["tracked_path"]
    if manifest["current_version"] is None or not path.is_file():
        pytest.skip("data/train.csv not checked out (run `dvc checkout`)")
    assert sha256_file(path) == manifest["versions"][manifest["current_version"]]["sha256"]


def test_v2_extends_v1_by_250_newer_rows(manifest):
    versions = manifest["versions"]
    if not {"v1", "v2"} <= versions.keys():
        pytest.skip("both versions not recorded yet")
    v1, v2 = versions["v1"], versions["v2"]
    assert v1["rows"] == v2["rows"] - 250
    assert v1["first_date"] == v2["first_date"] and v1["last_date"] < v2["last_date"]
    lines1 = _cached(v1["md5"]).read_text(encoding="utf-8").splitlines()
    lines2 = _cached(v2["md5"]).read_text(encoding="utf-8").splitlines()
    assert lines2[: len(lines1)] == lines1

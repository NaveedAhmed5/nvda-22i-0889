"""The DVC snapshots, their .dvc pointers and evidence/data_manifest.json agree."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from nvda.data.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evidence" / "data_manifest.json"


@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_records_both_versions(manifest):
    v1, v2 = manifest["snapshots"]["v1"], manifest["snapshots"]["v2"]
    assert v1["rows"] == v2["rows"] - 250
    assert v1["first_date"] == v2["first_date"] and v1["last_date"] < v2["last_date"]
    for s in (v1, v2):
        assert re.fullmatch(r"[0-9a-f]{64}", s["sha256"])
        assert re.fullmatch(r"[0-9a-f]{32}", s["md5"])
        assert s["validation"]["n_invalid"] == 0


@pytest.mark.parametrize("name", ["v1", "v2"])
def test_dvc_pointer_matches_manifest(manifest, name):
    s = manifest["snapshots"][name]
    text = (ROOT / s["dvc_file"]).read_text(encoding="utf-8")
    assert f"md5: {s['md5']}" in text
    cached = ROOT / "dvc-storage" / "files" / "md5" / s["md5"][:2] / s["md5"][2:]
    assert cached.is_file(), "packaged DVC cache missing (run dvc push)"
    assert sha256_file(cached) == s["sha256"]


@pytest.mark.parametrize("name", ["v1", "v2"])
def test_workspace_snapshot_matches_manifest(manifest, name):
    path = ROOT / manifest["snapshots"][name]["path"]
    if not path.is_file():
        pytest.skip("snapshot not checked out (run `dvc pull`)")
    assert sha256_file(path) == manifest["snapshots"][name]["sha256"]


def test_v1_is_prefix_of_v2(manifest):
    paths = [ROOT / manifest["snapshots"][n]["path"] for n in ("v1", "v2")]
    if not all(p.is_file() for p in paths):
        pytest.skip("snapshots not checked out (run `dvc pull`)")
    v1, v2 = (p.read_text(encoding="utf-8").splitlines() for p in paths)
    assert v2[: len(v1)] == v1

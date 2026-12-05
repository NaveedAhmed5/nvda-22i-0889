"""Unit tests for the data/train.csv builder (no real dataset needed)."""

from __future__ import annotations

import json

import pytest

from nvda.data.snapshots import build, md5_file

HEADER = "date,open,high,low,close,volume,Name\n"


@pytest.fixture
def source(tmp_path):
    lines = [HEADER]
    for i in range(300):
        d = f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}"
        lines.append(f"{d},10.0,11.5,9.25,10.125,{1000 + i},NVDA\n")
        lines.append(f"{d},1,1,1,1,1,AAL\n")
    p = tmp_path / "multi.csv"
    p.write_text("".join(lines), encoding="utf-8")
    return p


def test_v1_then_v2_on_one_path(tmp_path, source):
    train, manifest = tmp_path / "data" / "train.csv", tmp_path / "m.json"
    build("v1", source, train, manifest)
    v1_md5 = md5_file(train)
    assert train.read_text().splitlines()[0] == "date,open,high,low,close,volume"
    assert len(train.read_text().splitlines()) == 1 + 50

    data = build("v2", source, train, manifest)
    assert data["current_version"] == "v2"
    assert data["versions"]["v1"]["md5"] == v1_md5  # earlier version kept in manifest
    assert data["versions"]["v2"]["rows"] == 300
    assert data["versions"]["v2"]["md5"] == md5_file(train)
    assert data["source"]["symbols"] == 2 and data["source"]["rows_symbol"] == 300


def test_values_copied_verbatim_and_deterministic(tmp_path, source):
    train, manifest = tmp_path / "train.csv", tmp_path / "m.json"
    build("v2", source, train, manifest)
    first = train.read_bytes()
    assert b"2020-01-01,10.0,11.5,9.25,10.125,1000\n" in first  # original text, no reformat
    before = manifest.read_text()
    build("v2", source, train, manifest)
    assert train.read_bytes() == first and manifest.read_text() == before


def test_source_without_name_column_passes_through(tmp_path):
    src = tmp_path / "plain.csv"
    rows = "".join(f"2021-01-{d:02d},1,2,1,1.5,10\n" for d in range(1, 29))
    src.write_text("date,open,high,low,close,volume\n" + rows * 1)
    with pytest.raises(ValueError, match="need more than 250"):
        build("v1", src, tmp_path / "t.csv", tmp_path / "m.json")
    data = build("v2", src, tmp_path / "t.csv", tmp_path / "m.json")
    assert data["source"]["symbol_column"] is None and data["versions"]["v2"]["rows"] == 28
    assert json.loads((tmp_path / "m.json").read_text())["current_version"] == "v2"


def test_unknown_version_rejected(tmp_path, source):
    with pytest.raises(ValueError, match="unknown version"):
        build("v3", source, tmp_path / "t.csv", tmp_path / "m.json")

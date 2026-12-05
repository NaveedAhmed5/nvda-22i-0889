from __future__ import annotations

import json
from datetime import UTC, datetime

from nvda.data.history import (
    empty_history,
    load_history,
    merge_snapshot,
    save_history,
    save_raw_snapshot,
)
from nvda.data.loader import load_api_bars
from nvda.data.validation import validate_bars


def _report(bars):
    return validate_bars(load_api_bars(bars))


def _merge(history, bars):
    rep = _report(bars)
    return merge_snapshot(history, rep.valid_rows, rep.first_date)


def test_repair_replaces_value_and_older_history_kept(make_bar):
    first = _report([make_bar(d) for d in
                     ("2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06")]).valid_rows
    # next snapshot window starts later (older row falls outside) and repairs 03-05
    res = _merge(first, [
        make_bar("2025-03-04"),
        make_bar("2025-03-05", close=107.5),  # repaired value
        make_bar("2025-03-06"),
        make_bar("2025-03-07"),
    ])
    h = res.history.set_index("date")
    assert h.loc["2025-03-03", "close"] == 105.0  # older history outside window kept
    assert h.loc["2025-03-05", "close"] == 107.5  # repair wins
    assert res.replaced == ["2025-03-05"] and res.added == ["2025-03-07"]
    assert res.unchanged == 2 and res.kept_older == 1 and res.removed == []
    assert res.history["date"].is_monotonic_increasing and res.history["date"].is_unique


def test_malformed_row_in_new_snapshot_drops_old_value(make_bar):
    hist = _report([make_bar("2025-03-05"), make_bar("2025-03-06")]).valid_rows
    res = _merge(hist, [make_bar("2025-03-05"), {**make_bar("2025-03-06"), "close": None},
                        make_bar("2025-03-07")])
    assert res.history["date"].tolist() == ["2025-03-05", "2025-03-07"]
    assert res.removed == ["2025-03-06"]


def test_later_repair_after_malformed_release(make_bar):
    """Event N has a malformed bar (excluded); event N+1 repairs it -> it appears."""
    res1 = _merge(empty_history(), [make_bar("2025-03-05"),
                                    {**make_bar("2025-03-06"), "volume": -3}])
    assert res1.history["date"].tolist() == ["2025-03-05"]
    res2 = _merge(res1.history, [make_bar("2025-03-05"), make_bar("2025-03-06"),
                                 make_bar("2025-03-07")])
    assert res2.history["date"].tolist() == ["2025-03-05", "2025-03-06", "2025-03-07"]
    assert res2.added == ["2025-03-06", "2025-03-07"]


def test_malformed_first_row_still_counts_as_covered(make_bar):
    hist = _report([make_bar("2025-03-04"), make_bar("2025-03-05")]).valid_rows
    res = _merge(hist, [{**make_bar("2025-03-05"), "close": None}, make_bar("2025-03-06")])
    assert res.covered_from == "2025-03-05"
    assert res.history["date"].tolist() == ["2025-03-04", "2025-03-06"]


def test_snapshot_without_dates_changes_nothing(make_bar):
    hist = _report([make_bar("2025-03-05")]).valid_rows
    res = _merge(hist, [{**make_bar(None)}])
    assert res.history.equals(hist) and res.covered_from is None


def test_history_save_load_roundtrip(tmp_path, make_bar):
    hist = _report([make_bar("2025-03-05", 1.1, 1.3, 0.1, 0.3),
                    make_bar("2025-03-06", 12.4699, 12.635, 12.29, 12.51)]).valid_rows
    p = save_history(hist, tmp_path / "state" / "history.csv")
    back = load_history(p)
    assert back.equals(hist)
    assert load_history(tmp_path / "missing.csv").empty


def test_raw_snapshot_saved_byte_for_byte(tmp_path):
    body = (b'{"session_id":"demo-01","event_id":"evt-0007","as_of":"2025-03-06",'
            b'"bars":[{"date":"2025-03-06","open":120.0,"high":124.0,"low":119.0,'
            b'"close":null,"volume":-5}]}')
    p = save_raw_snapshot(body, tmp_path, event_id="evt-0007")
    assert p == tmp_path / "snapshots" / "evt-0007.json"
    assert p.read_bytes() == body
    json.loads(p.read_bytes())  # still the original JSON, malformed bar included


def test_raw_snapshot_never_overwritten(tmp_path):
    p1 = save_raw_snapshot(b'{"v":1}', tmp_path, event_id="evt-1")
    p_same = save_raw_snapshot(b'{"v":1}', tmp_path, event_id="evt-1")  # repeated poll
    p2 = save_raw_snapshot(b'{"v":2}', tmp_path, event_id="evt-1")  # changed content
    assert p_same == p1 and p2.name == "evt-1__2.json"
    assert p1.read_bytes() == b'{"v":1}' and p2.read_bytes() == b'{"v":2}'


def test_raw_snapshot_timestamp_name_and_safe_event_id(tmp_path):
    now = datetime(2026, 12, 5, 10, 0, 12, 345678, tzinfo=UTC)
    p = save_raw_snapshot('{"bars":[]}', tmp_path, now=now)
    assert p.name == "20261205T100012.345678Z.json"
    evil = save_raw_snapshot(b"{}", tmp_path, event_id="../../etc/passwd")
    assert evil.parent == tmp_path / "snapshots"
    assert ".." not in evil.name and "/" not in evil.name

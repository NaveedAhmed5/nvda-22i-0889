from __future__ import annotations

import math

import pytest

from nvda.data.loader import load_api_bars
from nvda.data.validation import validate_bars


def _validate(bars, **kw):
    return validate_bars(load_api_bars(bars), **kw)


def _reasons(report, date):
    return next(r["reasons"] for r in report.invalid_rows if r["date"] == date)


def test_clean_bars_all_valid_and_volume_int(make_bar):
    rep = _validate([make_bar("2025-03-05"), make_bar("2025-03-06")])
    assert rep.n_valid == 2 and rep.invalid_rows == []
    assert str(rep.valid_rows["volume"].dtype) == "int64"


@pytest.mark.parametrize(
    "override,reason",
    [
        ({"date": "2025-3-6"}, "date_invalid"),
        ({"date": "2025-02-30"}, "date_invalid"),
        ({"date": "06/03/2025"}, "date_invalid"),
        ({"date": "20250306"}, "date_invalid"),
        ({"date": None}, "date_invalid"),
        ({"close": None}, "close_not_finite"),
        ({"open": math.nan}, "open_not_finite"),
        ({"high": math.inf}, "high_not_finite"),
        ({"low": "90"}, "low_not_finite"),
        ({"open": 0.0, "low": 0.0}, "open_not_positive"),
        ({"low": -1.0}, "low_not_positive"),
        ({"high": 80.0}, "high_below_low"),
        ({"open": 120.0}, "open_outside_range"),
        ({"open": 85.0}, "open_outside_range"),
        ({"close": 111.0}, "close_outside_range"),
        ({"close": 89.0}, "close_outside_range"),
        ({"volume": -5}, "volume_negative"),
        ({"volume": 12.5}, "volume_not_integer"),
        ({"volume": None}, "volume_not_finite"),
        ({"volume": True}, "volume_not_finite"),
    ],
)
def test_each_rule_rejects_and_reports(make_bar, override, reason):
    bad = {**make_bar("2025-03-06"), **override}
    rep = _validate([make_bar("2025-03-05"), bad, make_bar("2025-03-07")])
    assert rep.n_valid == 2
    assert len(rep.invalid_rows) == 1
    assert reason in rep.invalid_rows[0]["reasons"]
    assert rep.invalid_rows[0]["index"] == 1


def test_zero_volume_and_boundary_prices_are_valid(make_bar):
    rows = [
        {**make_bar("2025-03-05"), "volume": 0},
        {**make_bar("2025-03-06"), "open": 90.0, "close": 110.0},  # open=low, close=high
        {**make_bar("2025-03-07"), "open": 5.0, "high": 5.0, "low": 5.0, "close": 5.0},
        {**make_bar("2025-03-10"), "volume": 2.5e8},  # integral float
    ]
    rep = _validate(rows)
    assert rep.n_valid == 4, rep.invalid_rows


def test_duplicate_dates_exclude_every_copy(make_bar):
    rep = _validate([
        make_bar("2025-03-05"),
        make_bar("2025-03-06", close=101.0),
        make_bar("2025-03-06", close=102.0),
        make_bar("2025-03-07"),
    ])
    assert rep.valid_rows["date"].tolist() == ["2025-03-05", "2025-03-07"]
    dup = [r for r in rep.invalid_rows if "date_duplicate" in r["reasons"]]
    assert [r["index"] for r in dup] == [1, 2]


def test_duplicate_with_one_malformed_copy_still_excludes_both(make_bar):
    rep = _validate([make_bar("2025-03-06"), {**make_bar("2025-03-06"), "close": None}])
    assert rep.n_valid == 0
    assert "date_duplicate" in rep.invalid_rows[0]["reasons"]


def test_out_of_order_flags_only_the_misplaced_row(make_bar):
    dates = ["2025-03-03", "2025-03-04", "2026-01-01", "2025-03-05", "2025-03-06"]
    rep = _validate([make_bar(d) for d in dates])
    assert rep.valid_rows["date"].tolist() == [d for d in dates if d != "2026-01-01"]
    assert _reasons(rep, "2026-01-01") == ["date_out_of_order"]


def test_valid_rows_strictly_ascending(make_bar):
    dates = ["2025-03-05", "2025-03-03", "2025-03-04", "2025-03-06"]
    rep = _validate([make_bar(d) for d in dates])
    out = rep.valid_rows["date"].tolist()
    assert out == sorted(set(out)) and len(out) == 3


def test_rows_after_as_of_rejected(make_bar):
    rep = _validate([make_bar("2025-03-05"), make_bar("2025-03-06")], as_of="2025-03-05")
    assert rep.valid_rows["date"].tolist() == ["2025-03-05"]
    assert _reasons(rep, "2025-03-06") == ["date_after_as_of"]


def test_multiple_reasons_collected_on_one_row(make_bar):
    rep = _validate([{**make_bar("2025-03-06"), "close": None, "volume": -1}])
    assert set(rep.invalid_rows[0]["reasons"]) == {"close_not_finite", "volume_negative"}


def test_input_frame_not_modified(make_bar):
    df = load_api_bars([make_bar("2025-03-06"), {**make_bar("2025-03-07"), "volume": 1.5}])
    before = df.copy()
    validate_bars(df)
    assert df.equals(before)


def test_report_dict_is_json_ready(make_bar):
    import json

    rep = _validate([make_bar("2025-03-05"), {**make_bar("bad"), "close": None}])
    d = json.loads(json.dumps(rep.to_dict(), allow_nan=False))
    assert d["n_valid"] == 1 and d["n_invalid"] == 1
    assert d["reason_counts"] == {"close_not_finite": 1, "date_invalid": 1}
    assert d["invalid_rows"][0]["date"] == "bad"
    assert d["first_date"] == d["last_date"] == "2025-03-05"


def test_empty_input():
    rep = _validate([])
    assert rep.n_valid == 0 and rep.first_date is None

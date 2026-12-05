from __future__ import annotations

import pandas as pd
import pytest

from nvda.data.labels import add_labels, labeled_rows
from nvda.data.loader import load_api_bars
from nvda.data.validation import validate_bars


def _valid(bars):
    return validate_bars(load_api_bars(bars)).valid_rows


def test_spec_example_up_down_and_last_row_unlabeled(make_bar):
    df = add_labels(_valid([
        make_bar("2025-03-06", 120, 124, 119, 123),
        make_bar("2025-03-07", 123, 126, 122, 125),
        make_bar("2025-03-10", 125, 126, 120, 121),
    ]))
    assert df["label"].tolist()[:2] == [1, 0]  # UP then DOWN
    assert df["label"].iloc[-1] is pd.NA  # last visible row has no label
    assert df["label_date"].tolist() == ["2025-03-07", "2025-03-10", None]


def test_ties_are_down(make_bar):
    df = add_labels(_valid([make_bar("2025-03-06", close=100.0),
                            make_bar("2025-03-07", close=100.0)]))
    assert df["label"].iloc[0] == 0


def test_uses_next_row_not_calendar_day(make_bar):
    # Friday -> Monday: label for Friday comes from Monday's close.
    df = add_labels(_valid([make_bar("2025-03-07", close=100.0),
                            make_bar("2025-03-10", close=101.0)]))
    assert df["label"].iloc[0] == 1 and df["label_date"].iloc[0] == "2025-03-10"


def test_invalid_row_skipped_label_uses_next_valid_close(make_bar):
    df = add_labels(_valid([
        make_bar("2025-03-05", close=100.0),
        {**make_bar("2025-03-06", close=200.0), "volume": -1},  # excluded
        make_bar("2025-03-07", close=99.0),
    ]))
    assert df["date"].tolist() == ["2025-03-05", "2025-03-07"]
    assert df["label"].iloc[0] == 0 and df["label_date"].iloc[0] == "2025-03-07"


def test_label_date_is_after_row_date_no_leakage(make_bar):
    dates = ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"]
    df = labeled_rows(_valid([make_bar(d, close=100 + i) for i, d in enumerate(dates)]))
    assert len(df) == 3
    assert (df["label_date"] > df["date"]).all()
    assert df["label_date"].max() == dates[-1]  # never beyond the visible data


def test_single_row_has_no_label(make_bar):
    assert labeled_rows(_valid([make_bar("2025-03-06")])).empty


def test_rejects_unvalidated_input(make_bar):
    df = load_api_bars([make_bar("2025-03-07"), make_bar("2025-03-06")])
    df["volume"] = df["volume"].astype("int64")
    with pytest.raises(ValueError, match="ascending"):
        add_labels(df)

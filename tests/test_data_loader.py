from __future__ import annotations

import math

import pytest

from nvda.data.loader import COLUMNS, LoaderError, load_api_bars, load_csv, to_bars
from nvda.data.validation import validate_bars

MULTI = (
    "date,open,high,low,close,volume,Name\n"
    "2013-02-08,15.07,15.12,14.63,14.75,8407500,AAL\n"
    "2013-02-08,12.37,12.4699,12.29,12.37,7677336,NVDA\n"
    "2013-02-11,12.47,12.635,12.35,12.51,10207599,NVDA\n"
)


def test_csv_filters_symbol_and_keeps_contract_columns(tmp_path):
    p = tmp_path / "multi.csv"
    p.write_text(MULTI)
    df = load_csv(p)
    assert list(df.columns) == list(COLUMNS)
    assert df["date"].tolist() == ["2013-02-08", "2013-02-11"]


def test_csv_values_are_not_altered(tmp_path):
    p = tmp_path / "multi.csv"
    p.write_text(MULTI)
    row = load_csv(p).iloc[0]
    assert row["high"] == 12.4699 and row["low"] == 12.29 and row["volume"] == 7677336
    assert isinstance(row["date"], str)


def test_csv_without_symbol_column(tmp_path):
    p = tmp_path / "plain.csv"
    p.write_text("date,open,high,low,close,volume\n2025-03-06,120,124,119,123,210000000\n")
    assert len(load_csv(p)) == 1


def test_csv_blank_or_text_fields_become_nan_not_errors(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("date,open,high,low,close,volume\n2025-03-06,120,124,119,,abc\n")
    row = load_csv(p).iloc[0]
    assert math.isnan(row["close"]) and math.isnan(row["volume"])


def test_csv_fractional_volume_is_preserved_for_validation(tmp_path):
    p = tmp_path / "frac.csv"
    p.write_text("date,open,high,low,close,volume\n2025-03-06,120,124,119,123,12.5\n")
    assert load_csv(p).iloc[0]["volume"] == 12.5


def test_csv_missing_column_or_symbol_raises(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("date,open,high,low,close\n2025-03-06,1,1,1,1\n")
    with pytest.raises(LoaderError, match="volume"):
        load_csv(p)
    with pytest.raises(LoaderError, match="no rows"):
        (tmp_path / "m.csv").write_text(MULTI)
        load_csv(tmp_path / "m.csv", symbol="ZZZZ")
    with pytest.raises(LoaderError, match="not found"):
        load_csv(tmp_path / "missing.csv")


def test_api_bars_strict_types(make_bar):
    bars = [
        make_bar("2025-03-05"),
        {**make_bar("2025-03-06"), "close": None, "volume": True},
        {**make_bar("2025-03-07"), "open": "100.0"},  # numeric string violates contract
        "not-a-dict",
        {**make_bar(20250310)},  # non-string date
    ]
    df = load_api_bars(bars)
    assert len(df) == 5
    assert math.isnan(df.loc[1, "close"]) and math.isnan(df.loc[1, "volume"])
    assert math.isnan(df.loc[2, "open"])
    assert df.loc[3, "date"] is None and math.isnan(df.loc[3, "close"])
    assert df.loc[4, "date"] is None
    assert df["date"].dtype == object


def test_api_bars_must_be_a_list():
    with pytest.raises(LoaderError):
        load_api_bars({"bars": []})


def test_to_bars_roundtrip_types(make_bar):
    bars = [make_bar("2025-03-05"), make_bar("2025-03-06")]
    out = to_bars(validate_bars(load_api_bars(bars)).valid_rows)
    assert out == bars
    assert isinstance(out[0]["volume"], int) and isinstance(out[0]["close"], float)

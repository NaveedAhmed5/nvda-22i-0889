"""Required ML cases: feature leakage, unlabeled final row, trained_through <= as_of,
valid probabilities, registry fallback on a corrupted artifact."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from nvda.data.loader import load_api_bars
from nvda.data.validation import validate_bars
from nvda.ml.baseline import baseline_prob, causal_baseline
from nvda.ml.features import FEATURES, build_features
from nvda.ml.registry import ModelUnavailable, Registry
from nvda.ml.train import prepare, train


def _bars(n=400, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    dates = pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    return [{"date": d, "open": float(c), "high": float(c * 1.01), "low": float(c * 0.99),
             "close": float(c), "volume": int(rng.integers(1e6, 5e6))}
            for d, c in zip(dates, close, strict=True)]


def _valid(bars):
    return validate_bars(load_api_bars(bars)).valid_rows


@pytest.fixture(scope="module")
def valid():
    return _valid(_bars())


def test_features_do_not_use_future_rows():
    bars = _bars(120)
    base = build_features(_valid(bars)).set_index("date")
    t = 80
    changed = [dict(b) for b in bars]
    for b in changed[t + 1:]:  # wildly alter every row after t
        b.update(close=b["close"] * 3, high=b["high"] * 3, low=b["low"] * 3,
                 open=b["open"] * 3, volume=b["volume"] * 7)
    alt = build_features(_valid(changed)).set_index("date")
    upto = [d for d in base.index if d <= bars[t]["date"]]
    pd.testing.assert_frame_equal(base.loc[upto], alt.loc[upto])
    assert set(FEATURES) <= set(base.columns) and not base.isna().any().any()


def test_final_row_never_labeled_and_trained_through_le_as_of(valid):
    table, trained_through = prepare(valid, str(valid["date"].iloc[-1]))
    last = str(valid["date"].iloc[-1])
    assert last not in set(table["date"])  # last visible row has no label
    assert trained_through == last <= last
    as_of = str(valid["date"].iloc[300])  # earlier cutoff: no label beyond it
    table2, tt2 = prepare(valid[valid["date"] <= as_of], as_of)
    assert tt2 <= as_of and (table2["label_date"] <= as_of).all()
    assert as_of not in set(table2["date"])


def test_baseline_rule():
    assert baseline_prob([1] * 100 + [0] * 60) == 0.05  # only last 60 count, clipped
    assert baseline_prob([1, 0, 1, 1]) == 0.75
    assert baseline_prob([]) == 0.5
    cb = causal_baseline(pd.Series([1, 1, 0, 0]))
    assert cb.tolist() == [0.5, 0.95, 0.95, pytest.approx(2 / 3)]  # uses rows < t only


def test_train_end_to_end_probabilities_valid(tmp_path, valid):
    entry = train(valid, tmp_path, use_mlflow=False)
    assert entry["version"] == "nvda-v1" and entry["trained_through"] <= entry["as_of"]
    loaded = Registry(tmp_path).load()
    assert loaded.version == "nvda-v1" and not loaded.fell_back
    feats = build_features(valid)
    p = loaded.model.predict_proba(feats, 0.5)
    assert np.all(np.isfinite(p)) and p.min() >= 0.0 and p.max() <= 1.0
    assert p.min() >= 0.02 and p.max() <= 0.98
    m = entry["metrics"]
    assert {"cv_brier", "cv_log_loss", "cv_accuracy", "cv_balanced_accuracy",
            "cv_brier_skill"} <= m.keys()
    assert len(entry["folds"]) == 3
    assert json.loads((tmp_path / "current.json").read_text())["version"] == "nvda-v1"


def test_registry_falls_back_on_corrupted_or_missing_artifact(tmp_path, valid):
    train(valid, tmp_path, use_mlflow=False)
    train(valid, tmp_path, use_mlflow=False)
    reg = Registry(tmp_path)
    assert reg.current_version() == "nvda-v2" and reg.load().version == "nvda-v2"

    (tmp_path / "nvda-v2.joblib").write_bytes(b"corrupted")
    loaded = reg.load()
    assert loaded.version == "nvda-v1" and loaded.fell_back
    assert any("sha256 mismatch" in e for e in loaded.errors)

    (tmp_path / "nvda-v2.joblib").unlink()
    assert reg.load().version == "nvda-v1"

    (tmp_path / "nvda-v1.joblib").write_bytes(b"x")
    with pytest.raises(ModelUnavailable):
        reg.load()

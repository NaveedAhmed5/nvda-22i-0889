"""Required lifecycle cases: volatility drift detected, malformed rows alone are not drift,
good candidate promoted and served, bad candidate rejected (incumbent serves), training
exception -> FAILED, insufficient data -> BLOCKED then automatic resume."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nvda.data.loader import load_api_bars
from nvda.data.validation import validate_bars
from nvda.ml.drift import performance_drift
from nvda.ml.lifecycle import Lifecycle, ServingModel
from nvda.ml.registry import Registry
from nvda.ml.train import train


def _bars(n, vol=0.01, shift_last=0, shift_vol=0.04, ar=0.0, seed=0):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for i in range(1, n):
        sd = shift_vol if i >= n - shift_last else vol
        r[i] = ar * r[i - 1] + rng.normal(0, sd)
    close = 100 * np.exp(np.cumsum(r))
    dates = pd.bdate_range("2019-01-01", periods=n).strftime("%Y-%m-%d")
    return [{"date": d, "open": float(c), "high": float(c * 1.002), "low": float(c * 0.998),
             "close": float(c), "volume": int(rng.integers(2e6, 3e6))}
            for d, c in zip(dates, close, strict=True)]


def _valid(bars):
    return validate_bars(load_api_bars(bars)).valid_rows


def _setup(tmp_path, incumbent_bars, **kw):
    valid = _valid(incumbent_bars)
    train(valid, tmp_path / "models", use_mlflow=False)
    reg = Registry(tmp_path / "models")
    serving = ServingModel(reg)
    serving.reload()
    return Lifecycle(reg, serving, tmp_path / "state" / "lifecycle.json", **kw), serving


def _by(records, action):
    return [r for r in records if r["action"] == action]


def test_volatility_shift_triggers_drift_and_retrain_request(tmp_path):
    bars = _bars(430, shift_last=30)
    life, _ = _setup(tmp_path, bars[:400])
    rec = life.check_drift(_valid(bars), [])
    d = rec["details"]["data"]
    assert rec["outcome"] == "DETECTED" and rec["details"]["actionable"]
    assert "abs_return" in d["flagged"] and d["psi"]["abs_return"] > d["threshold"]
    assert d["window"]["recent_n"] == 30
    # persisting drift inside the cooldown is not a new actionable alert
    assert not life.check_drift(_valid(bars), [])["details"]["actionable"]


def test_malformed_rows_alone_are_not_drift(tmp_path):
    bars = _bars(430)
    life, _ = _setup(tmp_path, bars[:400])
    bad = [dict(b) for b in bars]
    for i in range(405, 430, 3):  # malformed observations in the recent window
        bad[i] = {**bad[i], "close": None} if i % 2 else {**bad[i], "volume": -1}
    bad.insert(420, dict(bad[419]))  # duplicate date
    report = validate_bars(load_api_bars(bad))
    assert report.n_invalid > 0
    rec = life.check_drift(report.valid_rows, [])
    assert rec["details"]["detected"] is False, rec["details"]["data"]["psi"]
    assert rec["outcome"] == "OK"  # data check ran; performance merely insufficient


def test_good_candidate_is_promoted_and_served(tmp_path):
    bars = _bars(700, ar=-0.35, seed=3)  # real, learnable signal
    life, serving = _setup(tmp_path, bars[:330])
    old = serving.current
    recs = life.request_retrain(_valid(bars), bars[-1]["date"], {"reason": "test"}, "data-vX")
    gate = _by(recs, "QUALITY_CHECK")[0]
    assert gate["outcome"] == "PASS", gate["details"]["criteria"]
    promo = _by(recs, "PROMOTE")[0]["details"]
    assert promo["old_version"] == old.version == "nvda-v1"
    assert promo["new_version"] == "nvda-v2" == serving.current.version  # hot-reloaded
    assert promo["serving_confirmed"] and promo["new_sha256"] == serving.current.sha256
    assert Registry(tmp_path / "models").load().version == "nvda-v2"
    assert promo["trained_through"] <= bars[-1]["date"]


class Constant09:
    reference_drift = None

    def predict_proba(self, X, p_base):
        return np.full(len(X), 0.9)


def test_bad_candidate_rejected_incumbent_keeps_serving(tmp_path):
    bars = _bars(500)
    life, serving = _setup(tmp_path, bars, fit_fn=lambda X, y, pb: Constant09())
    recs = life.request_retrain(_valid(bars), bars[-1]["date"], {"reason": "test"})
    assert _by(recs, "QUALITY_CHECK")[0]["outcome"] == "FAIL"
    rej = _by(recs, "REJECT")[0]["details"]
    assert "brier_vs_baseline" in rej["failed_criteria"]
    assert rej["serving_version"] == "nvda-v1" == serving.current.version
    assert rej["candidate_sha256"] and not _by(recs, "PROMOTE")
    assert Registry(tmp_path / "models").current_version() == "nvda-v1"


def test_training_exception_gives_failed(tmp_path):
    bars = _bars(500)

    def boom(X, y, pb):
        raise RuntimeError("solver exploded")

    life, serving = _setup(tmp_path, bars, fit_fn=boom)
    recs = life.request_retrain(_valid(bars), bars[-1]["date"], {"reason": "test"})
    train_rec = _by(recs, "TRAIN")[0]
    assert train_rec["outcome"] == "FAILED" and "solver exploded" in train_rec["details"]["error"]
    assert serving.current.version == "nvda-v1" and not _by(recs, "QUALITY_CHECK")


def test_insufficient_data_blocked_then_resumes_automatically(tmp_path):
    bars = _bars(600)
    life, serving = _setup(tmp_path, bars[:400])
    small = _valid(bars[:200])
    recs = life.request_retrain(small, bars[199]["date"], {"reason": "drift", "event_id": "e1"})
    blocked = _by(recs, "TRAIN")[0]
    assert blocked["outcome"] == "BLOCKED"
    assert blocked["details"]["labeled_rows"] < blocked["details"]["min_required"]
    assert life.state["pending_retrain"]["event_id"] == "e1"

    # later event with enough data: retried without any new drift alert
    life2 = Lifecycle(life.registry, serving, life.state_path)  # survives restart
    recs2 = life2.on_event(_valid(bars), bars[-1]["date"], [], event_id="e9")
    retrain = _by(recs2, "RETRAIN_REQUESTED")
    assert retrain and retrain[0]["details"]["trigger"]["event_id"] == "e1"
    assert _by(recs2, "TRAIN")[0]["outcome"] == "OK"
    assert life2.state["pending_retrain"] is None


@pytest.mark.parametrize("p,detected", [(0.5, False), (0.95, True)])
def test_performance_drift_on_matured_only(p, detected):
    matured = [{"p": p, "p_base": 0.5, "y": i % 2} for i in range(20)]
    matured += [{"p": 0.99, "p_base": 0.5, "y": None}] * 5  # unmatured: ignored
    rec = performance_drift(matured)
    assert rec["n"] == 20 and rec["detected"] is detected
    assert performance_drift(matured[:10])["result"] == "insufficient"

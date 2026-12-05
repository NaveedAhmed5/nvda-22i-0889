"""The decision policy must be frozen code, not runtime-configurable."""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import json
import math

import pytest

import nvda.policy as policy


def test_policy_module_never_reads_environment():
    tree = ast.parse(inspect.getsource(policy))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            names = [a.name for a in node.names]
            module = getattr(node, "module", None)
            assert "os" not in names and module != "os", "policy.py must not import os"
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"environ", "getenv"}
        if isinstance(node, ast.Name):
            assert node.id not in {"environ", "getenv"}


def test_env_vars_cannot_override_policy(monkeypatch):
    before = policy.policy_snapshot()
    monkeypatch.setenv("DRIFT_THRESHOLD", "999")
    monkeypatch.setenv("QUALITY_GATE_MAX_BRIER_DELTA_VS_BASELINE", "1")
    monkeypatch.setenv("RETRAIN_COOLDOWN_EVENTS", "0")
    reloaded = importlib.reload(policy)
    assert reloaded.policy_snapshot() == before


@pytest.mark.parametrize(
    "obj",
    [policy.DATA_DRIFT, policy.PERFORMANCE_DRIFT, policy.RETRAIN, policy.QUALITY_GATE,
     policy.SERVING],
)
def test_policy_objects_are_immutable(obj):
    field = dataclasses.fields(obj)[0].name
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, field, None)


def test_policy_values_are_internally_consistent():
    d = policy.DATA_DRIFT
    assert 0 < d.min_recent_samples <= d.recent_window < d.reference_window
    assert 0 < d.min_reference_samples <= d.reference_window
    assert 0 < d.per_feature_pvalue < d.family_pvalue < 1
    assert 0 < d.min_ks_statistic < 1

    p = policy.PERFORMANCE_DRIFT
    assert 0 < p.min_matured_samples <= p.window
    lo, hi = p.baseline_clip
    assert 0 <= lo < 0.5 < hi <= 1

    r = policy.RETRAIN
    assert r.cooldown_events >= 1
    assert 0 < r.min_train_samples <= r.max_train_samples <= 1500

    q = policy.QUALITY_GATE
    assert 0 < q.min_holdout_samples <= q.holdout_size < r.min_train_samples
    assert q.max_brier_delta_vs_baseline >= 0 and q.max_brier_delta_vs_incumbent >= 0

    s = policy.SERVING
    clo, chi = s.probability_clip
    assert 0 <= clo < 0.5 < chi <= 1
    assert s.submit_deadline_margin_seconds > 0


def test_policy_snapshot_is_json_serializable_and_finite():
    snap = policy.policy_snapshot()
    text = json.dumps(snap, allow_nan=False)
    assert "policy_version" in snap
    assert all(
        math.isfinite(v) for v in _numbers(json.loads(text))
    )


def _numbers(obj):
    if isinstance(obj, bool):
        return
    if isinstance(obj, int | float):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _numbers(v)

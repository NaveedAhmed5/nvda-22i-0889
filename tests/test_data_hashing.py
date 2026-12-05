from __future__ import annotations

import hashlib
import math

from nvda.data.hashing import canonical_json, canonical_sha256, sha256_file

# SPEC example bars, deliberately given out of order and with unsorted keys.
SPEC_BARS = [
    {"volume": 210000000, "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0,
     "date": "2025-03-06"},
    {"date": "2025-03-05", "open": 119.0, "high": 122.0, "low": 118.0, "close": 120.0,
     "volume": 200000000},
]
# Written out by hand, hashed with `printf '%s' '<string>' | sha256sum` (not Python json).
SPEC_CANONICAL = (
    '[{"close":120.0,"date":"2025-03-05","high":122.0,"low":118.0,"open":119.0,'
    '"volume":200000000},{"close":123.0,"date":"2025-03-06","high":124.0,"low":119.0,'
    '"open":120.0,"volume":210000000}]'
)
SPEC_SHA256 = "3b72051ec01f078b09feb091a177ace0b303413b058da5d5fb0c6c022e613845"


def test_canonical_hash_equals_hand_computed_value():
    assert canonical_json(SPEC_BARS) == SPEC_CANONICAL
    assert canonical_sha256(SPEC_BARS) == SPEC_SHA256
    assert hashlib.sha256(SPEC_CANONICAL.encode()).hexdigest() == SPEC_SHA256


def test_hash_is_lowercase_hex_and_does_not_mutate_input():
    snapshot = [dict(b) for b in SPEC_BARS]
    h = canonical_sha256(snapshot)
    assert h == h.lower() and len(h) == 64
    assert snapshot == SPEC_BARS  # original order kept


def test_stable_sort_for_duplicate_dates():
    bars = [{"date": "2025-03-06", "v": 2}, {"date": "2025-03-06", "v": 1}]
    # sha256sum of the hand-written string keeping received order of the duplicates
    assert canonical_sha256(bars) == (
        "f1d7c20636184f5bd0f854180b06c1de4fa5cbb835cf1c0bdf682847a7912cf0"
    )
    assert canonical_sha256(list(reversed(bars))) != canonical_sha256(bars)


def test_non_ascii_is_kept_as_utf8():
    assert canonical_json([{"date": "2025-03-06", "note": "é"}]) == (
        '[{"date":"2025-03-06","note":"é"}]'
    )
    assert canonical_sha256([{"date": "2025-03-06", "note": "é"}]) == (
        "8a45312cf6aef20cbe0f24f22f0e5ccfde3b61516e96a167bfe70f260d64b8b7"
    )


def test_unserializable_snapshot_returns_none():
    assert canonical_sha256([{"date": "2025-03-06", "close": math.nan}]) is None
    assert canonical_sha256([{"date": "2025-03-06", "close": math.inf}]) is None
    assert canonical_sha256([{"date": None}, {"date": "2025-03-06"}]) is None
    assert canonical_sha256([{"close": 1.0}]) is None  # missing date key
    assert canonical_sha256(["not-a-bar", "x"]) is None


def test_empty_snapshot_hashes_empty_array():
    assert canonical_sha256([]) == hashlib.sha256(b"[]").hexdigest()


def test_sha256_file(tmp_path):
    p = tmp_path / "model.joblib"
    p.write_bytes(b"\x00model-bytes\xff" * 100_000)
    assert sha256_file(p) == hashlib.sha256(p.read_bytes()).hexdigest()

from __future__ import annotations

import pytest


def bar(date, open_=100.0, high=110.0, low=90.0, close=105.0, volume=1_000_000):
    return {"date": date, "open": open_, "high": high, "low": low, "close": close,
            "volume": volume}


@pytest.fixture
def make_bar():
    return bar

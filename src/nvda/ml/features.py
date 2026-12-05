"""Past-only features. Every value at row t is computed from rows <= t only.

All features are scale-free (returns, ratios, z-scores), so a different price level or
adjustment basis between the dev CSV and replay bars does not shift them.
Input: validated bars (ascending, unique dates). Rows inside the warm-up (any NaN, e.g.
the first 20 rows) are dropped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RET_LAGS = (1, 2, 3, 4, 5)
WINDOWS = (5, 10, 20)

FEATURES: tuple[str, ...] = (
    *(f"ret_lag{k}" for k in RET_LAGS),
    *(f"ret_mean_{w}" for w in WINDOWS),
    *(f"ret_vol_{w}" for w in WINDOWS),
    "hl_range",
    "logvol_z20",
    "close_ma10",
    "close_ma20",
)


def build_features(valid: pd.DataFrame) -> pd.DataFrame:
    """Return ``date`` + FEATURES for rows after warm-up (trailing windows only)."""
    close = valid["close"].astype("float64")
    r = np.log(close).diff()  # log return of session t vs t-1
    f = pd.DataFrame({"date": valid["date"].astype(str).to_numpy()}, index=valid.index)
    for k in RET_LAGS:
        f[f"ret_lag{k}"] = r.shift(k - 1)  # lag1 = today's return, lag5 = 4 sessions ago
    for w in WINDOWS:
        f[f"ret_mean_{w}"] = r.rolling(w).mean()
        f[f"ret_vol_{w}"] = r.rolling(w).std()
    f["hl_range"] = (valid["high"] - valid["low"]) / close
    logvol = np.log1p(valid["volume"].astype("float64"))  # zero volume allowed
    sd = logvol.rolling(20).std().replace(0.0, np.nan)
    f["logvol_z20"] = (logvol - logvol.rolling(20).mean()) / sd
    f["close_ma10"] = close / close.rolling(10).mean() - 1.0
    f["close_ma20"] = close / close.rolling(20).mean() - 1.0
    f = f.replace([np.inf, -np.inf], np.nan).dropna()
    return f.reset_index(drop=True)

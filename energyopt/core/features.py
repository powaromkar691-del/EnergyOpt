"""Calendar and lag feature engineering for demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 24, 48, 168)
ROLLING_WINDOWS = (3, 24, 168)


def build_features(frame: pd.DataFrame, target: str = "consumption_kwh") -> pd.DataFrame:
    """Return ``frame`` with calendar, lag and rolling features appended."""
    out = frame.copy()
    ts = pd.to_datetime(out["timestamp"])
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.dayofweek
    out["day"] = ts.dt.day
    out["month"] = ts.dt.month
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)

    for lag in LAGS:
        out[f"lag_{lag}"] = out[target].shift(lag)
    for window in ROLLING_WINDOWS:
        rolled = out[target].shift(1).rolling(window, min_periods=1)
        out[f"roll_mean_{window}"] = rolled.mean()
        out[f"roll_std_{window}"] = rolled.std().fillna(0.0)
    return out


def feature_columns(frame: pd.DataFrame, target: str = "consumption_kwh") -> list[str]:
    exclude = {"timestamp", target, "flexible_kwh"}
    return [c for c in frame.columns if c not in exclude]

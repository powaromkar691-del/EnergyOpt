"""LightGBM demand forecasting with a seasonal-naive fallback."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from energyopt.core.features import build_features, feature_columns

MIN_TRAINING_ROWS = 24 * 14


@dataclass
class ForecastResult:
    frame: pd.DataFrame
    model_name: str
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return {
            "model": self.model_name,
            "metrics": {k: round(v, 3) for k, v in self.metrics.items()},
            "points": [
                {
                    "timestamp": ts.isoformat(),
                    "forecast_kwh": round(float(v), 3),
                }
                for ts, v in zip(
                    self.frame["timestamp"], self.frame["forecast_kwh"], strict=True
                )
            ],
        }


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    denom = np.where(np.abs(actual) < 1e-6, np.nan, np.abs(actual))
    mape = float(np.nanmean(np.abs(error) / denom) * 100.0)
    return {"mae": mae, "rmse": rmse, "mape": mape}


def _seasonal_naive(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    series = frame["consumption_kwh"].to_numpy(dtype=float)
    period = 168 if len(series) >= 168 else (24 if len(series) >= 24 else len(series))
    tail = series[-period:]
    values = np.array([tail[i % period] for i in range(horizon)], dtype=float)
    return pd.DataFrame(
        {"timestamp": _future_index(frame, horizon), "forecast_kwh": values}
    )


def _future_index(frame: pd.DataFrame, horizon: int) -> pd.DatetimeIndex:
    last = pd.to_datetime(frame["timestamp"].iloc[-1])
    return pd.date_range(last + pd.Timedelta(hours=1), periods=horizon, freq="h")


def _train_model(train: pd.DataFrame, columns: list[str]) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=10,
        subsample=0.9,
        colsample_bytree=0.9,
        verbose=-1,
    )
    model.fit(train[columns], train["consumption_kwh"])
    return model


def forecast_demand(frame: pd.DataFrame, horizon: int = 24) -> ForecastResult:
    """Forecast the next ``horizon`` hours of consumption.

    Uses LightGBM with recursive multi-step prediction when enough history is
    available, otherwise falls back to a seasonal-naive baseline.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    if len(frame) < MIN_TRAINING_ROWS:
        naive = _seasonal_naive(frame, horizon)
        return ForecastResult(naive, "seasonal-naive", {})

    featured = build_features(frame).dropna().reset_index(drop=True)
    columns = feature_columns(featured)

    holdout = min(horizon, max(24, len(featured) // 5))
    train = featured.iloc[:-holdout]
    valid = featured.iloc[-holdout:]
    validation_model = _train_model(train, columns)
    metrics = _metrics(
        valid["consumption_kwh"].to_numpy(),
        validation_model.predict(valid[columns]),
    )

    model = _train_model(featured, columns)
    history = frame[["timestamp", "consumption_kwh", "flexible_kwh"]].copy()
    future_index = _future_index(frame, horizon)
    predictions: list[float] = []
    for ts in future_index:
        history = pd.concat(
            [
                history,
                pd.DataFrame(
                    [{"timestamp": ts, "consumption_kwh": np.nan, "flexible_kwh": 0.0}]
                ),
            ],
            ignore_index=True,
        )
        row = build_features(history).iloc[[-1]]
        value = float(model.predict(row[columns])[0])
        value = max(value, 0.0)
        predictions.append(value)
        history.loc[history.index[-1], "consumption_kwh"] = value

    out = pd.DataFrame({"timestamp": future_index, "forecast_kwh": predictions})
    return ForecastResult(out, "lightgbm", metrics)

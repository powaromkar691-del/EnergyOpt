"""Anomaly detection over hourly consumption: Z-score, IQR and rolling deviation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ROLLING_WINDOW = 24 * 7


@dataclass
class Anomaly:
    timestamp: pd.Timestamp
    consumption_kwh: float
    expected_kwh: float
    method: str
    severity: str
    score: float
    explanation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "consumption_kwh": round(self.consumption_kwh, 3),
            "expected_kwh": round(self.expected_kwh, 3),
            "method": self.method,
            "severity": self.severity,
            "score": round(self.score, 3),
            "explanation": self.explanation,
        }


def _severity(score: float) -> str:
    if score >= 5.0:
        return "high"
    if score >= 3.5:
        return "medium"
    return "low"


def detect_anomalies(
    frame: pd.DataFrame,
    z_threshold: float = 3.0,
    iqr_multiplier: float = 1.5,
) -> list[Anomaly]:
    """Flag abnormal hours by comparing each reading against its hour-of-day peers.

    Three complementary signals are used: a per-hour-of-day Z-score, a global
    IQR fence, and a deviation from a trailing weekly rolling mean. A reading is
    reported once, attributed to the method with the strongest evidence.
    """
    if frame.empty:
        return []

    working = frame[["timestamp", "consumption_kwh"]].copy()
    working["hour"] = pd.to_datetime(working["timestamp"]).dt.hour

    grouped = working.groupby("hour")["consumption_kwh"]
    hour_mean = grouped.transform("mean")
    hour_std = grouped.transform("std").replace(0.0, np.nan)
    working["z_score"] = ((working["consumption_kwh"] - hour_mean) / hour_std).abs()
    working["hour_mean"] = hour_mean

    q1 = working["consumption_kwh"].quantile(0.25)
    q3 = working["consumption_kwh"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - iqr_multiplier * iqr
    upper = q3 + iqr_multiplier * iqr

    rolling = (
        working["consumption_kwh"].rolling(ROLLING_WINDOW, min_periods=12).mean()
    )
    rolling_std = (
        working["consumption_kwh"].rolling(ROLLING_WINDOW, min_periods=12).std()
    )
    working["rolling_mean"] = rolling
    working["rolling_score"] = (
        (working["consumption_kwh"] - rolling).abs() / rolling_std.replace(0.0, np.nan)
    )

    anomalies: list[Anomaly] = []
    for _, row in working.iterrows():
        value = float(row["consumption_kwh"])
        candidates: list[tuple[float, str, float, str]] = []

        z = float(row["z_score"]) if pd.notna(row["z_score"]) else 0.0
        if z >= z_threshold:
            candidates.append(
                (
                    z,
                    "z-score",
                    float(row["hour_mean"]),
                    f"{value:.1f} kWh is {z:.1f} standard deviations from the "
                    f"{int(row['hour']):02d}:00 average of {row['hour_mean']:.1f} kWh.",
                )
            )

        if iqr > 0 and (value < lower or value > upper):
            fence = upper if value > upper else lower
            score = abs(value - fence) / iqr
            direction = "above" if value > upper else "below"
            candidates.append(
                (
                    3.0 + score,
                    "iqr",
                    float((q1 + q3) / 2),
                    f"{value:.1f} kWh falls {direction} the IQR fence of "
                    f"{fence:.1f} kWh.",
                )
            )

        rolling_score = (
            float(row["rolling_score"]) if pd.notna(row["rolling_score"]) else 0.0
        )
        if rolling_score >= z_threshold:
            candidates.append(
                (
                    rolling_score,
                    "rolling",
                    float(row["rolling_mean"]),
                    f"{value:.1f} kWh deviates {rolling_score:.1f} sigma from the "
                    f"trailing 7-day mean of {row['rolling_mean']:.1f} kWh.",
                )
            )

        if not candidates:
            continue
        score, method, expected, explanation = max(candidates, key=lambda c: c[0])
        anomalies.append(
            Anomaly(
                timestamp=pd.Timestamp(row["timestamp"]),
                consumption_kwh=value,
                expected_kwh=expected,
                method=method,
                severity=_severity(score),
                score=score,
                explanation=explanation,
            )
        )

    anomalies.sort(key=lambda a: a.score, reverse=True)
    return anomalies

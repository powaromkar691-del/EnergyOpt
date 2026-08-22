"""Synthetic campus consumption data used for demos and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

HOURLY_SHAPE = np.array(
    [
        0.35, 0.32, 0.30, 0.30, 0.32, 0.40, 0.55, 0.72,
        0.88, 1.00, 1.05, 1.08, 0.95, 0.98, 1.02, 1.00,
        0.92, 0.85, 0.95, 0.90, 0.75, 0.58, 0.45, 0.38,
    ]
)
FLEXIBLE_SHARE = np.array(
    [
        0.10, 0.10, 0.10, 0.10, 0.10, 0.15, 0.20, 0.25,
        0.30, 0.32, 0.35, 0.35, 0.30, 0.32, 0.32, 0.30,
        0.28, 0.30, 0.35, 0.35, 0.25, 0.18, 0.12, 0.10,
    ]
)


def generate_campus_data(
    days: int = 90,
    start: str = "2025-01-01",
    peak_kw: float = 900.0,
    seed: int = 7,
) -> pd.DataFrame:
    """Hourly consumption for a college campus with weekday/weekend seasonality.

    Injects a handful of equipment-fault style spikes so anomaly detection has
    something realistic to find.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range(start, periods=days * 24, freq="h")
    hours = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()

    base = HOURLY_SHAPE[hours] * peak_kw
    weekend = np.where(dow >= 5, 0.55, 1.0)
    seasonal = 1.0 + 0.12 * np.sin(2 * np.pi * np.arange(len(index)) / (24 * 30))
    noise = rng.normal(1.0, 0.05, len(index))
    consumption = base * weekend * seasonal * noise

    spike_positions = rng.choice(len(index), size=max(days // 12, 3), replace=False)
    consumption[spike_positions] *= rng.uniform(1.8, 2.6, len(spike_positions))

    flexible = consumption * FLEXIBLE_SHARE[hours] * weekend
    return pd.DataFrame(
        {
            "timestamp": index,
            "consumption_kwh": np.round(np.clip(consumption, 0.0, None), 3),
            "flexible_kwh": np.round(np.clip(flexible, 0.0, None), 3),
        }
    )


def write_sample_csv(path: str, **kwargs: object) -> str:
    frame = generate_campus_data(**kwargs)  # type: ignore[arg-type]
    frame.to_csv(path, index=False)
    return path

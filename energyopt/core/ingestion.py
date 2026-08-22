"""CSV ingestion and validation for hourly consumption data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import IO

import pandas as pd

TIMESTAMP_ALIASES = ("timestamp", "time", "datetime", "date_time", "reading_time")
CONSUMPTION_ALIASES = (
    "consumption_kwh",
    "kwh",
    "energy_kwh",
    "consumption",
    "usage_kwh",
)
FLEXIBLE_ALIASES = ("flexible_kwh", "shiftable_kwh", "flexible_load_kwh")


class IngestionError(ValueError):
    """Raised when an uploaded file cannot be turned into a usable series."""


@dataclass
class IngestionResult:
    frame: pd.DataFrame
    warnings: list[str] = field(default_factory=list)

    @property
    def rows(self) -> int:
        return len(self.frame)

    @property
    def start(self) -> pd.Timestamp:
        return self.frame["timestamp"].iloc[0]

    @property
    def end(self) -> pd.Timestamp:
        return self.frame["timestamp"].iloc[-1]


def _resolve_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    normalized = {c.strip().lower().replace(" ", "_"): c for c in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def load_csv(source: str | IO[bytes] | IO[str]) -> IngestionResult:
    """Read a consumption CSV and return a normalized hourly frame.

    The returned frame has columns ``timestamp``, ``consumption_kwh`` and
    ``flexible_kwh``, sorted by time, gap-filled to a continuous hourly index.
    """
    try:
        raw = pd.read_csv(source)
    except Exception as exc:  # pragma: no cover - pandas raises many types
        raise IngestionError(f"Could not parse CSV: {exc}") from exc

    if raw.empty:
        raise IngestionError("The uploaded file contains no rows.")

    columns = list(raw.columns)
    ts_col = _resolve_column(columns, TIMESTAMP_ALIASES)
    kwh_col = _resolve_column(columns, CONSUMPTION_ALIASES)
    if ts_col is None:
        raise IngestionError(
            "Missing a timestamp column. Expected one of: "
            + ", ".join(TIMESTAMP_ALIASES)
        )
    if kwh_col is None:
        raise IngestionError(
            "Missing a consumption column. Expected one of: "
            + ", ".join(CONSUMPTION_ALIASES)
        )

    warnings: list[str] = []
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(raw[ts_col], errors="coerce"),
            "consumption_kwh": pd.to_numeric(raw[kwh_col], errors="coerce"),
        }
    )

    flex_col = _resolve_column(columns, FLEXIBLE_ALIASES)
    if flex_col is not None:
        frame["flexible_kwh"] = pd.to_numeric(raw[flex_col], errors="coerce").fillna(0.0)

    bad_timestamps = int(frame["timestamp"].isna().sum())
    if bad_timestamps:
        warnings.append(f"Dropped {bad_timestamps} rows with unreadable timestamps.")
        frame = frame.dropna(subset=["timestamp"])

    negative = int((frame["consumption_kwh"] < 0).sum())
    if negative:
        warnings.append(f"Clipped {negative} negative consumption values to zero.")
        frame.loc[frame["consumption_kwh"] < 0, "consumption_kwh"] = 0.0

    if frame.empty:
        raise IngestionError("No rows left after dropping invalid timestamps.")

    duplicates = int(frame["timestamp"].duplicated().sum())
    if duplicates:
        warnings.append(f"Averaged {duplicates} duplicate timestamps.")
        frame = frame.groupby("timestamp", as_index=False).mean(numeric_only=True)

    frame = frame.sort_values("timestamp").set_index("timestamp")
    frame = frame.resample("h").mean(numeric_only=True)

    missing = int(frame["consumption_kwh"].isna().sum())
    if missing:
        warnings.append(f"Interpolated {missing} missing hourly readings.")
        frame["consumption_kwh"] = frame["consumption_kwh"].interpolate(
            limit_direction="both"
        )

    if "flexible_kwh" not in frame.columns:
        frame["flexible_kwh"] = frame["consumption_kwh"] * 0.25
        warnings.append(
            "No flexible-load column found; assumed 25% of each hour is shiftable."
        )
    else:
        frame["flexible_kwh"] = frame["flexible_kwh"].fillna(0.0).clip(lower=0.0)
        frame["flexible_kwh"] = frame[["flexible_kwh", "consumption_kwh"]].min(axis=1)

    frame = frame.reset_index()
    if len(frame) < 24:
        warnings.append(
            "Fewer than 24 hours of data: forecasts and optimization will be coarse."
        )
    return IngestionResult(frame=frame, warnings=warnings)

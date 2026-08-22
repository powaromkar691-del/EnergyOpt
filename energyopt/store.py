"""In-memory dataset store for uploaded consumption data."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd


@dataclass
class Dataset:
    id: str
    name: str
    frame: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    uploaded_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def summary(self) -> dict[str, object]:
        timestamps = pd.to_datetime(self.frame["timestamp"])
        return {
            "id": self.id,
            "name": self.name,
            "rows": int(len(self.frame)),
            "start": timestamps.iloc[0].isoformat(),
            "end": timestamps.iloc[-1].isoformat(),
            "uploaded_at": self.uploaded_at.isoformat(),
            "warnings": self.warnings,
        }


class DatasetStore:
    """Thread-safe, process-local dataset registry."""

    def __init__(self, max_datasets: int = 25) -> None:
        self._datasets: dict[str, Dataset] = {}
        self._lock = threading.Lock()
        self._max_datasets = max_datasets

    def add(self, name: str, frame: pd.DataFrame, warnings: list[str]) -> Dataset:
        dataset = Dataset(
            id=uuid.uuid4().hex[:12], name=name, frame=frame, warnings=warnings
        )
        with self._lock:
            self._datasets[dataset.id] = dataset
            while len(self._datasets) > self._max_datasets:
                oldest = min(self._datasets.values(), key=lambda d: d.uploaded_at)
                del self._datasets[oldest.id]
        return dataset

    def get(self, dataset_id: str) -> Dataset | None:
        with self._lock:
            return self._datasets.get(dataset_id)

    def list(self) -> list[Dataset]:
        with self._lock:
            return sorted(
                self._datasets.values(), key=lambda d: d.uploaded_at, reverse=True
            )

    def delete(self, dataset_id: str) -> bool:
        with self._lock:
            return self._datasets.pop(dataset_id, None) is not None


store = DatasetStore()

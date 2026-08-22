"""Maharashtra MSEDCL-style time-of-day tariff modelling.

Rates are illustrative defaults modelled on MSEDCL HT-commercial ToD structure
and are fully configurable per request; they are not an official tariff order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ToDSlab:
    """A time-of-day slab covering ``[start_hour, end_hour)`` (wraps midnight)."""

    name: str
    start_hour: int
    end_hour: int
    rate_per_kwh: float

    def contains(self, hour: int) -> bool:
        if self.start_hour <= self.end_hour:
            return self.start_hour <= hour < self.end_hour
        return hour >= self.start_hour or hour < self.end_hour


DEFAULT_SLABS: tuple[ToDSlab, ...] = (
    ToDSlab("Night off-peak", 22, 6, 5.20),
    ToDSlab("Morning shoulder", 6, 9, 7.50),
    ToDSlab("Solar window", 9, 17, 3.80),
    ToDSlab("Evening peak", 17, 22, 10.40),
)


@dataclass
class Tariff:
    """Energy + demand charge model."""

    slabs: tuple[ToDSlab, ...] = DEFAULT_SLABS
    demand_charge_per_kw: float = 425.0
    fixed_charge: float = 0.0
    interval_hours: float = 1.0
    name: str = "MSEDCL HT-Commercial (illustrative)"
    peak_slabs: tuple[str, ...] = field(default=("Evening peak", "Morning shoulder"))

    def rate_for_hour(self, hour: int) -> float:
        for slab in self.slabs:
            if slab.contains(hour):
                return slab.rate_per_kwh
        raise ValueError(f"No tariff slab covers hour {hour}")

    def slab_for_hour(self, hour: int) -> str:
        for slab in self.slabs:
            if slab.contains(hour):
                return slab.name
        raise ValueError(f"No tariff slab covers hour {hour}")

    def rate_series(self, timestamps: pd.Series) -> pd.Series:
        hours = pd.to_datetime(timestamps).dt.hour
        return hours.map(self.rate_for_hour).astype(float)

    def slab_series(self, timestamps: pd.Series) -> pd.Series:
        hours = pd.to_datetime(timestamps).dt.hour
        return hours.map(self.slab_for_hour)

    @property
    def cheapest_slab(self) -> ToDSlab:
        return min(self.slabs, key=lambda s: s.rate_per_kwh)

    @property
    def costliest_slab(self) -> ToDSlab:
        return max(self.slabs, key=lambda s: s.rate_per_kwh)

    def validate(self) -> None:
        covered = {h for h in range(24) for s in self.slabs if s.contains(h)}
        if len(covered) != 24:
            missing = sorted(set(range(24)) - covered)
            raise ValueError(f"Tariff slabs do not cover hours: {missing}")


@dataclass
class CostBreakdown:
    energy_cost: float
    demand_cost: float
    fixed_cost: float
    peak_demand_kw: float
    total_kwh: float
    billing_days: float

    @property
    def total_cost(self) -> float:
        return self.energy_cost + self.demand_cost + self.fixed_cost

    @property
    def blended_rate(self) -> float:
        return self.total_cost / self.total_kwh if self.total_kwh else 0.0

    def scaled_to_month(self) -> CostBreakdown:
        """Extrapolate energy usage to 30 days; demand charges are monthly already."""
        if self.billing_days <= 0:
            return self
        factor = 30.0 / self.billing_days
        return CostBreakdown(
            energy_cost=self.energy_cost * factor,
            demand_cost=self.demand_cost,
            fixed_cost=self.fixed_cost,
            peak_demand_kw=self.peak_demand_kw,
            total_kwh=self.total_kwh * factor,
            billing_days=30.0,
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "energy_cost": round(self.energy_cost, 2),
            "demand_cost": round(self.demand_cost, 2),
            "fixed_cost": round(self.fixed_cost, 2),
            "total_cost": round(self.total_cost, 2),
            "peak_demand_kw": round(self.peak_demand_kw, 2),
            "total_kwh": round(self.total_kwh, 2),
            "blended_rate": round(self.blended_rate, 3),
            "billing_days": round(self.billing_days, 2),
        }


def compute_cost(
    frame: pd.DataFrame,
    tariff: Tariff,
    consumption_column: str = "consumption_kwh",
) -> CostBreakdown:
    """Cost of a consumption series under ``tariff``."""
    if frame.empty:
        return CostBreakdown(0.0, 0.0, tariff.fixed_charge, 0.0, 0.0, 0.0)

    kwh = frame[consumption_column].to_numpy(dtype=float)
    rates = tariff.rate_series(frame["timestamp"]).to_numpy(dtype=float)
    energy_cost = float(np.sum(kwh * rates))
    peak_kw = float(np.max(kwh) / tariff.interval_hours)
    span_hours = len(frame) * tariff.interval_hours
    return CostBreakdown(
        energy_cost=energy_cost,
        demand_cost=peak_kw * tariff.demand_charge_per_kw,
        fixed_cost=tariff.fixed_charge,
        peak_demand_kw=peak_kw,
        total_kwh=float(np.sum(kwh)),
        billing_days=span_hours / 24.0,
    )


def slab_summary(frame: pd.DataFrame, tariff: Tariff) -> list[dict[str, float | str]]:
    """Per-slab energy and cost split, useful for the dashboard."""
    working = frame.copy()
    working["slab"] = tariff.slab_series(working["timestamp"])
    working["rate"] = tariff.rate_series(working["timestamp"])
    working["cost"] = working["consumption_kwh"] * working["rate"]
    grouped = working.groupby("slab", sort=False).agg(
        kwh=("consumption_kwh", "sum"), cost=("cost", "sum"), rate=("rate", "first")
    )
    total_cost = float(grouped["cost"].sum()) or 1.0
    return [
        {
            "slab": str(slab),
            "rate_per_kwh": round(float(row["rate"]), 2),
            "kwh": round(float(row["kwh"]), 2),
            "cost": round(float(row["cost"]), 2),
            "cost_share_pct": round(100.0 * float(row["cost"]) / total_cost, 1),
        }
        for slab, row in grouped.iterrows()
    ]

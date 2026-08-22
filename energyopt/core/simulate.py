"""What-if simulation: apply manual load shifts and re-price the result."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from energyopt.core.tariff import Tariff, compute_cost


@dataclass
class ShiftScenario:
    """Move ``share`` of the flexible load in ``from_hours`` into ``to_hours``."""

    from_hours: tuple[int, ...]
    to_hours: tuple[int, ...]
    share: float = 1.0
    tariff_multiplier: float = 1.0

    def validate(self) -> None:
        if not self.from_hours or not self.to_hours:
            raise ValueError("Both from_hours and to_hours must be non-empty")
        if not 0.0 <= self.share <= 1.0:
            raise ValueError("share must be between 0 and 1")
        for hour in (*self.from_hours, *self.to_hours):
            if not 0 <= hour <= 23:
                raise ValueError(f"Hour {hour} is outside 0-23")


@dataclass
class SimulationResult:
    frame: pd.DataFrame
    baseline_cost: dict[str, float]
    scenario_cost: dict[str, float]
    moved_kwh: float

    @property
    def savings(self) -> float:
        return self.baseline_cost["total_cost"] - self.scenario_cost["total_cost"]

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline": self.baseline_cost,
            "scenario": self.scenario_cost,
            "savings": round(self.savings, 2),
            "savings_pct": round(
                100.0 * self.savings / self.baseline_cost["total_cost"], 2
            )
            if self.baseline_cost["total_cost"]
            else 0.0,
            "peak_reduction_kw": round(
                self.baseline_cost["peak_demand_kw"]
                - self.scenario_cost["peak_demand_kw"],
                2,
            ),
            "moved_kwh": round(self.moved_kwh, 2),
            "schedule": [
                {
                    "timestamp": pd.Timestamp(row.timestamp).isoformat(),
                    "baseline_kwh": round(float(row.consumption_kwh), 3),
                    "scenario_kwh": round(float(row.scenario_kwh), 3),
                }
                for row in self.frame.itertuples()
            ],
        }


def simulate_shift(
    frame: pd.DataFrame, tariff: Tariff, scenario: ShiftScenario
) -> SimulationResult:
    """Apply ``scenario`` day by day, conserving daily energy."""
    scenario.validate()
    working = frame.copy()
    timestamps = pd.to_datetime(working["timestamp"])
    working["hour"] = timestamps.dt.hour
    working["day"] = timestamps.dt.normalize()
    working["scenario_kwh"] = working["consumption_kwh"].astype(float)

    moved_total = 0.0
    for _, day_rows in working.groupby("day"):
        donors = day_rows[day_rows["hour"].isin(scenario.from_hours)]
        receivers = day_rows[day_rows["hour"].isin(scenario.to_hours)]
        if donors.empty or receivers.empty:
            continue
        moved = float((donors["flexible_kwh"] * scenario.share).sum())
        if moved <= 0:
            continue
        working.loc[donors.index, "scenario_kwh"] -= (
            donors["flexible_kwh"] * scenario.share
        ).to_numpy()
        working.loc[receivers.index, "scenario_kwh"] += moved / len(receivers)
        moved_total += moved

    working["scenario_kwh"] = np.clip(working["scenario_kwh"], 0.0, None)

    priced_tariff = tariff
    if scenario.tariff_multiplier != 1.0:
        priced_tariff = Tariff(
            slabs=tuple(
                type(slab)(
                    slab.name,
                    slab.start_hour,
                    slab.end_hour,
                    slab.rate_per_kwh * scenario.tariff_multiplier,
                )
                for slab in tariff.slabs
            ),
            demand_charge_per_kw=tariff.demand_charge_per_kw,
            fixed_charge=tariff.fixed_charge,
            interval_hours=tariff.interval_hours,
            name=f"{tariff.name} x{scenario.tariff_multiplier}",
        )

    return SimulationResult(
        frame=working,
        baseline_cost=compute_cost(frame, tariff).to_dict(),
        scenario_cost=compute_cost(
            working, priced_tariff, consumption_column="scenario_kwh"
        ).to_dict(),
        moved_kwh=moved_total,
    )

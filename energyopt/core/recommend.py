"""Turn optimization output into explainable operational recommendations."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from energyopt.core.anomaly import Anomaly
from energyopt.core.optimizer import OptimizationResult
from energyopt.core.tariff import Tariff

MIN_SHIFT_KWH = 1.0


@dataclass
class Recommendation:
    title: str
    detail: str
    rationale: str
    estimated_monthly_saving: float
    operational_impact: str
    category: str

    def to_dict(self) -> dict[str, object]:
        return {
            "title": self.title,
            "detail": self.detail,
            "rationale": self.rationale,
            "estimated_monthly_saving": round(self.estimated_monthly_saving, 2),
            "operational_impact": self.operational_impact,
            "category": self.category,
        }


def _impact(shift_kwh: float, total_flex_kwh: float) -> str:
    if total_flex_kwh <= 0:
        return "low"
    share = shift_kwh / total_flex_kwh
    if share > 0.5:
        return "high"
    if share > 0.2:
        return "medium"
    return "low"


def _monthly_factor(frame: pd.DataFrame) -> float:
    days = max(len(frame) / 24.0, 1e-6)
    return 30.0 / days


def build_recommendations(
    result: OptimizationResult,
    tariff: Tariff,
    anomalies: list[Anomaly] | None = None,
) -> list[Recommendation]:
    """Derive ranked, explainable actions from an optimization run."""
    frame = result.frame.copy()
    frame["hour"] = pd.to_datetime(frame["timestamp"]).dt.hour
    frame["delta_kwh"] = frame["optimized_flexible_kwh"] - frame["flexible_kwh"]
    frame["slab"] = tariff.slab_series(frame["timestamp"])
    factor = _monthly_factor(frame)
    total_flex = float(frame["flexible_kwh"].sum())

    by_slab = frame.groupby("slab")["delta_kwh"].sum().sort_values()
    donors = by_slab[by_slab < -MIN_SHIFT_KWH]
    receivers = by_slab[by_slab > MIN_SHIFT_KWH]

    recommendations: list[Recommendation] = []

    for donor_slab, donor_kwh in donors.items():
        for receiver_slab, receiver_kwh in receivers.items():
            moved = min(abs(float(donor_kwh)), float(receiver_kwh))
            if moved < MIN_SHIFT_KWH:
                continue
            donor_rate = frame.loc[
                frame["slab"] == donor_slab, "rate_per_kwh"
            ].iloc[0]
            receiver_rate = frame.loc[
                frame["slab"] == receiver_slab, "rate_per_kwh"
            ].iloc[0]
            saving = moved * (float(donor_rate) - float(receiver_rate)) * factor
            if saving <= 0:
                continue
            donor_hours = sorted(
                frame.loc[
                    (frame["slab"] == donor_slab) & (frame["delta_kwh"] < 0), "hour"
                ].unique()
            )
            receiver_hours = sorted(
                frame.loc[
                    (frame["slab"] == receiver_slab) & (frame["delta_kwh"] > 0), "hour"
                ].unique()
            )
            recommendations.append(
                Recommendation(
                    title=f"Shift flexible load from {donor_slab} to {receiver_slab}",
                    detail=(
                        f"Move about {moved:,.0f} kWh out of hours "
                        f"{_format_hours(donor_hours)} into hours "
                        f"{_format_hours(receiver_hours)}."
                    ),
                    rationale=(
                        f"{donor_slab} is billed at Rs {float(donor_rate):.2f}/kWh "
                        f"while {receiver_slab} is billed at Rs "
                        f"{float(receiver_rate):.2f}/kWh, so every shifted kWh saves Rs "
                        f"{float(donor_rate) - float(receiver_rate):.2f}."
                    ),
                    estimated_monthly_saving=saving,
                    operational_impact=_impact(moved, total_flex),
                    category="load-shifting",
                )
            )

    if result.peak_reduction_kw > 0.5:
        recommendations.append(
            Recommendation(
                title="Lower billed maximum demand",
                detail=(
                    f"The optimized schedule caps peak draw at "
                    f"{result.optimized_cost['peak_demand_kw']:,.1f} kW versus "
                    f"{result.baseline_cost['peak_demand_kw']:,.1f} kW today."
                ),
                rationale=(
                    f"Demand is billed at Rs {tariff.demand_charge_per_kw:,.0f}/kW of "
                    f"monthly maximum demand, so flattening the highest hour cuts the "
                    f"demand charge directly."
                ),
                estimated_monthly_saving=result.peak_reduction_kw
                * tariff.demand_charge_per_kw,
                operational_impact="medium",
                category="peak-demand",
            )
        )

    for anomaly in (anomalies or [])[:3]:
        excess = max(anomaly.consumption_kwh - anomaly.expected_kwh, 0.0)
        if excess <= 0:
            continue
        rate = tariff.rate_for_hour(anomaly.timestamp.hour)
        recommendations.append(
            Recommendation(
                title=f"Investigate abnormal load on {anomaly.timestamp:%d %b %H:%M}",
                detail=(
                    f"Consumption reached {anomaly.consumption_kwh:,.1f} kWh against an "
                    f"expected {anomaly.expected_kwh:,.1f} kWh."
                ),
                rationale=anomaly.explanation,
                estimated_monthly_saving=excess
                * rate
                * 30.0
                / max(len(frame) / 24.0, 1.0),
                operational_impact="low",
                category="anomaly",
            )
        )

    recommendations.sort(key=lambda r: r.estimated_monthly_saving, reverse=True)
    return recommendations


def _format_hours(hours: list[int]) -> str:
    if not hours:
        return "-"
    return ", ".join(f"{int(h):02d}:00" for h in hours[:6]) + (
        " ..." if len(hours) > 6 else ""
    )

"""Descriptive analysis powering the consumption dashboard."""

from __future__ import annotations

import pandas as pd

from energyopt.core.tariff import Tariff, compute_cost, slab_summary


def summarize(frame: pd.DataFrame, tariff: Tariff) -> dict[str, object]:
    """Headline statistics, load profiles and tariff-slab split for a dataset."""
    timestamps = pd.to_datetime(frame["timestamp"])
    working = frame.copy()
    working["hour"] = timestamps.dt.hour
    working["date"] = timestamps.dt.date
    working["dayofweek"] = timestamps.dt.day_name()

    peak_row = working.loc[working["consumption_kwh"].idxmax()]
    cost = compute_cost(frame, tariff)

    hourly_profile = (
        working.groupby("hour")["consumption_kwh"].mean().round(3).to_dict()
    )
    daily_totals = working.groupby("date")["consumption_kwh"].sum().round(3)
    weekday_profile = (
        working.groupby("dayofweek")["consumption_kwh"].mean().round(3).to_dict()
    )

    return {
        "range": {
            "start": timestamps.iloc[0].isoformat(),
            "end": timestamps.iloc[-1].isoformat(),
            "hours": int(len(frame)),
            "days": round(len(frame) / 24.0, 2),
        },
        "totals": {
            "consumption_kwh": round(float(frame["consumption_kwh"].sum()), 2),
            "flexible_kwh": round(float(frame["flexible_kwh"].sum()), 2),
            "flexible_share_pct": round(
                100.0
                * float(frame["flexible_kwh"].sum())
                / max(float(frame["consumption_kwh"].sum()), 1e-9),
                1,
            ),
            "average_hourly_kwh": round(float(frame["consumption_kwh"].mean()), 2),
        },
        "peak": {
            "timestamp": pd.Timestamp(peak_row["timestamp"]).isoformat(),
            "consumption_kwh": round(float(peak_row["consumption_kwh"]), 2),
            "hour": int(peak_row["hour"]),
        },
        "cost": cost.to_dict(),
        "monthly_cost": cost.scaled_to_month().to_dict(),
        "hourly_profile": {str(k): v for k, v in hourly_profile.items()},
        "weekday_profile": {str(k): v for k, v in weekday_profile.items()},
        "daily_totals": {str(k): float(v) for k, v in daily_totals.items()},
        "slabs": slab_summary(frame, tariff),
        "tariff": {
            "name": tariff.name,
            "demand_charge_per_kw": tariff.demand_charge_per_kw,
            "slabs": [
                {
                    "name": s.name,
                    "start_hour": s.start_hour,
                    "end_hour": s.end_hour,
                    "rate_per_kwh": s.rate_per_kwh,
                }
                for s in tariff.slabs
            ],
        },
    }


def series_for_chart(frame: pd.DataFrame, tariff: Tariff) -> list[dict[str, object]]:
    rates = tariff.rate_series(frame["timestamp"])
    return [
        {
            "timestamp": pd.Timestamp(ts).isoformat(),
            "consumption_kwh": round(float(kwh), 3),
            "flexible_kwh": round(float(flex), 3),
            "rate_per_kwh": round(float(rate), 3),
        }
        for ts, kwh, flex, rate in zip(
            frame["timestamp"],
            frame["consumption_kwh"],
            frame["flexible_kwh"],
            rates,
            strict=True,
        )
    ]

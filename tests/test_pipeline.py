from __future__ import annotations

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from energyopt.api.app import app
from energyopt.core.analysis import summarize
from energyopt.core.anomaly import detect_anomalies
from energyopt.core.forecast import forecast_demand
from energyopt.core.ingestion import IngestionError, load_csv
from energyopt.core.optimizer import OptimizationConfig, optimize_schedule
from energyopt.core.recommend import build_recommendations
from energyopt.core.simulate import ShiftScenario, simulate_shift
from energyopt.core.tariff import DEFAULT_SLABS, Tariff, compute_cost
from energyopt.sample_data import generate_campus_data


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return generate_campus_data(days=30, seed=3)


@pytest.fixture(scope="module")
def tariff() -> Tariff:
    return Tariff()


def test_default_slabs_cover_the_day():
    Tariff().validate()
    assert len({s.name for s in DEFAULT_SLABS}) == len(DEFAULT_SLABS)


def test_load_csv_normalizes_aliases_and_gaps():
    csv = "time,kwh\n2025-01-01 00:00,10\n2025-01-01 02:00,12\n"
    result = load_csv(io.StringIO(csv))
    assert list(result.frame["timestamp"].dt.hour) == [0, 1, 2]
    assert result.frame["consumption_kwh"].iloc[1] == pytest.approx(11.0)
    assert "flexible_kwh" in result.frame.columns


def test_load_csv_rejects_missing_columns():
    with pytest.raises(IngestionError):
        load_csv(io.StringIO("a,b\n1,2\n"))


def test_compute_cost_uses_slab_rates(tariff: Tariff):
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-01 18:00", "2025-01-01 10:00"]),
            "consumption_kwh": [100.0, 100.0],
            "flexible_kwh": [0.0, 0.0],
        }
    )
    cost = compute_cost(frame, tariff)
    assert cost.energy_cost == pytest.approx(100 * 10.40 + 100 * 3.80)
    assert cost.peak_demand_kw == pytest.approx(100.0)


def test_optimizer_reduces_cost(frame: pd.DataFrame, tariff: Tariff):
    result = optimize_schedule(frame, tariff, OptimizationConfig(solver="pulp"))
    assert result.status == "Optimal"
    assert result.optimized_cost["total_cost"] < result.baseline_cost["total_cost"]
    assert result.savings > 0


def test_optimizer_conserves_daily_energy(frame: pd.DataFrame, tariff: Tariff):
    result = optimize_schedule(frame, tariff, OptimizationConfig(solver="pulp"))
    daily = result.frame.assign(
        day=pd.to_datetime(result.frame["timestamp"]).dt.normalize()
    ).groupby("day")[["consumption_kwh", "optimized_kwh"]].sum()
    assert daily["optimized_kwh"].values == pytest.approx(
        daily["consumption_kwh"].values, rel=1e-6
    )


def test_optimizer_respects_allowed_hours(frame: pd.DataFrame, tariff: Tariff):
    config = OptimizationConfig(allowed_hours=tuple(range(9, 17)), solver="pulp")
    result = optimize_schedule(frame.head(24 * 7), tariff, config)
    hours = pd.to_datetime(result.frame["timestamp"]).dt.hour
    outside = result.frame.loc[~hours.isin(range(9, 17)), "optimized_flexible_kwh"]
    assert outside.abs().max() == pytest.approx(0.0, abs=1e-6)


def test_optimizer_respects_peak_cap(frame: pd.DataFrame, tariff: Tariff):
    window = frame.head(24 * 3)
    cap = float(window["consumption_kwh"].max())
    config = OptimizationConfig(peak_cap_kw=cap, solver="pulp")
    result = optimize_schedule(window, tariff, config)
    assert result.frame["optimized_kwh"].max() <= cap + 1e-6


def test_anomaly_detection_finds_injected_spike():
    frame = generate_campus_data(days=20, seed=11)
    anomalies = detect_anomalies(frame)
    assert anomalies
    assert anomalies[0].severity in {"low", "medium", "high"}
    assert anomalies[0].explanation


def test_forecast_returns_requested_horizon(frame: pd.DataFrame):
    result = forecast_demand(frame, horizon=24)
    assert len(result.frame) == 24
    assert result.model_name == "lightgbm"
    assert (result.frame["forecast_kwh"] >= 0).all()


def test_forecast_falls_back_without_history():
    small = generate_campus_data(days=3, seed=5)
    result = forecast_demand(small, horizon=12)
    assert result.model_name == "seasonal-naive"
    assert len(result.frame) == 12


def test_simulation_conserves_energy_and_saves(frame: pd.DataFrame, tariff: Tariff):
    scenario = ShiftScenario(from_hours=(17, 18, 19, 20, 21), to_hours=(10, 11, 12, 13))
    result = simulate_shift(frame, tariff, scenario)
    assert result.frame["scenario_kwh"].sum() == pytest.approx(
        frame["consumption_kwh"].sum(), rel=1e-6
    )
    assert result.savings > 0


def test_recommendations_are_explainable(frame: pd.DataFrame, tariff: Tariff):
    result = optimize_schedule(frame, tariff, OptimizationConfig(solver="pulp"))
    recommendations = build_recommendations(result, tariff, detect_anomalies(frame))
    assert recommendations
    assert all(r.rationale for r in recommendations)
    savings = [r.estimated_monthly_saving for r in recommendations]
    assert savings == sorted(savings, reverse=True)


def test_summary_shape(frame: pd.DataFrame, tariff: Tariff):
    summary = summarize(frame, tariff)
    assert summary["totals"]["consumption_kwh"] > 0
    assert len(summary["hourly_profile"]) == 24
    assert summary["slabs"]


def test_api_end_to_end():
    client = TestClient(app)
    assert client.get("/api/health").json()["status"] == "ok"

    dataset = client.post("/api/datasets/sample?days=20").json()
    dataset_id = dataset["id"]

    analysis = client.post(f"/api/datasets/{dataset_id}/analyze", json={}).json()
    assert analysis["summary"]["cost"]["total_cost"] > 0

    optimize = client.post(
        f"/api/datasets/{dataset_id}/optimize", json={"solver": "pulp"}
    ).json()
    assert optimize["optimization"]["savings"] > 0
    assert optimize["recommendations"]

    anomalies = client.post(f"/api/datasets/{dataset_id}/anomalies", json={}).json()
    assert anomalies["count"] >= 0

    simulate = client.post(
        f"/api/datasets/{dataset_id}/simulate",
        json={"from_hours": [18, 19, 20], "to_hours": [11, 12, 13]},
    ).json()
    assert "savings" in simulate

    report = client.post(f"/api/datasets/{dataset_id}/report.html", json={})
    assert report.status_code == 200
    assert "EnergyOpt decision report" in report.text

    assert client.delete(f"/api/datasets/{dataset_id}").json()["deleted"] is True
    assert client.post(f"/api/datasets/{dataset_id}/analyze", json={}).status_code == 404


def test_api_rejects_bad_upload():
    client = TestClient(app)
    response = client.post(
        "/api/datasets/upload",
        files={"file": ("bad.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert response.status_code == 422

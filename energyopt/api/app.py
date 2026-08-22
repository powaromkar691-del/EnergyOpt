"""FastAPI application exposing the EnergyOpt intelligence pipeline."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from energyopt import __version__
from energyopt.api.schemas import (
    AnalyzeRequest,
    AnomalyRequest,
    ForecastRequest,
    OptimizeRequest,
    SimulateRequest,
)
from energyopt.core.analysis import series_for_chart, summarize
from energyopt.core.anomaly import detect_anomalies
from energyopt.core.forecast import forecast_demand
from energyopt.core.ingestion import IngestionError, load_csv
from energyopt.core.optimizer import (
    OptimizationConfig,
    optimize_schedule,
    wolfram_available,
)
from energyopt.core.recommend import build_recommendations
from energyopt.core.report import render_csv, render_html, render_json
from energyopt.core.simulate import ShiftScenario, simulate_shift
from energyopt.sample_data import generate_campus_data
from energyopt.store import Dataset, store

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app = FastAPI(
    title="EnergyOpt",
    version=__version__,
    description="Predictive energy optimization and decision intelligence.",
)


def _dataset_or_404(dataset_id: str) -> Dataset:
    dataset = store.get(dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset_id}'")
    return dataset


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "version": __version__,
        "wolfram_available": wolfram_available(),
    }


@app.get("/api/datasets")
def list_datasets() -> dict[str, object]:
    return {"datasets": [d.summary() for d in store.list()]}


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, object]:
    payload = await file.read()
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File larger than 20 MB")
    try:
        result = load_csv(io.BytesIO(payload))
    except IngestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    dataset = store.add(file.filename or "upload.csv", result.frame, result.warnings)
    return dataset.summary()


@app.post("/api/datasets/sample")
def create_sample_dataset(days: int = 90) -> dict[str, object]:
    if not 2 <= days <= 365:
        raise HTTPException(status_code=422, detail="days must be between 2 and 365")
    frame = generate_campus_data(days=days)
    dataset = store.add(
        f"sample-campus-{days}d.csv", frame, ["Synthetic demonstration dataset."]
    )
    return dataset.summary()


@app.get("/api/datasets/sample.csv")
def download_sample_csv(days: int = 90) -> Response:
    frame = generate_campus_data(days=days)
    return PlainTextResponse(
        frame.to_csv(index=False),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="energyopt-sample-{days}d.csv"'
        },
    )


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict[str, bool]:
    if not store.delete(dataset_id):
        raise HTTPException(status_code=404, detail=f"Unknown dataset '{dataset_id}'")
    return {"deleted": True}


@app.post("/api/datasets/{dataset_id}/analyze")
def analyze(dataset_id: str, request: AnalyzeRequest = Body(default=AnalyzeRequest())):
    dataset = _dataset_or_404(dataset_id)
    tariff = request.tariff.to_tariff()
    return {
        "dataset": dataset.summary(),
        "summary": summarize(dataset.frame, tariff),
        "series": series_for_chart(dataset.frame, tariff),
    }


@app.post("/api/datasets/{dataset_id}/forecast")
def forecast(
    dataset_id: str, request: ForecastRequest = Body(default=ForecastRequest())
):
    dataset = _dataset_or_404(dataset_id)
    return forecast_demand(dataset.frame, horizon=request.horizon).to_dict()


@app.post("/api/datasets/{dataset_id}/anomalies")
def anomalies(
    dataset_id: str, request: AnomalyRequest = Body(default=AnomalyRequest())
):
    dataset = _dataset_or_404(dataset_id)
    found = detect_anomalies(
        dataset.frame,
        z_threshold=request.z_threshold,
        iqr_multiplier=request.iqr_multiplier,
    )
    return {"count": len(found), "anomalies": [a.to_dict() for a in found[:100]]}


def _run_optimization(dataset: Dataset, request: OptimizeRequest):
    tariff = request.tariff.to_tariff()
    config = OptimizationConfig(
        allowed_hours=tuple(request.allowed_hours or range(24)),
        hourly_flex_capacity_factor=request.hourly_flex_capacity_factor,
        ramp_limit_kw=request.ramp_limit_kw,
        peak_cap_kw=request.peak_cap_kw,
        solver=request.solver,
    )
    result = optimize_schedule(dataset.frame, tariff, config)
    found = detect_anomalies(dataset.frame) if request.include_anomalies else []
    recommendations = build_recommendations(result, tariff, found)
    return result, recommendations


@app.post("/api/datasets/{dataset_id}/optimize")
def optimize(
    dataset_id: str, request: OptimizeRequest = Body(default=OptimizeRequest())
):
    dataset = _dataset_or_404(dataset_id)
    result, recommendations = _run_optimization(dataset, request)
    return {
        "optimization": result.to_dict(),
        "recommendations": [r.to_dict() for r in recommendations],
    }


@app.post("/api/datasets/{dataset_id}/simulate")
def simulate(dataset_id: str, request: SimulateRequest):
    dataset = _dataset_or_404(dataset_id)
    tariff = request.tariff.to_tariff()
    scenario = ShiftScenario(
        from_hours=tuple(request.from_hours),
        to_hours=tuple(request.to_hours),
        share=request.share,
        tariff_multiplier=request.tariff_multiplier,
    )
    try:
        return simulate_shift(dataset.frame, tariff, scenario).to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/datasets/{dataset_id}/report.{fmt}")
def report(
    dataset_id: str, fmt: str, request: OptimizeRequest = Body(default=OptimizeRequest())
):
    dataset = _dataset_or_404(dataset_id)
    if fmt not in {"html", "csv", "json"}:
        raise HTTPException(status_code=422, detail="fmt must be html, csv or json")
    result, recommendations = _run_optimization(dataset, request)
    stem = f"energyopt-{dataset.id}"
    if fmt == "csv":
        return PlainTextResponse(
            render_csv(result),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{stem}.csv"'},
        )
    if fmt == "json":
        return Response(
            render_json(dataset.name, result, recommendations),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{stem}.json"'},
        )
    return Response(
        render_html(dataset.name, result, recommendations),
        media_type="text/html",
        headers={"Content-Disposition": f'inline; filename="{stem}.html"'},
    )


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

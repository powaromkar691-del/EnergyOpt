# EnergyOpt

Predictive energy optimization and decision intelligence for campuses and similar
commercial facilities. EnergyOpt turns hourly electricity-consumption data into
cost-aware operational recommendations: what to shift, when, and what it saves.

> **Status:** working MVP. 16 automated tests pass and `ruff` is clean. Datasets are held in memory (see [Scope](#scope)), so this is a demo/decision-support tool, not a production service.

## The problem

Facilities such as campuses pay time-of-day electricity tariffs plus a monthly maximum-demand charge. Moving flexible load out of peak hours lowers the bill, but knowing *what* to move and *when* needs a forecast, a tariff model and an optimizer. EnergyOpt combines these and explains each recommendation.

## Tech stack

Python 3.10+ · FastAPI · pandas / NumPy · LightGBM · scikit-learn · PuLP (CBC) · Jinja2 · vanilla JS front end

## Architecture

```
energyopt/
  api/        FastAPI app and request/response schemas
  core/       ingestion -> features -> forecast / anomaly -> tariff -> optimizer -> recommend -> report
  store.py    in-memory dataset store
  sample_data.py  synthetic campus dataset generator
web/          single-page UI served by the API
tests/        pipeline tests
```

## What it does

| Stage | Implementation |
| --- | --- |
| Ingestion | CSV upload with column-alias detection, gap filling, hourly resampling, validation warnings |
| Feature engineering | Calendar, cyclical, lag and rolling features |
| Forecasting | LightGBM recursive multi-step forecast, seasonal-naive fallback for short histories |
| Anomaly detection | Hour-of-day Z-score, IQR fences, trailing rolling statistics |
| Tariff modelling | Configurable MSEDCL-style time-of-day slabs plus monthly maximum-demand charge |
| Optimization | MILP/LP load shifting (PuLP + CBC by default, optional Wolfram `LinearOptimization` backend) |
| Explainability | Ranked recommendations with rationale, estimated monthly saving and operational impact |
| What-if | Manual hour-window shift simulation against the same tariff engine |
| Reporting | HTML, CSV and JSON export |

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn energyopt.api.app:app --reload
```

Open http://127.0.0.1:8000 and either upload a CSV or click **Load sample campus
data** to generate a synthetic 90-day dataset.

## CSV format

One row per reading; hourly data is expected (other intervals are resampled).

```csv
timestamp,consumption_kwh,flexible_kwh
2025-01-01 00:00,182.4,41.0
2025-01-01 01:00,175.9,39.5
```

- Timestamp aliases: `timestamp`, `time`, `datetime`, `date_time`, `reading_time`
- Consumption aliases: `consumption_kwh`, `kwh`, `energy_kwh`, `consumption`, `usage_kwh`
- Flexible-load aliases: `flexible_kwh`, `shiftable_kwh`, `flexible_load_kwh`
  (optional — defaults to 25% of consumption)

## Tariff

The default slabs are **illustrative and configurable**, not an official tariff
order. Edit them in the UI or pass a `tariff` object to any API call before
using the numbers for budgeting.

| Window | Hours | Rate |
| --- | --- | --- |
| Night off-peak | 22:00–06:00 | Rs 5.20/kWh |
| Morning shoulder | 06:00–09:00 | Rs 7.50/kWh |
| Solar window | 09:00–17:00 | Rs 3.80/kWh |
| Evening peak | 17:00–22:00 | Rs 10.40/kWh |

Maximum-demand charge: Rs 425/kW/month.

## Optimizer

The load-shifting model minimizes `energy cost + demand charge x peak` subject to:

- daily flexible energy conservation,
- an hourly flexible-load capacity limit,
- allowed operating hours,
- an optional hard peak cap,
- an optional ramp-rate limit.

CBC (via PuLP) is the default solver. If `wolframscript` is installed, pass
`{"solver": "wolfram"}` to `/optimize` to solve with `LinearOptimization`;
EnergyOpt falls back to CBC automatically and reports the fallback in the
response notes.

## API

```
GET    /api/health
GET    /api/datasets
POST   /api/datasets/upload
POST   /api/datasets/sample?days=90
GET    /api/datasets/sample.csv
DELETE /api/datasets/{dataset_id}
POST   /api/datasets/{dataset_id}/analyze
POST   /api/datasets/{dataset_id}/forecast
POST   /api/datasets/{dataset_id}/anomalies
POST   /api/datasets/{dataset_id}/optimize
POST   /api/datasets/{dataset_id}/simulate
POST   /api/datasets/{dataset_id}/report.{html|csv|json}
```

## Development

```bash
.venv/bin/python -m pytest      # test suite
.venv/bin/ruff check .          # lint
```

## Scope

Datasets live in a process-local in-memory store (max 25), which suits the MVP
and demos but does not survive a restart and is not multi-user. Out of scope:
IoT/Modbus/BACnet integration, autonomous control, mobile apps, digital twins.

## Verification

```bash
.venv/bin/pip install pytest httpx ruff   # test and lint tools (not in requirements.txt)
.venv/bin/python -m pytest -q             # 16 tests
.venv/bin/ruff check .
```

## Author

Omkar Powar · [LinkedIn](https://www.linkedin.com/in/omkarpowar1/)

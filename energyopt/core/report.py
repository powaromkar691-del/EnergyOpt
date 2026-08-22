"""Export analysis results as CSV, JSON or a standalone HTML report."""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone

import pandas as pd

from energyopt.core.optimizer import OptimizationResult
from energyopt.core.recommend import Recommendation

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>EnergyOpt report - {dataset}</title>
<style>
 body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 40px;
        color: #10221b; background: #f6f8f7; }}
 h1 {{ margin-bottom: 4px; }}
 .sub {{ color: #5c6f68; margin-top: 0; }}
 .cards {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 24px 0; }}
 .card {{ background: #fff; border: 1px solid #dfe7e4; border-radius: 10px;
          padding: 16px 20px; min-width: 180px; }}
 .card .value {{ font-size: 26px; font-weight: 600; }}
 .card .label {{ color: #5c6f68; font-size: 13px; }}
 table {{ border-collapse: collapse; width: 100%; background: #fff; }}
 th, td {{ border: 1px solid #dfe7e4; padding: 8px 10px; text-align: left;
           font-size: 14px; }}
 th {{ background: #eef3f1; }}
 footer {{ margin-top: 32px; color: #7b8a85; font-size: 12px; }}
</style>
</head>
<body>
<h1>EnergyOpt decision report</h1>
<p class="sub">Dataset: {dataset} &middot; generated {generated}</p>
<div class="cards">
  <div class="card"><div class="value">Rs {savings:,.0f}</div>
    <div class="label">Estimated saving over the analysed period</div></div>
  <div class="card"><div class="value">{savings_pct:.1f}%</div>
    <div class="label">Cost reduction</div></div>
  <div class="card"><div class="value">{peak_reduction:,.1f} kW</div>
    <div class="label">Peak demand reduction</div></div>
  <div class="card"><div class="value">{shifted:,.0f} kWh</div>
    <div class="label">Load shifted</div></div>
</div>
<h2>Recommendations</h2>
{recommendations}
<h2>Cost comparison</h2>
{costs}
<footer>Solver: {solver} ({status}). Tariff rates are configurable illustrative
MSEDCL-style time-of-day rates, not an official tariff order.</footer>
</body>
</html>
"""


def _table(rows: list[dict[str, object]], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return "<p>No entries.</p>"
    head = "".join(f"<th>{label}</th>" for _, label in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{row.get(key, '')}</td>" for key, _ in columns) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(
    dataset_name: str,
    result: OptimizationResult,
    recommendations: list[Recommendation],
) -> str:
    rec_rows = [
        {
            "title": r.title,
            "detail": r.detail,
            "rationale": r.rationale,
            "saving": f"Rs {r.estimated_monthly_saving:,.0f}",
            "impact": r.operational_impact,
        }
        for r in recommendations
    ]
    cost_rows = [
        {
            "metric": key.replace("_", " ").title(),
            "baseline": f"{result.baseline_cost[key]:,.2f}",
            "optimized": f"{result.optimized_cost[key]:,.2f}",
        }
        for key in ("energy_cost", "demand_cost", "total_cost", "peak_demand_kw")
    ]
    return HTML_TEMPLATE.format(
        dataset=dataset_name,
        generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        savings=result.savings,
        savings_pct=result.savings_pct,
        peak_reduction=result.peak_reduction_kw,
        shifted=result.shifted_kwh,
        solver=result.solver,
        status=result.status,
        recommendations=_table(
            rec_rows,
            [
                ("title", "Action"),
                ("detail", "What to do"),
                ("rationale", "Why"),
                ("saving", "Est. monthly saving"),
                ("impact", "Operational impact"),
            ],
        ),
        costs=_table(
            cost_rows,
            [("metric", "Metric"), ("baseline", "Baseline"), ("optimized", "Optimized")],
        ),
    )


def render_csv(result: OptimizationResult) -> str:
    buffer = io.StringIO()
    columns = [
        "timestamp",
        "consumption_kwh",
        "base_kwh",
        "flexible_kwh",
        "optimized_flexible_kwh",
        "optimized_kwh",
        "rate_per_kwh",
    ]
    frame = result.frame[columns].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"]).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


def render_json(
    dataset_name: str,
    result: OptimizationResult,
    recommendations: list[Recommendation],
) -> str:
    return json.dumps(
        {
            "dataset": dataset_name,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "optimization": result.to_dict(),
            "recommendations": [r.to_dict() for r in recommendations],
        },
        indent=2,
    )

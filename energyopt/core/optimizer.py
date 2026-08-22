"""Constrained load-shifting optimization.

The scheduling problem is a linear program over the hourly flexible load:

    minimise   sum_h rate_h * (base_h + f_h) + demand_rate * peak
    subject to sum_{h in day d} f_h == flexible energy available on day d
               0 <= f_h <= hourly flexible capacity
               f_h == 0 outside the allowed operating window
               base_h + f_h <= peak
               |(base_h + f_h) - (base_{h-1} + f_{h-1})| <= ramp limit

Two solver backends implement the same interface: ``pulp`` (CBC, always
available) and ``wolfram`` (``wolframscript`` + ``LinearOptimization``), which
is used when it is installed on the host.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

from energyopt.core.tariff import Tariff, compute_cost


@dataclass
class OptimizationConfig:
    """Operational constraints for the scheduler."""

    allowed_hours: tuple[int, ...] = tuple(range(24))
    hourly_flex_capacity_factor: float = 2.0
    ramp_limit_kw: float | None = None
    peak_cap_kw: float | None = None
    solver: str = "auto"

    def resolved_solver(self) -> str:
        if self.solver != "auto":
            return self.solver
        return "wolfram" if wolfram_available() else "pulp"


@dataclass
class OptimizationResult:
    frame: pd.DataFrame
    solver: str
    status: str
    baseline_cost: dict[str, float]
    optimized_cost: dict[str, float]
    shifted_kwh: float
    notes: list[str] = field(default_factory=list)

    @property
    def savings(self) -> float:
        return self.baseline_cost["total_cost"] - self.optimized_cost["total_cost"]

    @property
    def savings_pct(self) -> float:
        base = self.baseline_cost["total_cost"]
        return 100.0 * self.savings / base if base else 0.0

    @property
    def peak_reduction_kw(self) -> float:
        return (
            self.baseline_cost["peak_demand_kw"] - self.optimized_cost["peak_demand_kw"]
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "solver": self.solver,
            "status": self.status,
            "baseline": self.baseline_cost,
            "optimized": self.optimized_cost,
            "savings": round(self.savings, 2),
            "savings_pct": round(self.savings_pct, 2),
            "peak_reduction_kw": round(self.peak_reduction_kw, 2),
            "shifted_kwh": round(self.shifted_kwh, 2),
            "notes": self.notes,
            "schedule": [
                {
                    "timestamp": pd.Timestamp(row.timestamp).isoformat(),
                    "baseline_kwh": round(float(row.consumption_kwh), 3),
                    "optimized_kwh": round(float(row.optimized_kwh), 3),
                    "base_kwh": round(float(row.base_kwh), 3),
                    "flexible_kwh": round(float(row.flexible_kwh), 3),
                    "optimized_flexible_kwh": round(
                        float(row.optimized_flexible_kwh), 3
                    ),
                    "rate_per_kwh": round(float(row.rate_per_kwh), 3),
                }
                for row in self.frame.itertuples()
            ],
        }


def wolfram_available() -> bool:
    return shutil.which("wolframscript") is not None


def _problem_arrays(
    frame: pd.DataFrame, tariff: Tariff, config: OptimizationConfig
) -> dict[str, np.ndarray]:
    consumption = frame["consumption_kwh"].to_numpy(dtype=float)
    flexible = frame["flexible_kwh"].to_numpy(dtype=float)
    base = np.clip(consumption - flexible, 0.0, None)
    rates = tariff.rate_series(frame["timestamp"]).to_numpy(dtype=float)
    hours = pd.to_datetime(frame["timestamp"]).dt.hour.to_numpy()
    allowed = np.isin(hours, np.array(config.allowed_hours, dtype=int))
    capacity = (
        flexible.max() * config.hourly_flex_capacity_factor if len(flexible) else 0.0
    )
    upper = np.where(allowed, capacity, 0.0)
    return {
        "base": base,
        "flexible": flexible,
        "rates": rates,
        "upper": upper,
        "days": pd.to_datetime(frame["timestamp"]).dt.normalize().to_numpy(),
    }


def _solve_pulp(
    arrays: dict[str, np.ndarray], tariff: Tariff, config: OptimizationConfig
) -> tuple[np.ndarray, str]:
    base = arrays["base"]
    flexible = arrays["flexible"]
    rates = arrays["rates"]
    upper = arrays["upper"]
    days = arrays["days"]
    n = len(base)

    problem = pulp.LpProblem("energyopt_schedule", pulp.LpMinimize)
    f = [
        pulp.LpVariable(f"f_{i}", lowBound=0.0, upBound=float(upper[i]))
        for i in range(n)
    ]
    peak = pulp.LpVariable("peak_kw", lowBound=0.0)

    problem += (
        pulp.lpSum(float(rates[i]) * (float(base[i]) + f[i]) for i in range(n))
        + tariff.demand_charge_per_kw * peak
    )

    for day in pd.unique(days):
        idx = np.where(days == day)[0]
        problem += pulp.lpSum(f[int(i)] for i in idx) == float(flexible[idx].sum())

    for i in range(n):
        problem += (float(base[i]) + f[i]) / tariff.interval_hours <= peak
        if config.peak_cap_kw is not None:
            problem += (
                float(base[i]) + f[i]
            ) / tariff.interval_hours <= config.peak_cap_kw

    if config.ramp_limit_kw is not None:
        limit = config.ramp_limit_kw * tariff.interval_hours
        for i in range(1, n):
            delta = (float(base[i]) + f[i]) - (float(base[i - 1]) + f[i - 1])
            problem += delta <= limit
            problem += -delta <= limit

    problem.solve(pulp.PULP_CBC_CMD(msg=False))
    status = pulp.LpStatus[problem.status]
    if status != "Optimal":
        return flexible.copy(), status
    return np.array([float(v.value() or 0.0) for v in f]), status


WOLFRAM_TEMPLATE = """
data = Import["{input}", "RawJSON"];
base = data["base"]; rates = data["rates"]; upper = data["upper"];
flexTotals = data["dayTotals"]; dayIdx = data["dayIndex"];
demandRate = data["demandRate"]; interval = data["interval"];
rampLimit = data["rampLimit"]; peakCap = data["peakCap"];
n = Length[base];
vars = Join[Table[Subscript[f, i], {{i, n}}], {{pk}}];
obj = Total[Table[rates[[i]] (base[[i]] + Subscript[f, i]), {{i, n}}]] + demandRate pk;
cons = Join[
  Table[Subscript[f, i] >= 0, {{i, n}}],
  Table[Subscript[f, i] <= upper[[i]], {{i, n}}],
  Table[(base[[i]] + Subscript[f, i])/interval <= pk, {{i, n}}],
  Table[
    Total[Table[If[dayIdx[[i]] == d, Subscript[f, i], 0], {{i, n}}]] == flexTotals[[d]],
    {{d, Length[flexTotals]}}],
  If[peakCap === None, {{}},
    Table[(base[[i]] + Subscript[f, i])/interval <= peakCap, {{i, n}}]],
  If[rampLimit === None, {{}},
    Flatten[Table[{{
      (base[[i]] + Subscript[f, i]) - (base[[i - 1]] + Subscript[f, i - 1])
        <= rampLimit interval,
      (base[[i - 1]] + Subscript[f, i - 1]) - (base[[i]] + Subscript[f, i])
        <= rampLimit interval}}, {{i, 2, n}}]]]
];
sol = LinearOptimization[obj, cons, vars];
Export["{output}",
  <|"schedule" -> Table[Subscript[f, i] /. sol, {{i, n}}], "status" -> "Optimal"|>,
  "JSON"];
"""


def _solve_wolfram(
    arrays: dict[str, np.ndarray], tariff: Tariff, config: OptimizationConfig
) -> tuple[np.ndarray, str]:
    days = arrays["days"]
    unique_days = list(pd.unique(days))
    day_index = [unique_days.index(d) + 1 for d in days]
    day_totals = [
        float(arrays["flexible"][np.where(days == d)[0]].sum()) for d in unique_days
    ]
    payload = {
        "base": arrays["base"].tolist(),
        "rates": arrays["rates"].tolist(),
        "upper": arrays["upper"].tolist(),
        "dayIndex": day_index,
        "dayTotals": day_totals,
        "demandRate": tariff.demand_charge_per_kw,
        "interval": tariff.interval_hours,
        "rampLimit": config.ramp_limit_kw,
        "peakCap": config.peak_cap_kw,
    }
    with tempfile.TemporaryDirectory() as tmp:
        input_path = Path(tmp) / "input.json"
        output_path = Path(tmp) / "output.json"
        script_path = Path(tmp) / "solve.wls"
        input_path.write_text(json.dumps(payload))
        script_path.write_text(
            WOLFRAM_TEMPLATE.format(input=input_path, output=output_path)
        )
        completed = subprocess.run(
            ["wolframscript", "-file", str(script_path)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if completed.returncode != 0 or not output_path.exists():
            message = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"wolframscript failed: {message}")
        result = json.loads(output_path.read_text())
    schedule = np.array(result["schedule"], dtype=float)
    return schedule, str(result.get("status", "Optimal"))


def optimize_schedule(
    frame: pd.DataFrame,
    tariff: Tariff,
    config: OptimizationConfig | None = None,
) -> OptimizationResult:
    """Find the cost-minimal flexible-load schedule for ``frame``."""
    config = config or OptimizationConfig()
    tariff.validate()
    if frame.empty:
        raise ValueError("Cannot optimize an empty dataset")

    arrays = _problem_arrays(frame, tariff, config)
    notes: list[str] = []
    solver = config.resolved_solver()

    if solver == "wolfram":
        try:
            schedule, status = _solve_wolfram(arrays, tariff, config)
        except Exception as exc:
            notes.append(
                f"Wolfram backend unavailable ({exc}); solved with CBC instead."
            )
            solver = "pulp"
            schedule, status = _solve_pulp(arrays, tariff, config)
    else:
        schedule, status = _solve_pulp(arrays, tariff, config)

    if status != "Optimal":
        notes.append(
            f"Solver returned status '{status}'; falling back to the original schedule."
        )

    optimized = frame.copy()
    optimized["base_kwh"] = arrays["base"]
    optimized["optimized_flexible_kwh"] = schedule
    optimized["optimized_kwh"] = optimized["base_kwh"] + schedule
    optimized["rate_per_kwh"] = arrays["rates"]

    baseline_cost = compute_cost(frame, tariff).to_dict()
    optimized_cost = compute_cost(
        optimized, tariff, consumption_column="optimized_kwh"
    ).to_dict()
    shifted = float(np.abs(schedule - arrays["flexible"]).sum() / 2.0)

    return OptimizationResult(
        frame=optimized,
        solver=solver,
        status=status,
        baseline_cost=baseline_cost,
        optimized_cost=optimized_cost,
        shifted_kwh=shifted,
        notes=notes,
    )

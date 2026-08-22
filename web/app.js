"use strict";

const state = {
  datasetId: null,
  tariff: null,
  lastOptimizeBody: null,
};

const el = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

function toast(message, isError = false) {
  const node = el("toast");
  node.textContent = message;
  node.classList.toggle("error", isError);
  node.classList.remove("hidden");
  clearTimeout(node._timer);
  node._timer = setTimeout(() => node.classList.add("hidden"), 4200);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      detail = (await response.json()).detail || detail;
    } catch (_) {
      /* non-JSON error body */
    }
    throw new Error(detail);
  }
  return response.json();
}

async function postJson(path, body) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
}

function parseHourRanges(text) {
  const hours = new Set();
  for (const part of String(text).split(",")) {
    const chunk = part.trim();
    if (!chunk) continue;
    const match = chunk.match(/^(\d{1,2})\s*-\s*(\d{1,2})$/);
    if (match) {
      let [, a, b] = match.map(Number);
      if (a <= b) {
        for (let h = a; h <= b; h += 1) hours.add(h % 24);
      } else {
        for (let h = a; h < 24; h += 1) hours.add(h);
        for (let h = 0; h <= b; h += 1) hours.add(h);
      }
    } else if (/^\d{1,2}$/.test(chunk)) {
      hours.add(Number(chunk) % 24);
    }
  }
  return [...hours].sort((a, b) => a - b);
}

const rupees = (value) =>
  "\u20B9" + Number(value).toLocaleString("en-IN", { maximumFractionDigits: 0 });

// ---------------------------------------------------------------- charts

function createSvg(width, height) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("preserveAspectRatio", "none");
  return svg;
}

function node(name, attrs) {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attrs)) {
    element.setAttribute(key, value);
  }
  return element;
}

function drawLineChart(container, series, options = {}) {
  const width = 900;
  const height = 260;
  const pad = { top: 16, right: 12, bottom: 26, left: 52 };
  const svg = createSvg(width, height);
  const all = series.flatMap((s) => s.values);
  const maxValue = Math.max(...all, 1);
  const count = Math.max(...series.map((s) => s.values.length), 1);
  const x = (i) => pad.left + (i * (width - pad.left - pad.right)) / Math.max(count - 1, 1);
  const y = (v) => height - pad.bottom - (v / maxValue) * (height - pad.top - pad.bottom);

  for (let i = 0; i <= 4; i += 1) {
    const value = (maxValue * i) / 4;
    svg.appendChild(
      node("line", {
        x1: pad.left, x2: width - pad.right, y1: y(value), y2: y(value),
        stroke: "#263a34", "stroke-width": 1,
      })
    );
    const label = node("text", {
      x: pad.left - 8, y: y(value) + 4, fill: "#93a8a1",
      "font-size": 11, "text-anchor": "end",
    });
    label.textContent = Math.round(value).toLocaleString("en-IN");
    svg.appendChild(label);
  }

  for (const band of options.bands || []) {
    svg.appendChild(
      node("rect", {
        x: x(band.from), y: pad.top,
        width: Math.max(x(band.to) - x(band.from), 1),
        height: height - pad.top - pad.bottom,
        fill: "rgba(255,107,107,0.14)",
      })
    );
  }

  for (const s of series) {
    const points = s.values.map((v, i) => `${x(i)},${y(v)}`).join(" ");
    svg.appendChild(
      node("polyline", {
        points, fill: "none", stroke: s.color,
        "stroke-width": s.width || 2,
        "stroke-dasharray": s.dashed ? "6 4" : "",
        "vector-effect": "non-scaling-stroke",
      })
    );
  }

  for (const [i, label] of (options.xLabels || []).entries()) {
    if (!label) continue;
    const text = node("text", {
      x: x(i), y: height - 8, fill: "#93a8a1", "font-size": 11,
      "text-anchor": "middle",
    });
    text.textContent = label;
    svg.appendChild(text);
  }

  container.replaceChildren(svg);
}

// ---------------------------------------------------------------- rendering

function tariffPayload() {
  return {
    slabs: state.tariff.map((slab) => ({
      name: slab.name,
      start_hour: slab.start_hour,
      end_hour: slab.end_hour,
      rate_per_kwh: Number(
        el(`rate-${slab.name.replace(/\s+/g, "-")}`).value || slab.rate_per_kwh
      ),
    })),
    demand_charge_per_kw: Number(el("demand-charge").value || 0),
  };
}

function renderTariffEditor(slabs) {
  state.tariff = slabs;
  const grid = el("tariff-grid");
  grid.replaceChildren();
  for (const slab of slabs) {
    const card = document.createElement("div");
    card.className = "tariff-card";
    const id = `rate-${slab.name.replace(/\s+/g, "-")}`;
    card.innerHTML = `
      <div class="name">${slab.name}</div>
      <div class="window">${String(slab.start_hour).padStart(2, "0")}:00 –
        ${String(slab.end_hour).padStart(2, "0")}:00</div>
      <input type="number" id="${id}" value="${slab.rate_per_kwh}" step="0.1" min="0" />`;
    grid.appendChild(card);
  }
}

function renderDataset(info) {
  const warnings = (info.warnings || [])
    .map((w) => `<div class="warn">• ${w}</div>`)
    .join("");
  el("dataset-info").innerHTML = `
    <strong>${info.name}</strong> — ${info.rows} hourly readings,
    ${info.start.slice(0, 16).replace("T", " ")} → ${info.end.slice(0, 16).replace("T", " ")}
    ${warnings}`;
  el("dataset-info").classList.remove("hidden");
}

function renderKpis(summary, optimization) {
  const monthlySaving =
    (optimization.savings * 30) / Math.max(summary.range.days, 1e-6);
  const cards = [
    {
      value: rupees(summary.monthly_cost.total_cost),
      label: "Current cost (30-day equivalent)",
    },
    {
      value: rupees(monthlySaving),
      label: "Estimated monthly saving",
      good: true,
    },
    {
      value: `${optimization.savings_pct.toFixed(1)}%`,
      label: "Cost reduction",
      good: true,
    },
    {
      value: `${optimization.peak_reduction_kw.toFixed(1)} kW`,
      label: `Peak demand cut (from ${optimization.baseline.peak_demand_kw.toFixed(0)} kW)`,
      good: optimization.peak_reduction_kw > 0,
    },
    {
      value: `${Math.round(optimization.shifted_kwh).toLocaleString("en-IN")} kWh`,
      label: "Flexible load rescheduled",
    },
  ];
  el("kpis").innerHTML = cards
    .map(
      (c) => `<div class="kpi ${c.good ? "good" : ""}">
        <div class="value">${c.value}</div><div class="label">${c.label}</div></div>`
    )
    .join("");
}

function peakBands(series, peakRate) {
  const bands = [];
  let start = null;
  series.forEach((point, index) => {
    const isPeak = point.rate_per_kwh >= peakRate;
    if (isPeak && start === null) start = index;
    if (!isPeak && start !== null) {
      bands.push({ from: start, to: index });
      start = null;
    }
  });
  if (start !== null) bands.push({ from: start, to: series.length - 1 });
  return bands;
}

function renderConsumption(series, tariff) {
  const window = series.slice(-168);
  const rates = tariff.slabs.map((s) => s.rate_per_kwh);
  const peakRate = Math.max(...rates);
  drawLineChart(
    el("chart-consumption"),
    [
      {
        values: window.map((p) => p.consumption_kwh),
        color: "#6fb3ff",
      },
      { values: window.map((p) => p.flexible_kwh), color: "#3ddc97" },
    ],
    {
      bands: peakBands(window, peakRate),
      xLabels: window.map((p, i) =>
        i % 24 === 0 ? p.timestamp.slice(5, 10) : ""
      ),
    }
  );
}

function renderSchedule(schedule) {
  const window = schedule.slice(-168);
  drawLineChart(
    el("chart-schedule"),
    [
      { values: window.map((p) => p.baseline_kwh), color: "#6fb3ff" },
      { values: window.map((p) => p.optimized_kwh), color: "#3ddc97" },
    ],
    {
      xLabels: window.map((p, i) => (i % 24 === 0 ? p.timestamp.slice(5, 10) : "")),
    }
  );
}

function renderForecast(forecast) {
  drawLineChart(
    el("chart-forecast"),
    [{ values: forecast.points.map((p) => p.forecast_kwh), color: "#ffb454" }],
    {
      xLabels: forecast.points.map((p, i) =>
        i % 6 === 0 ? p.timestamp.slice(11, 16) : ""
      ),
    }
  );
  const metrics = forecast.metrics || {};
  el("forecast-meta").textContent = Object.keys(metrics).length
    ? `Model: ${forecast.model} · holdout MAPE ${metrics.mape?.toFixed(1)}% · ` +
      `MAE ${metrics.mae?.toFixed(1)} kWh`
    : `Model: ${forecast.model} (insufficient history for a trained model)`;
}

function renderRecommendations(recommendations) {
  if (!recommendations.length) {
    el("recommendations").innerHTML =
      '<p class="hint">No cost-reducing action found under the current constraints.</p>';
    return;
  }
  el("recommendations").innerHTML = recommendations
    .map(
      (r) => `<div class="rec">
        <div class="head">
          <div class="title">${r.title}
            <span class="tag">${r.category}</span>
            <span class="tag">impact: ${r.operational_impact}</span>
          </div>
          <div class="saving">${rupees(r.estimated_monthly_saving)}/mo</div>
        </div>
        <div class="detail">${r.detail}</div>
        <div class="why">Why: ${r.rationale}</div>
      </div>`
    )
    .join("");
}

function renderSlabs(slabs) {
  el("slab-table").innerHTML = `<table>
    <thead><tr><th>Slab</th><th>₹/kWh</th><th>kWh</th><th>Cost</th><th>Share</th></tr></thead>
    <tbody>${slabs
      .map(
        (s) => `<tr><td>${s.slab}</td><td>${s.rate_per_kwh.toFixed(2)}</td>
          <td>${s.kwh.toLocaleString("en-IN")}</td>
          <td>${rupees(s.cost)}</td><td>${s.cost_share_pct}%</td></tr>`
      )
      .join("")}</tbody></table>`;
}

function renderAnomalies(payload) {
  if (!payload.count) {
    el("anomaly-table").innerHTML = '<p class="hint">No anomalies detected.</p>';
    return;
  }
  el("anomaly-table").innerHTML = `<p class="hint">${payload.count} flagged hours —
    showing the ten strongest.</p><table>
    <thead><tr><th>When</th><th>kWh</th><th>Expected</th><th>Method</th>
    <th>Severity</th></tr></thead><tbody>
    ${payload.anomalies
      .slice(0, 10)
      .map(
        (a) => `<tr title="${a.explanation}">
          <td>${a.timestamp.slice(0, 16).replace("T", " ")}</td>
          <td>${a.consumption_kwh.toFixed(1)}</td>
          <td>${a.expected_kwh.toFixed(1)}</td>
          <td>${a.method}</td>
          <td class="sev-${a.severity}">${a.severity}</td></tr>`
      )
      .join("")}</tbody></table>`;
}

// ---------------------------------------------------------------- flows

async function loadDataset(info) {
  state.datasetId = info.id;
  renderDataset(info);
  el("tariff-panel").classList.remove("hidden");
  const analysis = await postJson(`/api/datasets/${info.id}/analyze`, {});
  renderTariffEditor(analysis.summary.tariff.slabs);
  toast("Dataset loaded. Review the tariff, then run the analysis.");
}

async function runAnalysis() {
  if (!state.datasetId) return;
  const button = el("run-btn");
  button.disabled = true;
  button.textContent = "Running…";
  try {
    const tariff = tariffPayload();
    const optimizeBody = {
      tariff,
      allowed_hours: parseHourRanges(el("allowed-hours").value),
      include_anomalies: true,
    };
    state.lastOptimizeBody = optimizeBody;

    const [analysis, optimizeResponse, forecast, anomalies] = await Promise.all([
      postJson(`/api/datasets/${state.datasetId}/analyze`, { tariff }),
      postJson(`/api/datasets/${state.datasetId}/optimize`, optimizeBody),
      postJson(`/api/datasets/${state.datasetId}/forecast`, { horizon: 24 }),
      postJson(`/api/datasets/${state.datasetId}/anomalies`, {}),
    ]);

    const optimization = optimizeResponse.optimization;
    el("results").classList.remove("hidden");
    el("solver-badge").textContent = `solver: ${optimization.solver} · ${optimization.status}`;
    renderKpis(analysis.summary, optimization);
    renderConsumption(analysis.series, analysis.summary.tariff);
    renderSchedule(optimization.schedule);
    renderForecast(forecast);
    renderRecommendations(optimizeResponse.recommendations);
    renderSlabs(analysis.summary.slabs);
    renderAnomalies(anomalies);
    for (const note of optimization.notes || []) toast(note);
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = "Run analysis";
  }
}

async function runSimulation() {
  if (!state.datasetId) return;
  try {
    const result = await postJson(`/api/datasets/${state.datasetId}/simulate`, {
      tariff: tariffPayload(),
      from_hours: parseHourRanges(el("sim-from").value),
      to_hours: parseHourRanges(el("sim-to").value),
      share: Number(el("sim-share").value),
      tariff_multiplier: Number(el("sim-multiplier").value),
    });
    el("sim-result").innerHTML = `<div class="kpis">
      <div class="kpi good"><div class="value">${rupees(result.savings)}</div>
        <div class="label">Saving over the analysed period</div></div>
      <div class="kpi"><div class="value">${result.savings_pct.toFixed(1)}%</div>
        <div class="label">Cost change</div></div>
      <div class="kpi"><div class="value">${result.peak_reduction_kw.toFixed(1)} kW</div>
        <div class="label">Peak demand change</div></div>
      <div class="kpi"><div class="value">${Math.round(result.moved_kwh).toLocaleString(
        "en-IN"
      )} kWh</div><div class="label">Energy moved</div></div>
    </div>`;
  } catch (error) {
    toast(error.message, true);
  }
}

async function exportReport(format) {
  if (!state.datasetId) return;
  const response = await fetch(
    `/api/datasets/${state.datasetId}/report.${format}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.lastOptimizeBody || {}),
    }
  );
  if (!response.ok) {
    toast("Export failed", true);
    return;
  }
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  if (format === "html") {
    window.open(url, "_blank");
  } else {
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `energyopt-report.${format}`;
    anchor.click();
  }
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

// ---------------------------------------------------------------- wiring

el("csv-input").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  try {
    const info = await api("/api/datasets/upload", { method: "POST", body: form });
    await loadDataset(info);
  } catch (error) {
    toast(error.message, true);
  }
});

el("sample-btn").addEventListener("click", async () => {
  try {
    const info = await api("/api/datasets/sample?days=90", { method: "POST" });
    await loadDataset(info);
  } catch (error) {
    toast(error.message, true);
  }
});

el("run-btn").addEventListener("click", runAnalysis);
el("sim-btn").addEventListener("click", runSimulation);
for (const button of document.querySelectorAll("[data-export]")) {
  button.addEventListener("click", () => exportReport(button.dataset.export));
}

api("/api/health").then((health) => {
  el("solver-badge").textContent = health.wolfram_available
    ? "solver: Wolfram available"
    : "solver: CBC (Wolfram not installed)";
});

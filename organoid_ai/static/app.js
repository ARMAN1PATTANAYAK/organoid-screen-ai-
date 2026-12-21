let plateData = null;
let selectedWellId = null;
let selectedLayer = "combined";

const CLASS_BADGE = {
  HIGH_EFFICACY_LEAD: ["Lead Hit", "badge-lead"],
  MODERATE_EFFICACY: ["Moderate", "badge-mod"],
  VEHICLE_BASELINE: ["Vehicle", "badge-muted"],
  HYPEREXCITABLE_LIABILITY: ["Seizure Risk", "badge-warn"],
  NEUROTOXIC: ["Neurotoxic", "badge-tox"],
  INCONCLUSIVE_QC: ["QC Fail", "badge-tox"],
};

async function loadPlate(rerun = false) {
  const endpoint = rerun ? "/api/plate/run" : "/api/plate";
  const res = await fetch(endpoint, { method: rerun ? "POST" : "GET" });
  const payload = await res.json();
  if (!res.ok) {
    alert(payload.detail || "Unable to load plate data.");
    return;
  }
  plateData = payload;
  renderAll();
}

function renderAll() {
  if (!plateData) return;
  renderKPIs();
  renderPlateGrid();
  renderQuadrantChart();
  renderCompoundTable();
  renderAgentTrace();

  const defaultWell =
    plateData.well_assessments.find((w) => w.well_id === selectedWellId) ||
    plateData.well_assessments.find((w) => w.classification === "HIGH_EFFICACY_LEAD") ||
    plateData.well_assessments[0];
  if (defaultWell) selectWell(defaultWell.well_id);
}

function renderKPIs() {
  document.getElementById("kpi-plate").textContent = plateData.plate_id;
  document.getElementById("kpi-line").textContent = `${plateData.organoid_line} (DIV ${plateData.div_age_days})`;
  document.getElementById("kpi-zprime").textContent = plateData.z_prime_factor.toFixed(3);
  document.getElementById("kpi-qc").textContent = `${plateData.qc_pass_rate_pct}%`;
  document.getElementById("kpi-qc-sub").textContent = `${plateData.wells_recovered} well(s) auto-recovered`;

  const topLead = plateData.compound_summaries.find((c) => c.verdict.includes("ADVANCE")) || plateData.compound_summaries[0];
  if (topLead) {
    document.getElementById("kpi-lead").textContent = topLead.compound;
    document.getElementById("kpi-lead-sub").textContent = `Eff ${topLead.peak_efficacy_score}/100 @ ${topLead.peak_efficacy_dose_um} µM`;
  }
  document.getElementById("exec-summary-text").textContent = plateData.executive_summary;
}

function renderPlateGrid() {
  const container = document.getElementById("plate-grid");
  container.innerHTML = "";
  for (const w of plateData.well_assessments) {
    const [label, cls] = CLASS_BADGE[w.classification] || [w.classification, "badge-muted"];
    const card = document.createElement("div");
    card.className = `well-card ${w.well_id === selectedWellId ? "active" : ""}`;
    card.onclick = () => selectWell(w.well_id);
    card.innerHTML = `
      <div class="well-top">
        <span class="well-id">${w.well_id}</span>
        <span class="badge ${cls}">${label}</span>
      </div>
      <div class="well-comp" title="${w.compound}">${w.compound}</div>
      <div class="well-dose">${w.concentration_um} µM · QC: ${w.qc.status}</div>
      <div class="well-bars">
        <span style="color:#4ade80">Eff ${w.efficacy_score}</span>
        <span style="color:#f43f5e">Tox ${w.toxicity_score}</span>
      </div>
    `;
    container.appendChild(card);
  }
}

function selectWell(wellId) {
  selectedWellId = wellId;
  renderPlateGrid();
  const w = plateData.well_assessments.find((item) => item.well_id === wellId);
  if (!w) return;

  const [label, cls] = CLASS_BADGE[w.classification] || [w.classification, "badge-muted"];
  document.getElementById("detail-title").textContent = `Well ${w.well_id} — ${w.compound} (${w.concentration_um} µM)`;
  document.getElementById("detail-subtitle").textContent = `QC Status: ${w.qc.status} | Sharpness: ${w.qc.sharpness_score} | SNR: ${w.qc.snr_db} dB`;
  const badge = document.getElementById("detail-badge");
  badge.textContent = label;
  badge.className = `badge ${cls}`;

  const alertBox = document.getElementById("alert-box");
  if (w.cross_modal_alerts.length > 0) {
    alertBox.textContent = w.cross_modal_alerts.join(" | ");
    alertBox.className = w.cross_modal_alerts.some((a) => a.includes("CONFLICT")) ? "alert-box" : "alert-box recovered";
  } else {
    alertBox.className = "alert-box hidden";
  }

  updateOverlayImage(w);

  const m = w.morphology;
  document.getElementById("morph-metrics").innerHTML = [
    ["Diameter", `${m.organoid_diameter_um} µm`],
    ["Necrotic Core", `${(m.necrotic_core_ratio * 100).toFixed(1)}%`],
    ["Neural Rosettes", `${m.rosette_count}`],
    ["Neurite Length", `${m.neurite_length_um} µm`],
    ["Branch Points", `${m.neurite_branch_points}`],
    ["Caspase-3 Puncta", `${m.apoptosis_puncta_count}`],
  ]
    .map(([k, v]) => `<div class="metric-item"><span>${k}</span><strong>${v}</strong></div>`)
    .join("");

  if (w.mea) {
    const e = w.mea;
    document.getElementById("mea-metrics").innerHTML = [
      ["Post MFR", `${e.post_mfr_hz} Hz (${e.mfr_change_pct >= 0 ? "+" : ""}${e.mfr_change_pct}%)`],
      ["Burst Rate", `${e.post_burst_rate_bpm}/min (${e.burst_rate_change_pct >= 0 ? "+" : ""}${e.burst_rate_change_pct}%)`],
      ["Synchrony", `${e.post_synchrony} (${e.synchrony_change_pct >= 0 ? "+" : ""}${e.synchrony_change_pct}%)`],
      ["Active Elecs", `${Math.round(e.active_electrode_fraction * 16)} / 16`],
    ]
      .map(([k, v]) => `<div class="metric-item"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");
    renderRaster(e);
    renderElectrodeGrid(e.electrode_mfr_grid);
  } else {
    document.getElementById("mea-metrics").innerHTML = `<div class="metric-item" style="grid-column:span 2"><span>MEA Status</span><strong>No MEA recording attached</strong></div>`;
    renderElectrodeGrid([[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,0]]);
  }

  document.getElementById("well-narrative").textContent = w.mechanistic_summary;
}

function updateOverlayImage(w) {
  const fname = w.overlays[selectedLayer] || w.overlays.combined || w.overlays.raw;
  if (fname) {
    document.getElementById("well-image").src = `/overlays/${fname}?t=${Date.now()}`;
  }
}

function renderQuadrantChart() {
  const canvas = document.getElementById("quadrant-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  const pad = 40;
  ctx.clearRect(0, 0, W, H);

  // Axes & quadrant shading
  ctx.fillStyle = "rgba(74, 222, 128, 0.06)";
  ctx.fillRect(pad + (W - 2 * pad) * 0.55, H - pad - (H - 2 * pad) * 0.35, (W - 2 * pad) * 0.45, (H - 2 * pad) * 0.35);

  ctx.strokeStyle = "#2b3b57";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad, pad / 2);
  ctx.lineTo(pad, H - pad);
  ctx.lineTo(W - pad / 2, H - pad);
  ctx.stroke();

  // Labels
  ctx.fillStyle = "#93a4bf";
  ctx.font = "11px sans-serif";
  ctx.fillText("Efficacy Score (0–100) →", W / 2 - 55, H - 12);
  ctx.save();
  ctx.translate(14, H / 2 + 40);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Toxicity / Liability →", 0, 0);
  ctx.restore();

  const colorMap = {
    HIGH_EFFICACY_LEAD: "#4ade80",
    MODERATE_EFFICACY: "#38bdf8",
    VEHICLE_BASELINE: "#94a3b8",
    HYPEREXCITABLE_LIABILITY: "#fbbf24",
    NEUROTOXIC: "#f43f5e",
    INCONCLUSIVE_QC: "#f43f5e",
  };

  for (const w of plateData.well_assessments) {
    const x = pad + (w.efficacy_score / 100) * (W - pad * 1.6);
    const y = H - pad - (w.toxicity_score / 100) * (H - pad * 1.6);
    ctx.fillStyle = colorMap[w.classification] || "#38bdf8";
    ctx.beginPath();
    ctx.arc(x, y, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#e6edf7";
    ctx.font = "bold 10px sans-serif";
    ctx.fillText(w.well_id, x + 8, y + 3);
  }
}

function renderRaster(mea) {
  const canvas = document.getElementById("raster-canvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const midY = H / 2;
  ctx.strokeStyle = "#26344d";
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(W, midY);
  ctx.stroke();

  ctx.fillStyle = "#93a4bf";
  ctx.font = "10px sans-serif";
  ctx.fillText("Baseline (16 ch)", 6, 12);
  ctx.fillText("Post-Drug (16 ch)", 6, midY + 12);

  // Baseline spikes (top half)
  ctx.fillStyle = "#38bdf8";
  mea.raster_baseline.forEach((times, elec) => {
    const y = 16 + (elec / 16) * (midY - 22);
    for (const t of times) {
      const x = (t / 15.0) * (W - 12) + 6;
      ctx.fillRect(x, y, 1.5, 3);
    }
  });

  // Post-drug spikes (bottom half)
  ctx.fillStyle = mea.mfr_change_pct > 110 ? "#fbbf24" : "#4ade80";
  mea.raster_post.forEach((times, elec) => {
    const y = midY + 16 + (elec / 16) * (midY - 22);
    for (const t of times) {
      const x = (t / 15.0) * (W - 12) + 6;
      ctx.fillRect(x, y, 1.5, 3);
    }
  });
}

function renderElectrodeGrid(grid) {
  const container = document.getElementById("electrode-grid");
  container.innerHTML = "";
  for (const row of grid) {
    for (const val of row) {
      const cell = document.createElement("div");
      cell.className = "elec-cell";
      const norm = Math.min(1, val / 6.0);
      const r = Math.round(18 + norm * 220);
      const g = Math.round(35 + norm * 165);
      const b = Math.round(70 + (1 - norm) * 80);
      cell.style.backgroundColor = `rgb(${r}, ${g}, ${b})`;
      cell.textContent = val.toFixed(1);
      container.appendChild(cell);
    }
  }
}

function renderCompoundTable() {
  const tbody = document.querySelector("#compound-table tbody");
  tbody.innerHTML = "";
  for (const c of plateData.compound_summaries) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${c.compound}</strong></td>
      <td>${c.concentrations_tested_um.join(", ")}</td>
      <td style="color:#4ade80">${c.peak_efficacy_score}</td>
      <td style="color:#f43f5e">${c.max_toxicity_score}</td>
      <td>${c.estimated_therapeutic_window}</td>
      <td>${c.verdict}</td>
    `;
    tbody.appendChild(tr);
  }
}

function renderAgentTrace() {
  const container = document.getElementById("agent-trace");
  document.getElementById("trace-count").textContent = `${plateData.agent_trace.length} logged decisions`;
  container.innerHTML = "";
  for (const s of plateData.agent_trace) {
    const div = document.createElement("div");
    div.className = `trace-item status-${s.status}`;
    div.innerHTML = `
      <div class="trace-top">
        <span>#${s.step_index} · ${s.agent}</span>
        <span>Well ${s.well_id} · ${s.status.toUpperCase()}</span>
      </div>
      <div class="trace-obs"><strong>Obs:</strong> ${s.observation}</div>
      <div class="trace-dec"><strong>Decision:</strong> ${s.decision}</div>
    `;
    container.appendChild(div);
  }
}

// Layer tab clicks
document.getElementById("layer-tabs").addEventListener("click", (ev) => {
  const btn = ev.target.closest(".tab-btn");
  if (!btn) return;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  selectedLayer = btn.dataset.layer;
  const w = plateData?.well_assessments.find((item) => item.well_id === selectedWellId);
  if (w) updateOverlayImage(w);
});

// Buttons & Modals
document.getElementById("btn-rerun").addEventListener("click", () => loadPlate(true));
document.getElementById("btn-upload").addEventListener("click", () => document.getElementById("upload-modal").classList.remove("hidden"));
document.getElementById("close-upload").addEventListener("click", () => document.getElementById("upload-modal").classList.add("hidden"));
document.getElementById("btn-report").addEventListener("click", () => {
  if (!plateData) return;
  document.getElementById("report-content").textContent = plateData.report_markdown;
  document.getElementById("report-modal").classList.remove("hidden");
});
document.getElementById("close-report").addEventListener("click", () => document.getElementById("report-modal").classList.add("hidden"));

document.getElementById("upload-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const fd = new FormData(ev.target);
  const res = await fetch("/api/wells/upload", { method: "POST", body: fd });
  const payload = await res.json();
  if (!res.ok) {
    alert(payload.detail || "Upload failed.");
    return;
  }
  plateData = payload;
  selectedWellId = fd.get("well_id").toString().toUpperCase();
  document.getElementById("upload-modal").classList.add("hidden");
  renderAll();
});

loadPlate(false);

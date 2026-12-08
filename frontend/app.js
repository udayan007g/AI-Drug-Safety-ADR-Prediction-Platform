const state = {
  drugs: [],
  comboAdrs: [],
  lastComboPredictions: [],
};

const API = {
  drugs: (q = "") => `/api/drugs${q ? `?q=${encodeURIComponent(q)}&limit=100` : "?limit=200"}`,
  predictSingle: "/api/predict/single",
  predictCombination: "/api/predict/combination",
  predictColdStart: "/api/predict/cold-start",
  explainCombination: "/api/explain/combination",
  metrics: "/api/metrics",
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatScore(val) {
  return Number(val).toFixed(4);
}

function renderPredictionTable(predictions, options = {}) {
  const { showExplainBtn = false } = options;
  if (!predictions || predictions.length === 0) {
    return '<p class="muted">No ADR predictions returned.</p>';
  }

  const rows = predictions
    .map((item, idx) => {
      const pct = Math.max(0, Math.min(100, Number(item.score) * 100));
      const badge = item.predicted
        ? '<span class="badge badge-pred">Predicted</span>'
        : '<span class="badge badge-below">Below Threshold</span>';
      const actionCell = showExplainBtn
        ? `<td><button class="btn btn-secondary btn-sm btn-explain-row" data-adr="${escapeHtml(item.adr)}">Explain SHAP</button></td>`
        : "";
      return `
        <tr>
          <td>${idx + 1}</td>
          <td><strong>${escapeHtml(item.adr)}</strong></td>
          <td>${badge}</td>
          <td>
            <div class="score-bar-wrap">
              <div class="score-track"><div class="score-fill" style="width:${pct.toFixed(1)}%"></div></div>
              <span>${formatScore(item.score)}</span>
            </div>
          </td>
          ${actionCell}
        </tr>
      `;
    })
    .join("");

  return `
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Standardized ADR Term</th>
            <th>Threshold Status</th>
            <th>Model Association Score</th>
            ${showExplainBtn ? "<th>Explainability</th>" : ""}
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function populateSelect(selectEl, drugs, preserveValue = null) {
  const current = preserveValue || selectEl.value;
  selectEl.innerHTML = drugs
    .map(
      (d) =>
        `<option value="${escapeHtml(d.drug_id)}">${escapeHtml(d.drug_name)} (RxNorm: ${escapeHtml(d.drug_id)})</option>`
    )
    .join("");
  if (current && drugs.some((d) => String(d.drug_id) === String(current))) {
    selectEl.value = current;
  }
}

function filterDrugList(query) {
  const q = query.trim().toLowerCase();
  if (!q) return state.drugs;
  return state.drugs.filter(
    (d) =>
      d.drug_name.toLowerCase().includes(q) ||
      String(d.drug_id).toLowerCase().includes(q) ||
      (d.smiles && d.smiles.toLowerCase().includes(q))
  );
}

async function initDrugs() {
  const statusEl = document.getElementById("header-status");
  try {
    const resp = await fetch(API.drugs());
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.drugs = data.drugs || [];

    populateSelect(document.getElementById("single-drug-select"), state.drugs);
    populateSelect(document.getElementById("combo-select-a"), state.drugs);
    populateSelect(document.getElementById("combo-select-b"), state.drugs);

    const selB = document.getElementById("combo-select-b");
    if (state.drugs.length > 1) {
      selB.selectedIndex = 1;
    }

    statusEl.innerHTML = `<span class="status-dot online"></span><span>API Online • ${data.total_catalog_count ?? state.drugs.length} catalogued drugs</span>`;
  } catch (err) {
    statusEl.innerHTML = `<span class="status-dot"></span><span>API Error: ${escapeHtml(err.message)}</span>`;
  }
}

async function handlePredictSingle() {
  const drugId = document.getElementById("single-drug-select").value;
  const metaEl = document.getElementById("single-drug-meta");
  const outEl = document.getElementById("single-results");
  if (!drugId) return;

  outEl.innerHTML = '<p class="muted">Running Individual-Drug Logistic Regression inference…</p>';
  try {
    const resp = await fetch(API.predictSingle, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ drug: drugId, top_n: 20 }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

    metaEl.classList.remove("hidden");
    metaEl.innerHTML = `
      <div><strong>Drug:</strong> ${escapeHtml(data.drug_name)} (RxNorm: ${escapeHtml(data.drug_id)})</div>
      <div><strong>SMILES:</strong> <code>${escapeHtml(data.smiles)}</code></div>
      <div><strong>Fingerprint:</strong> ${data.fingerprint_bits} bits (${data.active_bits} active)</div>
      <div><strong>Model:</strong> ${escapeHtml(data.model_name)}</div>
    `;
    outEl.innerHTML = renderPredictionTable(data.predictions);
  } catch (err) {
    outEl.innerHTML = `<div class="alert-box alert-error">${escapeHtml(err.message)}</div>`;
  }
}

async function handlePredictCombination() {
  const drugA = document.getElementById("combo-select-a").value;
  const drugB = document.getElementById("combo-select-b").value;
  const metaEl = document.getElementById("combo-meta");
  const outEl = document.getElementById("combo-results");
  const adrSel = document.getElementById("shap-adr-select");
  if (!drugA || !drugB) return;

  outEl.innerHTML = '<p class="muted">Running Drug-Combination Random Forest inference…</p>';
  try {
    const resp = await fetch(API.predictCombination, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ drug_a: drugA, drug_b: drugB, top_n: 20 }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

    state.lastComboPredictions = data.predictions || [];
    adrSel.innerHTML = state.lastComboPredictions
      .map((p) => `<option value="${escapeHtml(p.adr)}">${escapeHtml(p.adr)} (${formatScore(p.score)})</option>`)
      .join("");

    metaEl.classList.remove("hidden");
    metaEl.innerHTML = `
      <div><strong>Drug A (0–1023):</strong> ${escapeHtml(data.drug_a.drug_name)} <code>${escapeHtml(data.drug_a.smiles)}</code></div>
      <div><strong>Drug B (1024–2047):</strong> ${escapeHtml(data.drug_b.drug_name)} <code>${escapeHtml(data.drug_b.smiles)}</code></div>
      <div><strong>Concatenated Vector:</strong> ${data.fingerprint_bits} bits</div>
    `;

    outEl.innerHTML = renderPredictionTable(data.predictions, { showExplainBtn: true });
    outEl.querySelectorAll(".btn-explain-row").forEach((btn) => {
      btn.addEventListener("click", () => {
        adrSel.value = btn.dataset.adr;
        handleExplainCombination(btn.dataset.adr);
      });
    });

    if (state.lastComboPredictions.length > 0) {
      await handleExplainCombination(state.lastComboPredictions[0].adr);
    }
  } catch (err) {
    outEl.innerHTML = `<div class="alert-box alert-error">${escapeHtml(err.message)}</div>`;
  }
}

function renderShapPanel(title, cssClass, bits, maxAbs) {
  const rows = bits
    .map((b) => {
      const widthPct = maxAbs > 0 ? Math.min(48, (Math.abs(b.shap_value) / maxAbs) * 48) : 0;
      const dirClass = b.shap_value >= 0 ? "pos" : "neg";
      const sign = b.shap_value >= 0 ? "+" : "";
      const activeBadge = b.bit_present
        ? '<span class="badge badge-active">bit=1</span>'
        : '<span class="badge badge-inactive">bit=0</span>';
      const frags =
        b.candidate_substructures && b.candidate_substructures.length > 0
          ? b.candidate_substructures.map((f) => `<code>${escapeHtml(f.substructure_smiles)}</code> (r=${f.radius})`).join(", ")
          : "<em>Inactive bit in molecule</em>";
      const collisionTag = b.collision_or_multi_occurrence ? " • <em>multi-env/folding</em>" : "";

      return `
        <div class="shap-row">
          <div class="shap-bit-label">bit ${b.bit_index} ${activeBadge}</div>
          <div class="shap-diverging-track" title="${escapeHtml(b.note)}">
            <div class="shap-zero-line"></div>
            <div class="shap-bar ${dirClass}" style="width:${widthPct.toFixed(1)}%"></div>
          </div>
          <div class="shap-val">${sign}${Number(b.shap_value).toFixed(4)}</div>
          <div class="shap-sub-note">vec[${b.vector_index}] • ${frags}${collisionTag}</div>
        </div>
      `;
    })
    .join("");

  return `
    <div class="shap-panel ${cssClass}">
      <h4>${escapeHtml(title)}</h4>
      ${rows}
    </div>
  `;
}

async function handleExplainCombination(explicitAdr = null) {
  const drugA = document.getElementById("combo-select-a").value;
  const drugB = document.getElementById("combo-select-b").value;
  const targetAdr = explicitAdr || document.getElementById("shap-adr-select").value;
  const shapEl = document.getElementById("shap-results");
  if (!drugA || !drugB || !targetAdr) return;

  shapEl.classList.remove("hidden");
  shapEl.innerHTML = `<p class="muted">Computing <code>shap.TreeExplainer</code> attributions for <strong>${escapeHtml(targetAdr)}</strong>…</p>`;

  try {
    const resp = await fetch(API.explainCombination, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ drug_a: drugA, drug_b: drugB, target_adr: targetAdr, top_k: 8 }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

    const exp = data.explanation;
    const allAbs = [...exp.drug_a_top_bits, ...exp.drug_b_top_bits].map((x) => Math.abs(x.shap_value));
    const maxAbs = Math.max(1e-6, ...allAbs);

    shapEl.innerHTML = `
      <h3>TreeSHAP Feature Attributions for "${escapeHtml(exp.target_adr)}"</h3>
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Model Score</div>
          <div class="kpi-val">${formatScore(exp.predicted_score)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Expected Base Value</div>
          <div class="kpi-val">${formatScore(exp.base_value)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Drug A Net SHAP (0–1023)</div>
          <div class="kpi-val">${exp.drug_a_total_shap >= 0 ? "+" : ""}${formatScore(exp.drug_a_total_shap)}</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Drug B Net SHAP (1024–2047)</div>
          <div class="kpi-val">${exp.drug_b_total_shap >= 0 ? "+" : ""}${formatScore(exp.drug_b_total_shap)}</div>
        </div>
      </div>

      <div class="shap-grid">
        ${renderShapPanel(`Drug A: ${data.drug_a.drug_name} (Bits 0–1023)`, "drug-a", exp.drug_a_top_bits, maxAbs)}
        ${renderShapPanel(`Drug B: ${data.drug_b.drug_name} (Bits 1024–2047)`, "drug-b", exp.drug_b_top_bits, maxAbs)}
      </div>

      <p class="muted" style="margin-top:12px;font-size:0.84rem;">${escapeHtml(exp.methodology_note)}</p>
    `;
  } catch (err) {
    shapEl.innerHTML = `<div class="alert-box alert-error">${escapeHtml(err.message)}</div>`;
  }
}

async function handleColdStart() {
  const smiles = document.getElementById("cold-smiles-input").value;
  const valEl = document.getElementById("cold-validation-banner");
  const outEl = document.getElementById("cold-results");

  valEl.classList.remove("hidden", "alert-success", "alert-error");
  valEl.className = "alert-box";
  valEl.textContent = "Validating SMILES with RDKit…";
  outEl.innerHTML = "";

  try {
    const resp = await fetch(API.predictColdStart, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ smiles, top_n: 20 }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      valEl.className = "alert-box alert-error";
      valEl.innerHTML = `<strong>RDKit Validation Failed (HTTP ${resp.status}):</strong> ${escapeHtml(data.detail || "Invalid SMILES")}`;
      return;
    }

    valEl.className = "alert-box alert-success";
    valEl.innerHTML = `
      <strong>Valid RDKit Structure:</strong> Canonical SMILES <code>${escapeHtml(data.canonical_smiles)}</code>
      • 1,024-bit Morgan Fingerprint (${data.active_bits} active bits)
    `;
    outEl.innerHTML = renderPredictionTable(data.predictions);
  } catch (err) {
    valEl.className = "alert-box alert-error";
    valEl.textContent = err.message;
  }
}

function renderMetricBlock(title, metricsObj) {
  if (!metricsObj) return "";
  const chartItems = [
    ["Micro F1", metricsObj.micro_f1],
    ["Macro F1", metricsObj.macro_f1],
    ["Micro Precision", metricsObj.micro_precision],
    ["Micro Recall", metricsObj.micro_recall],
    ["ROC-AUC (Micro)", metricsObj.roc_auc_micro],
    ["ROC-AUC (Macro)", metricsObj.roc_auc_macro],
    ["PR-AUC (Micro)", metricsObj.pr_auc_micro],
    ["PR-AUC (Macro)", metricsObj.pr_auc_macro],
  ];

  const bars = chartItems
    .filter(([, val]) => val !== null && val !== undefined)
    .map(([label, val]) => {
      const pct = Math.max(0, Math.min(100, Number(val) * 100));
      return `
        <div class="metric-chart-row">
          <span>${escapeHtml(label)}</span>
          <div class="score-track"><div class="score-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <strong>${Number(val).toFixed(4)}</strong>
        </div>
      `;
    })
    .join("");

  return `
    <div class="eval-card">
      <h3>${escapeHtml(title)}</h3>
      ${bars}
      <div class="muted" style="font-size:0.84rem;margin-top:10px;">
        Macro Precision: <strong>${Number(metricsObj.macro_precision ?? 0).toFixed(4)}</strong> •
        Macro Recall: <strong>${Number(metricsObj.macro_recall ?? 0).toFixed(4)}</strong> •
        Hamming Loss: <strong>${Number(metricsObj.hamming_loss ?? 0).toFixed(4)}</strong>
        ${metricsObj.test_samples !== undefined ? ` • Test Samples: <strong>${metricsObj.test_samples}</strong>` : ""}
      </div>
    </div>
  `;
}

async function loadMetrics() {
  const el = document.getElementById("evaluation-content");
  el.innerHTML = '<p class="muted">Loading verified evaluation metrics…</p>';
  try {
    const resp = await fetch(API.metrics);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

    const ds = data.datasets || {};
    const models = data.models || {};
    const evals = data.evaluations || {};

    el.innerHTML = `
      <div class="eval-grid">
        <div class="eval-card">
          <h3>Dataset Summary</h3>
          <pre style="white-space:pre-wrap;font-size:0.82rem;margin:0;">${escapeHtml(JSON.stringify(ds, null, 2))}</pre>
        </div>
        <div class="eval-card">
          <h3>Models &amp; Hyperparameters</h3>
          <pre style="white-space:pre-wrap;font-size:0.82rem;margin:0;">${escapeHtml(JSON.stringify(models, null, 2))}</pre>
        </div>
      </div>

      <div class="eval-grid">
        ${Object.entries(evals)
          .map(([key, val]) => renderMetricBlock(val.title || key, val))
          .join("")}
      </div>
    `;
  } catch (err) {
    el.innerHTML = `<div class="alert-box alert-error">Failed to load evaluation metrics: ${escapeHtml(err.message)}</div>`;
  }
}

function setupEventListeners() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.getElementById("single-drug-search").addEventListener("input", (e) => {
    populateSelect(document.getElementById("single-drug-select"), filterDrugList(e.target.value));
  });
  document.getElementById("combo-search-a").addEventListener("input", (e) => {
    populateSelect(document.getElementById("combo-select-a"), filterDrugList(e.target.value));
  });
  document.getElementById("combo-search-b").addEventListener("input", (e) => {
    populateSelect(document.getElementById("combo-select-b"), filterDrugList(e.target.value));
  });

  document.getElementById("btn-swap-drugs").addEventListener("click", () => {
    const selA = document.getElementById("combo-select-a");
    const selB = document.getElementById("combo-select-b");
    const tmp = selA.value;
    selA.value = selB.value;
    selB.value = tmp;
  });

  document.getElementById("btn-predict-single").addEventListener("click", handlePredictSingle);
  document.getElementById("btn-predict-combo").addEventListener("click", handlePredictCombination);
  document.getElementById("btn-explain-combo").addEventListener("click", () => handleExplainCombination(null));
  document.getElementById("btn-predict-cold").addEventListener("click", handleColdStart);
  document.getElementById("btn-refresh-metrics").addEventListener("click", loadMetrics);

  document.querySelectorAll(".chip[data-smiles]").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("cold-smiles-input").value = chip.dataset.smiles;
      handleColdStart();
    });
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  setupEventListeners();
  await Promise.all([initDrugs(), loadMetrics()]);
});

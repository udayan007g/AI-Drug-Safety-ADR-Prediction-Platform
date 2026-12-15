const state = {
  drugs: [],
  regimenDrugs: [],
  regimenAnalysis: null,
  selectedEdgeId: null,
  nodePositions: {},
  caseStudies: [],
  singleData: null,
  singleCompareData: null,
  comboData: null,
  comboCompareData: null,
  coldData: null,
  coldCompareData: null,
};

const API_BASE = (() => {
  const param = new URLSearchParams(window.location.search).get("api_base");
  if (param) return param.replace(/\/+$/, "");
  return (window.API_BASE_URL || "").replace(/\/+$/, "");
})();

const API = {
  drugs: (q = "") => `${API_BASE}/api/drugs${q ? `?q=${encodeURIComponent(q)}&limit=100` : "?limit=900"}`,
  predictSingle: `${API_BASE}/api/predict/single`,
  predictCombination: `${API_BASE}/api/predict/combination`,
  predictColdStart: `${API_BASE}/api/predict/cold-start`,
  explainCombination: `${API_BASE}/api/explain/combination`,
  analyzeRegimen: `${API_BASE}/api/analyze/regimen`,
  caseStudies: `${API_BASE}/api/case-studies`,
  metrics: `${API_BASE}/api/metrics`,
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

function downloadCsv(filename, rows) {
  const csv = rows.map((r) => r.map((c) => `"${String(c ?? "").replace(/"/g, '""')}"`).join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function renderMoleculeCard(title, svgMarkup, caption = "") {
  if (!svgMarkup) return "";
  return `
    <div class="mol-card">
      <h4>${escapeHtml(title)}</h4>
      <div class="mol-svg-box">${svgMarkup}</div>
      ${caption ? `<div class="muted" style="font-size:0.77rem;margin-top:6px;word-break:break-all;">${caption}</div>` : ""}
    </div>
  `;
}

function renderPredictionSvgChart(predictions, title, threshold = 0.5, comparePredictions = null, baselineLabel = "Baseline", gnnLabel = "Edge-MPNN GNN") {
  if (!predictions || predictions.length === 0) return "";
  const compareMap = new Map((comparePredictions || []).map((p) => [p.adr, Number(p.score)]));
  const isCompare = Boolean(comparePredictions && comparePredictions.length > 0);
  const top = predictions.slice(0, 10);

  const rowH = isCompare ? 38 : 30;
  const padTop = 28;
  const padBottom = 26;
  const labelW = 190;
  const barW = 340;
  const valW = isCompare ? 105 : 64;
  const totalW = labelW + barW + valW + 18;
  const totalH = padTop + top.length * rowH + padBottom;
  const threshX = labelW + threshold * barW;

  const gridTicks = [0, 0.25, 0.5, 0.75, 1.0]
    .map((t) => {
      const x = labelW + t * barW;
      return `
        <line x1="${x}" y1="${padTop - 4}" x2="${x}" y2="${totalH - padBottom}" stroke="var(--chart-grid)" stroke-width="1" />
        <text x="${x}" y="${totalH - 8}" text-anchor="middle" font-size="10.5" fill="var(--muted)">${t.toFixed(2)}</text>
      `;
    })
    .join("");

  const bars = top
    .map((item, idx) => {
      const y = padTop + idx * rowH;
      const score = Math.max(0, Math.min(1, Number(item.score)));
      const label = item.adr.length > 24 ? `${item.adr.slice(0, 22)}…` : item.adr;

      if (isCompare) {
        const gnnScore = Math.max(0, Math.min(1, compareMap.get(item.adr) ?? 0));
        const w1 = Math.max(2, score * barW);
        const w2 = Math.max(2, gnnScore * barW);
        return `
          <g>
            <text x="${labelW - 10}" y="${y + 22}" text-anchor="end" font-size="11.5" font-weight="600" fill="var(--text)">${escapeHtml(label)}</text>
            <rect x="${labelW}" y="${y + 4}" width="${barW}" height="12" rx="3" fill="var(--chart-track)" />
            <rect x="${labelW}" y="${y + 4}" width="${w1.toFixed(1)}" height="12" rx="3" fill="#2563eb" />
            <rect x="${labelW}" y="${y + 19}" width="${barW}" height="12" rx="3" fill="var(--chart-track)" />
            <rect x="${labelW}" y="${y + 19}" width="${w2.toFixed(1)}" height="12" rx="3" fill="#0d9488" />
            <text x="${labelW + barW + 8}" y="${y + 14}" font-size="10.5" font-weight="700" fill="#2563eb" font-family="ui-monospace, monospace">${score.toFixed(3)}</text>
            <text x="${labelW + barW + 52}" y="${y + 28}" font-size="10.5" font-weight="700" fill="#0d9488" font-family="ui-monospace, monospace">${gnnScore.toFixed(3)}</text>
          </g>
        `;
      }

      const w = Math.max(2, score * barW);
      const isPred = score >= threshold;
      const fill = isPred ? "url(#predGrad)" : "#94a3b8";
      return `
        <g>
          <text x="${labelW - 10}" y="${y + 18}" text-anchor="end" font-size="11.5" font-weight="600" fill="var(--text)">${escapeHtml(label)}</text>
          <rect x="${labelW}" y="${y + 5}" width="${barW}" height="18" rx="4" fill="var(--chart-track)" />
          <rect x="${labelW}" y="${y + 5}" width="${w.toFixed(1)}" height="18" rx="4" fill="${fill}" />
          <text x="${labelW + barW + 8}" y="${y + 18}" font-size="11" font-weight="700" fill="var(--text)" font-family="ui-monospace, monospace">${score.toFixed(4)}</text>
        </g>
      `;
    })
    .join("");

  const legend = isCompare
    ? `
      <span class="legend-item"><span class="legend-swatch" style="background:#2563eb"></span>${escapeHtml(baselineLabel)}</span>
      <span class="legend-item"><span class="legend-swatch" style="background:#0d9488"></span>${escapeHtml(gnnLabel)}</span>
    `
    : `
      <span class="legend-item"><span class="legend-swatch" style="background:#2563eb"></span>Predicted (&ge; ${threshold.toFixed(2)})</span>
      <span class="legend-item"><span class="legend-swatch" style="background:#94a3b8"></span>Below Threshold (&lt; ${threshold.toFixed(2)})</span>
    `;

  return `
    <div class="chart-card">
      <h4>${escapeHtml(title)}</h4>
      <div class="legend-row">${legend}</div>
      <svg class="svg-chart" viewBox="0 0 ${totalW} ${totalH}" role="img" aria-label="${escapeHtml(title)}">
        <defs>
          <linearGradient id="predGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stop-color="#3b82f6" />
            <stop offset="100%" stop-color="#0d9488" />
          </linearGradient>
        </defs>
        ${gridTicks}
        ${bars}
        <line x1="${threshX}" y1="${padTop - 6}" x2="${threshX}" y2="${totalH - padBottom}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="4 3" />
        <text x="${threshX}" y="14" text-anchor="middle" font-size="10.5" font-weight="700" fill="#d97706">Threshold ${threshold.toFixed(2)}</text>
      </svg>
    </div>
  `;
}

function renderPredictionTable(predictions, options = {}) {
  const { showExplainBtn = false, threshold = 0.5, comparePredictions = null, exportId = "" } = options;
  if (!predictions || predictions.length === 0) {
    return '<p class="muted">No ADR predictions returned.</p>';
  }

  const compareMap = new Map((comparePredictions || []).map((p) => [p.adr, Number(p.score)]));
  const isCompare = Boolean(comparePredictions && comparePredictions.length > 0);
  const predCount = predictions.filter((p) => Number(p.score) >= threshold).length;

  const rows = predictions
    .map((item, idx) => {
      const score = Number(item.score);
      const pct = Math.max(0, Math.min(100, score * 100));
      const isPred = score >= threshold;
      const badge = isPred
        ? '<span class="badge badge-pred">Predicted</span>'
        : '<span class="badge badge-below">Below Threshold</span>';

      const compareCell = isCompare
        ? (() => {
            const gnnScore = compareMap.get(item.adr) ?? 0;
            const gnnPct = Math.max(0, Math.min(100, gnnScore * 100));
            return `
              <td>
                <div class="score-bar-wrap">
                  <div class="score-track"><div class="score-fill gnn" style="width:${gnnPct.toFixed(1)}%"></div></div>
                  <span>${formatScore(gnnScore)}</span>
                </div>
              </td>
            `;
          })()
        : "";

      const actionCell = showExplainBtn
        ? `<td><button class="btn btn-secondary btn-sm btn-explain-row" data-adr="${escapeHtml(item.adr)}">Explain</button></td>`
        : "";

      return `
        <tr>
          <td>${idx + 1}</td>
          <td><strong>${escapeHtml(item.adr)}</strong></td>
          <td>${badge}</td>
          <td>
            <div class="score-bar-wrap">
              <div class="score-track"><div class="score-fill" style="width:${pct.toFixed(1)}%"></div></div>
              <span>${formatScore(score)}</span>
            </div>
          </td>
          ${compareCell}
          ${actionCell}
        </tr>
      `;
    })
    .join("");

  return `
    <div class="table-header-bar">
      <div class="muted" style="font-size:0.84rem;">
        Showing <strong>${predictions.length}</strong> ranked ADRs • <strong>${predCount}</strong> at or above threshold <code>${threshold.toFixed(2)}</code>
      </div>
      ${exportId ? `<button class="btn btn-secondary btn-sm" id="${exportId}">↓ Export CSV</button>` : ""}
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Standardized ADR Term</th>
            <th>Status</th>
            <th>${isCompare ? "Baseline Score" : "Model Score"}</th>
            ${isCompare ? "<th>Edge-MPNN GNN</th>" : ""}
            ${showExplainBtn ? "<th>Explain</th>" : ""}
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
    .map((d) => `<option value="${escapeHtml(d.drug_id)}">${escapeHtml(d.drug_name)} (RxNorm: ${escapeHtml(d.drug_id)})</option>`)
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

    populateSelect(document.getElementById("regimen-drug-select"), state.drugs);
    populateSelect(document.getElementById("single-drug-select"), state.drugs);
    populateSelect(document.getElementById("combo-select-a"), state.drugs);
    populateSelect(document.getElementById("combo-select-b"), state.drugs);

    const selB = document.getElementById("combo-select-b");
    if (state.drugs.length > 1) selB.selectedIndex = 1;

    statusEl.innerHTML = `<span class="status-dot online"></span><span>API Online • ${data.total_catalog_count ?? state.drugs.length} drugs</span>`;

    // Initialize default 3-drug clinical example in Network tab
    setRegimenFromNames(["Ibuprofen", "Lisinopril", "Furosemide"]);
    if (state.regimenDrugs.length >= 2) {
      handleAnalyzeRegimen();
    }
  } catch (err) {
    statusEl.innerHTML = `<span class="status-dot"></span><span>API Error: ${escapeHtml(err.message)}</span>`;
  }
}

function renderSingleView() {
  const data = state.singleData;
  if (!data) return;
  const comp = state.singleCompareData;
  const threshold = Number(document.getElementById("single-threshold").value);
  const outEl = document.getElementById("single-results");

  const chartTitle = comp
    ? "Top-10 ADR Comparison: Logistic Regression vs. Edge-MPNN GNN"
    : `Top-10 ADR Scores (${data.model_type === "gnn" ? "Edge-MPNN GNN" : "Logistic Regression"})`;

  outEl.innerHTML = `
    <div class="visual-split">
      ${renderMoleculeCard(data.drug_name, data.molecule_svg, `<code>${escapeHtml(data.smiles)}</code>`)}
      <div>${renderPredictionSvgChart(data.predictions, chartTitle, threshold, comp?.predictions, "Logistic Regression", "Edge-MPNN GNN")}</div>
    </div>
    ${renderPredictionTable(data.predictions, { threshold, comparePredictions: comp?.predictions, exportId: "btn-export-single" })}
  `;

  document.getElementById("btn-export-single")?.addEventListener("click", () => {
    const compMap = new Map((comp?.predictions || []).map((p) => [p.adr, p.score]));
    const rows = [["ADR", "Baseline_or_Selected_Score", ...(comp ? ["GNN_Score"] : [])]];
    data.predictions.forEach((p) => rows.push([p.adr, p.score, ...(comp ? [compMap.get(p.adr) ?? ""] : [])]));
    downloadCsv(`${data.drug_name.replace(/\W+/g, "_")}_adrs.csv`, rows);
  });
}

async function handlePredictSingle() {
  const drugId = document.getElementById("single-drug-select").value;
  const modelType = document.getElementById("single-model-select").value;
  const compare = document.getElementById("single-compare-toggle").checked;
  const metaEl = document.getElementById("single-drug-meta");
  const outEl = document.getElementById("single-results");
  if (!drugId) return;

  outEl.innerHTML = '<div class="empty-state">Running molecular inference…</div>';
  try {
    if (compare) {
      const [rBase, rGnn] = await Promise.all([
        fetch(API.predictSingle, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ drug: drugId, model_type: "baseline", top_n: 20 }) }),
        fetch(API.predictSingle, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ drug: drugId, model_type: "gnn", top_n: 30 }) }),
      ]);
      const [dBase, dGnn] = await Promise.all([rBase.json(), rGnn.json()]);
      if (!rBase.ok) throw new Error(dBase.detail || `HTTP ${rBase.status}`);
      if (!rGnn.ok) throw new Error(dGnn.detail || `HTTP ${rGnn.status}`);
      state.singleData = dBase;
      state.singleCompareData = dGnn;
    } else {
      const resp = await fetch(API.predictSingle, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ drug: drugId, model_type: modelType, top_n: 20 }) });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      state.singleData = data;
      state.singleCompareData = null;
    }

    const d = state.singleData;
    metaEl.classList.remove("hidden");
    metaEl.innerHTML = `
      <div><strong>Drug:</strong> ${escapeHtml(d.drug_name)} (RxNorm: ${escapeHtml(d.drug_id)})</div>
      <div><strong>SMILES:</strong> <code>${escapeHtml(d.smiles)}</code></div>
      <div><strong>Active Mode:</strong> ${state.singleCompareData ? "Side-by-Side (Logistic Regression + Edge-MPNN GNN)" : escapeHtml(d.model_name)}</div>
    `;
    renderSingleView();
  } catch (err) {
    outEl.innerHTML = `<div class="alert-box alert-error">${escapeHtml(err.message)}</div>`;
  }
}

function renderComboView() {
  const data = state.comboData;
  if (!data) return;
  const comp = state.comboCompareData;
  const threshold = Number(document.getElementById("combo-threshold").value);
  const outEl = document.getElementById("combo-results");
  const adrSel = document.getElementById("shap-adr-select");

  const chartTitle = comp
    ? "Top-10 Combination ADR Comparison: Random Forest vs. Edge-MPNN GNN"
    : `Top-10 Combination ADR Scores (${data.model_type === "gnn" ? "Edge-MPNN GNN" : "Random Forest"})`;

  outEl.innerHTML = `
    ${renderPredictionSvgChart(data.predictions, chartTitle, threshold, comp?.predictions, "Random Forest", "Edge-MPNN GNN")}
    ${renderPredictionTable(data.predictions, { showExplainBtn: true, threshold, comparePredictions: comp?.predictions, exportId: "btn-export-combo" })}
  `;

  outEl.querySelectorAll(".btn-explain-row").forEach((btn) => {
    btn.addEventListener("click", () => {
      adrSel.value = btn.dataset.adr;
      handleExplainCombination(btn.dataset.adr);
    });
  });

  document.getElementById("btn-export-combo")?.addEventListener("click", () => {
    const compMap = new Map((comp?.predictions || []).map((p) => [p.adr, p.score]));
    const rows = [["ADR", "Primary_Score", ...(comp ? ["GNN_Score"] : [])]];
    data.predictions.forEach((p) => rows.push([p.adr, p.score, ...(comp ? [compMap.get(p.adr) ?? ""] : [])]));
    downloadCsv(`${data.drug_a.drug_name}_${data.drug_b.drug_name}_combo_adrs.csv`.replace(/\s+/g, "_"), rows);
  });
}

async function handlePredictCombination() {
  const drugA = document.getElementById("combo-select-a").value;
  const drugB = document.getElementById("combo-select-b").value;
  const modelType = document.getElementById("combo-model-select").value;
  const compare = document.getElementById("combo-compare-toggle").checked;
  const metaEl = document.getElementById("combo-meta");
  const outEl = document.getElementById("combo-results");
  const adrSel = document.getElementById("shap-adr-select");
  if (!drugA || !drugB) return;

  outEl.innerHTML = '<div class="empty-state">Running drug-combination inference…</div>';
  try {
    if (compare) {
      const [rBase, rGnn] = await Promise.all([
        fetch(API.predictCombination, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ drug_a: drugA, drug_b: drugB, model_type: "baseline", top_n: 15 }) }),
        fetch(API.predictCombination, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ drug_a: drugA, drug_b: drugB, model_type: "gnn", top_n: 15 }) }),
      ]);
      const [dBase, dGnn] = await Promise.all([rBase.json(), rGnn.json()]);
      if (!rBase.ok) throw new Error(dBase.detail || `HTTP ${rBase.status}`);
      if (!rGnn.ok) throw new Error(dGnn.detail || `HTTP ${rGnn.status}`);
      state.comboData = dBase;
      state.comboCompareData = dGnn;
    } else {
      const resp = await fetch(API.predictCombination, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ drug_a: drugA, drug_b: drugB, model_type: modelType, top_n: 15 }) });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      state.comboData = data;
      state.comboCompareData = null;
    }

    const d = state.comboData;
    adrSel.innerHTML = d.predictions
      .map((p) => `<option value="${escapeHtml(p.adr)}">${escapeHtml(p.adr)} (${formatScore(p.score)})</option>`)
      .join("");

    metaEl.classList.remove("hidden");
    metaEl.innerHTML = `
      <div><strong>Drug A:</strong> ${escapeHtml(d.drug_a.drug_name)} <code>${escapeHtml(d.drug_a.smiles)}</code></div>
      <div><strong>Drug B:</strong> ${escapeHtml(d.drug_b.drug_name)} <code>${escapeHtml(d.drug_b.smiles)}</code></div>
      <div><strong>Active Mode:</strong> ${state.comboCompareData ? "Side-by-Side (Random Forest + Edge-MPNN GNN)" : escapeHtml(d.model_name)}</div>
    `;

    renderComboView();
    if (d.predictions.length > 0) {
      await handleExplainCombination(d.predictions[0].adr);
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
      const activeBadge = b.bit_present ? '<span class="badge badge-active">bit=1</span>' : '<span class="badge badge-inactive">bit=0</span>';
      const frags =
        b.candidate_substructures && b.candidate_substructures.length > 0
          ? b.candidate_substructures.map((f) => `<code>${escapeHtml(f.substructure_smiles)}</code> (r=${f.radius})`).join(", ")
          : "<em>Inactive bit in molecule</em>";
      const collisionTag = b.collision_or_multi_occurrence ? " • <em>multi-env/folding</em>" : "";

      return `
        <div class="shap-row" title="${escapeHtml(b.note)}">
          <div class="shap-bit-label">bit ${b.bit_index} ${activeBadge}</div>
          <div class="shap-diverging-track">
            <div class="shap-zero-line"></div>
            <div class="shap-bar ${dirClass}" style="width:${widthPct.toFixed(1)}%"></div>
          </div>
          <div class="shap-val">${sign}${Number(b.shap_value).toFixed(4)}</div>
          <div class="shap-sub-note">vec[${b.vector_index}] • ${frags}${collisionTag}</div>
        </div>
      `;
    })
    .join("");

  return `<div class="shap-panel ${cssClass}"><h4>${escapeHtml(title)}</h4>${rows}</div>`;
}

function renderGnnAtomPanel(title, cssClass, atoms, maxAbs) {
  const rows = atoms
    .map((a) => {
      const widthPct = maxAbs > 0 ? Math.min(48, (Math.abs(a.attribution) / maxAbs) * 48) : 0;
      const dirClass = a.attribution >= 0 ? "pos" : "neg";
      const sign = a.attribution >= 0 ? "+" : "";
      const tags = [a.aromatic ? "aromatic" : null, a.in_ring ? "ring" : null].filter(Boolean).join(", ");
      return `
        <div class="shap-row">
          <div class="shap-bit-label">atom #${a.atom_index} (${escapeHtml(a.symbol)})</div>
          <div class="shap-diverging-track">
            <div class="shap-zero-line"></div>
            <div class="shap-bar ${dirClass}" style="width:${widthPct.toFixed(1)}%"></div>
          </div>
          <div class="shap-val">${sign}${Number(a.attribution).toFixed(4)}</div>
          <div class="shap-sub-note">env: <code>${escapeHtml(a.neighbors_summary)}</code> • deg=${a.degree}${tags ? ` • ${tags}` : ""}</div>
        </div>
      `;
    })
    .join("");

  return `<div class="shap-panel ${cssClass}"><h4>${escapeHtml(title)}</h4>${rows}</div>`;
}

async function handleExplainCombination(explicitAdr = null) {
  const drugA = document.getElementById("combo-select-a").value;
  const drugB = document.getElementById("combo-select-b").value;
  const modelType = document.getElementById("combo-model-select").value;
  const targetAdr = explicitAdr || document.getElementById("shap-adr-select").value;
  const shapEl = document.getElementById("shap-results");
  const workspace = document.querySelector(".combo-workspace");
  if (!drugA || !drugB || !targetAdr) return;

  shapEl.classList.remove("hidden");
  workspace?.classList.add("has-explanation");
  shapEl.innerHTML = `<div class="empty-state">Computing ${modelType === "gnn" ? "GNN atom attributions" : "TreeSHAP attributions"} for <strong>${escapeHtml(targetAdr)}</strong>…</div>`;

  try {
    const resp = await fetch(API.explainCombination, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ drug_a: drugA, drug_b: drugB, target_adr: targetAdr, model_type: modelType, top_k: 8 }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

    const exp = data.explanation;
    if (modelType === "gnn") {
      const allAbs = [...exp.drug_a_top_atoms, ...exp.drug_b_top_atoms].map((x) => Math.abs(x.attribution));
      const maxAbs = Math.max(1e-6, ...allAbs);
      const absA = Math.abs(exp.drug_a_total_attribution || 0);
      const absB = Math.abs(exp.drug_b_total_attribution || 0);
      const pctA = absA + absB > 0 ? (absA / (absA + absB)) * 100 : 50;

      shapEl.innerHTML = `
        <h3>Edge-MPNN GNN Atom Attributions: "${escapeHtml(exp.target_adr)}"</h3>
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-label">GNN Score</div><div class="kpi-val">${formatScore(exp.predicted_score)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Drug A Net</div><div class="kpi-val">${exp.drug_a_total_attribution >= 0 ? "+" : ""}${formatScore(exp.drug_a_total_attribution)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Drug B Net</div><div class="kpi-val">${exp.drug_b_total_attribution >= 0 ? "+" : ""}${formatScore(exp.drug_b_total_attribution)}</div></div>
        </div>
        <div class="share-bar-wrap">
          <div style="display:flex;justify-content:space-between;font-size:0.82rem;font-weight:600;">
            <span style="color:var(--drug-a)">Drug A Share: ${pctA.toFixed(1)}%</span>
            <span style="color:var(--drug-b)">Drug B Share: ${(100 - pctA).toFixed(1)}%</span>
          </div>
          <div class="share-track"><div class="share-a" style="width:${pctA.toFixed(1)}%"></div><div class="share-b" style="width:${(100 - pctA).toFixed(1)}%"></div></div>
        </div>
        <div class="legend-row">
          <span class="legend-item"><span class="legend-swatch" style="background:#10b981"></span>Positive atom (increases score)</span>
          <span class="legend-item"><span class="legend-swatch" style="background:#ef4444"></span>Negative atom (decreases score)</span>
        </div>
        <div class="mol-pair-grid">
          ${renderMoleculeCard(`Drug A: ${data.drug_a.drug_name}`, data.drug_a_svg, "Top Gradient × Input atoms")}
          ${renderMoleculeCard(`Drug B: ${data.drug_b.drug_name}`, data.drug_b_svg, "Top Gradient × Input atoms")}
        </div>
        <div class="shap-grid">
          ${renderGnnAtomPanel(`Drug A: ${data.drug_a.drug_name}`, "drug-a", exp.drug_a_top_atoms, maxAbs)}
          ${renderGnnAtomPanel(`Drug B: ${data.drug_b.drug_name}`, "drug-b", exp.drug_b_top_atoms, maxAbs)}
        </div>
        <p class="muted" style="margin-top:10px;font-size:0.8rem;">${escapeHtml(exp.methodology_note)}</p>
      `;
      return;
    }

    const allAbs = [...exp.drug_a_top_bits, ...exp.drug_b_top_bits].map((x) => Math.abs(x.shap_value));
    const maxAbs = Math.max(1e-6, ...allAbs);
    const absA = exp.drug_a_abs_shap_sum || 0;
    const absB = exp.drug_b_abs_shap_sum || 0;
    const pctA = absA + absB > 0 ? (absA / (absA + absB)) * 100 : 50;

    shapEl.innerHTML = `
      <h3>TreeSHAP Attributions: "${escapeHtml(exp.target_adr)}"</h3>
      <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">RF Score</div><div class="kpi-val">${formatScore(exp.predicted_score)}</div></div>
        <div class="kpi-card"><div class="kpi-label">Base Value</div><div class="kpi-val">${formatScore(exp.base_value)}</div></div>
        <div class="kpi-card"><div class="kpi-label">Drug A Net</div><div class="kpi-val">${exp.drug_a_total_shap >= 0 ? "+" : ""}${formatScore(exp.drug_a_total_shap)}</div></div>
        <div class="kpi-card"><div class="kpi-label">Drug B Net</div><div class="kpi-val">${exp.drug_b_total_shap >= 0 ? "+" : ""}${formatScore(exp.drug_b_total_shap)}</div></div>
      </div>
      <div class="share-bar-wrap">
        <div style="display:flex;justify-content:space-between;font-size:0.82rem;font-weight:600;">
          <span style="color:var(--drug-a)">Drug A |SHAP| Share: ${pctA.toFixed(1)}%</span>
          <span style="color:var(--drug-b)">Drug B |SHAP| Share: ${(100 - pctA).toFixed(1)}%</span>
        </div>
        <div class="share-track"><div class="share-a" style="width:${pctA.toFixed(1)}%"></div><div class="share-b" style="width:${(100 - pctA).toFixed(1)}%"></div></div>
      </div>
      <div class="legend-row">
        <span class="legend-item"><span class="legend-swatch" style="background:#10b981"></span>Active Morgan bit center (+ score)</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#ef4444"></span>Active Morgan bit center (- score)</span>
      </div>
      <div class="mol-pair-grid">
        ${renderMoleculeCard(`Drug A: ${data.drug_a.drug_name}`, data.drug_a_svg, "Morgan bit centers highlighted")}
        ${renderMoleculeCard(`Drug B: ${data.drug_b.drug_name}`, data.drug_b_svg, "Morgan bit centers highlighted")}
      </div>
      <div class="shap-grid">
        ${renderShapPanel(`Drug A: ${data.drug_a.drug_name} (0–1023)`, "drug-a", exp.drug_a_top_bits, maxAbs)}
        ${renderShapPanel(`Drug B: ${data.drug_b.drug_name} (1024–2047)`, "drug-b", exp.drug_b_top_bits, maxAbs)}
      </div>
      <p class="muted" style="margin-top:10px;font-size:0.8rem;">${escapeHtml(exp.methodology_note)}</p>
    `;
  } catch (err) {
    shapEl.innerHTML = `<div class="alert-box alert-error">${escapeHtml(err.message)}</div>`;
  }
}

function renderColdStartView() {
  const data = state.coldData;
  if (!data) return;
  const comp = state.coldCompareData;
  const threshold = Number(document.getElementById("cold-threshold").value);
  const outEl = document.getElementById("cold-results");

  const chartTitle = comp
    ? "Top-10 Cold-Start ADR Comparison: Logistic Regression vs. Edge-MPNN GNN"
    : `Top-10 Cold-Start ADR Scores (${data.model_type === "gnn" ? "Edge-MPNN GNN" : "Logistic Regression"})`;

  outEl.innerHTML = `
    <div class="visual-split">
      ${renderMoleculeCard("RDKit Parsed Structure", data.molecule_svg, `<code>${escapeHtml(data.canonical_smiles)}</code>`)}
      <div>${renderPredictionSvgChart(data.predictions, chartTitle, threshold, comp?.predictions, "Logistic Regression", "Edge-MPNN GNN")}</div>
    </div>
    ${renderPredictionTable(data.predictions, { threshold, comparePredictions: comp?.predictions, exportId: "btn-export-cold" })}
  `;

  document.getElementById("btn-export-cold")?.addEventListener("click", () => {
    const compMap = new Map((comp?.predictions || []).map((p) => [p.adr, p.score]));
    const rows = [["ADR", "Primary_Score", ...(comp ? ["GNN_Score"] : [])]];
    data.predictions.forEach((p) => rows.push([p.adr, p.score, ...(comp ? [compMap.get(p.adr) ?? ""] : [])]));
    downloadCsv("cold_start_smiles_adrs.csv", rows);
  });
}

async function handleColdStart() {
  const smiles = document.getElementById("cold-smiles-input").value;
  const modelType = document.getElementById("cold-model-select").value;
  const compare = document.getElementById("cold-compare-toggle").checked;
  const valEl = document.getElementById("cold-validation-banner");
  const outEl = document.getElementById("cold-results");

  valEl.classList.remove("hidden", "alert-success", "alert-error");
  valEl.className = "alert-box";
  valEl.textContent = "Validating SMILES with RDKit…";
  outEl.innerHTML = "";

  try {
    if (compare) {
      const [rBase, rGnn] = await Promise.all([
        fetch(API.predictColdStart, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ smiles, model_type: "baseline", top_n: 20 }) }),
        fetch(API.predictColdStart, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ smiles, model_type: "gnn", top_n: 30 }) }),
      ]);
      const [dBase, dGnn] = await Promise.all([rBase.json(), rGnn.json()]);
      if (!rBase.ok) {
        valEl.className = "alert-box alert-error";
        valEl.innerHTML = `<strong>RDKit Validation Failed (HTTP ${rBase.status}):</strong> ${escapeHtml(dBase.detail || "Invalid SMILES")}`;
        return;
      }
      if (!rGnn.ok) throw new Error(dGnn.detail || `HTTP ${rGnn.status}`);
      state.coldData = dBase;
      state.coldCompareData = dGnn;
    } else {
      const resp = await fetch(API.predictColdStart, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ smiles, model_type: modelType, top_n: 20 }) });
      const data = await resp.json();
      if (!resp.ok) {
        valEl.className = "alert-box alert-error";
        valEl.innerHTML = `<strong>RDKit Validation Failed (HTTP ${resp.status}):</strong> ${escapeHtml(data.detail || "Invalid SMILES")}`;
        return;
      }
      state.coldData = data;
      state.coldCompareData = null;
    }

    const d = state.coldData;
    valEl.className = "alert-box alert-success";
    valEl.innerHTML = `
      <strong>Valid RDKit Structure:</strong> Canonical SMILES <code>${escapeHtml(d.canonical_smiles)}</code>
      • Active Mode: <strong>${state.coldCompareData ? "Side-by-Side (Logistic Regression + Edge-MPNN GNN)" : escapeHtml(d.model_name)}</strong>
    `;
    renderColdStartView();
  } catch (err) {
    valEl.className = "alert-box alert-error";
    valEl.textContent = err.message;
  }
}

function renderGroupedComparisonChart(title, subtitle, seriesList) {
  const validSeries = seriesList.filter((s) => s.metrics);
  if (validSeries.length === 0) return "";

  const metricDefs = [
    ["micro_f1", "Micro F1"],
    ["macro_f1", "Macro F1"],
    ["roc_auc_micro", "ROC-AUC (μ)"],
    ["roc_auc_macro", "ROC-AUC (M)"],
    ["pr_auc_micro", "PR-AUC (μ)"],
    ["pr_auc_macro", "PR-AUC (M)"],
    ["micro_precision", "Precision (μ)"],
    ["micro_recall", "Recall (μ)"],
    ["hamming_loss", "Hamming Loss"],
  ];

  const padLeft = 44;
  const padRight = 20;
  const padTop = 22;
  const padBottom = 46;
  const chartH = 210;
  const groupW = 72;
  const chartW = metricDefs.length * groupW;
  const totalW = padLeft + chartW + padRight;
  const totalH = padTop + chartH + padBottom;

  const gridLines = [0, 0.25, 0.5, 0.75, 1.0]
    .map((tick) => {
      const y = padTop + chartH - tick * chartH;
      return `
        <line x1="${padLeft}" y1="${y}" x2="${padLeft + chartW}" y2="${y}" stroke="var(--chart-grid)" stroke-width="1" />
        <text x="${padLeft - 6}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="var(--muted)">${tick.toFixed(2)}</text>
      `;
    })
    .join("");

  const nSeries = validSeries.length;
  const barW = Math.min(20, Math.floor((groupW - 18) / nSeries));

  const groupsSvg = metricDefs
    .map(([key, label], gIdx) => {
      const groupCenter = padLeft + gIdx * groupW + groupW / 2;
      const totalBarsW = nSeries * barW + (nSeries - 1) * 3;
      const startX = groupCenter - totalBarsW / 2;

      const bars = validSeries
        .map((s, sIdx) => {
          const val = Number(s.metrics[key] ?? 0);
          const clamped = Math.max(0, Math.min(1, val));
          const h = Math.max(2, clamped * chartH);
          const x = startX + sIdx * (barW + 3);
          const y = padTop + chartH - h;
          return `
            <g>
              <title>${escapeHtml(s.name)} — ${escapeHtml(label)}: ${val.toFixed(4)}</title>
              <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${h.toFixed(1)}" rx="3" fill="${s.color}" />
              <text x="${(x + barW / 2).toFixed(1)}" y="${(y - 4).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="700" fill="var(--text)">${val.toFixed(2)}</text>
            </g>
          `;
        })
        .join("");

      return `
        <g>
          ${bars}
          <text x="${groupCenter}" y="${padTop + chartH + 16}" text-anchor="middle" font-size="10.5" font-weight="600" fill="var(--text)">${escapeHtml(label)}</text>
        </g>
      `;
    })
    .join("");

  const legend = validSeries
    .map((s) => `<span class="legend-item"><span class="legend-swatch" style="background:${s.color}"></span>${escapeHtml(s.name)}</span>`)
    .join("");

  return `
    <div class="chart-card">
      <h4>${escapeHtml(title)}</h4>
      <p class="muted" style="margin:-4px 0 10px;font-size:0.84rem;">${escapeHtml(subtitle)}</p>
      <div class="legend-row">${legend}</div>
      <svg class="svg-chart" viewBox="0 0 ${totalW} ${totalH}" role="img" aria-label="${escapeHtml(title)}">
        ${gridLines}
        ${groupsSvg}
      </svg>
    </div>
  `;
}

function renderDataFunnelCard(title, counts, labelsCount, extraRows = []) {
  if (!counts) return "";
  const rows = [
    ["Raw Pharmacovigilance Rows", Number(counts.raw_rows || 0).toLocaleString()],
    ["Signal-Filtered Rows (PRR & A)", Number(counts.signal_filtered_rows || 0).toLocaleString()],
    ["Excluded Missing/Invalid SMILES", Number(counts.excluded_missing_or_invalid_smiles_rows || 0).toLocaleString()],
    ["Valid SMILES Rows", Number(counts.valid_smiles_rows || 0).toLocaleString()],
    ...extraRows,
    ["Standardized Target ADRs", String(labelsCount ?? counts.final_adr_labels ?? "")],
    ["Positive Label Assignments", Number(counts.positive_label_assignments || 0).toLocaleString()],
  ];
  return `
    <div class="eval-card">
      <h3>${escapeHtml(title)}</h3>
      <div class="kv-list">
        ${rows.map(([k, v]) => `<div class="kv-key">${escapeHtml(k)}</div><div class="kv-val">${escapeHtml(v)}</div>`).join("")}
      </div>
    </div>
  `;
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
  const isGnn = title.toLowerCase().includes("gnn");
  const bars = chartItems
    .filter(([, val]) => val !== null && val !== undefined)
    .map(([label, val]) => {
      const pct = Math.max(0, Math.min(100, Number(val) * 100));
      return `
        <div class="metric-chart-row">
          <span>${escapeHtml(label)}</span>
          <div class="score-track"><div class="score-fill ${isGnn ? "gnn" : ""}" style="width:${pct.toFixed(1)}%"></div></div>
          <strong>${Number(val).toFixed(4)}</strong>
        </div>
      `;
    })
    .join("");

  return `
    <div class="eval-card">
      <h3>${escapeHtml(title)}</h3>
      ${bars}
      <div class="muted" style="font-size:0.81rem;margin-top:10px;">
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
    const off = ds.offsides || {};
    const two = ds.twosides || {};
    const evals = data.evaluations || {};
    const bestRoc = Math.max(Number(evals.combination_pair_disjoint?.roc_auc_micro ?? 0), Number(evals.combination_gnn_pair_disjoint?.roc_auc_micro ?? 0));
    const bestPr = Math.max(Number(evals.combination_pair_disjoint?.pr_auc_micro ?? 0), Number(evals.combination_gnn_pair_disjoint?.pr_auc_micro ?? 0));

    el.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">Total Raw Records Audited</div><div class="kpi-val">${((Number(off.raw_rows || 0) + Number(two.raw_rows || 0)) / 1e6).toFixed(2)}M</div></div>
        <div class="kpi-card"><div class="kpi-label">Catalogued Valid-SMILES Drugs</div><div class="kpi-val">${Number(ds.catalog_drug_count || 0).toLocaleString()}</div></div>
        <div class="kpi-card"><div class="kpi-label">Best Pair-Disjoint ROC-AUC</div><div class="kpi-val">${bestRoc.toFixed(4)}</div></div>
        <div class="kpi-card"><div class="kpi-label">Best Pair-Disjoint PR-AUC</div><div class="kpi-val">${bestPr.toFixed(4)}</div></div>
      </div>

      ${renderGroupedComparisonChart(
        "Individual-Drug & Cold-Start Model Comparison (OFFSIDES Drug-Held-Out, n=143)",
        "Evaluated on 20% unseen held-out drugs (568 train / 143 test, 30 standardized ADR targets).",
        [
          { name: "Logistic Regression (1,024-bit Morgan)", color: "#2563eb", metrics: evals.individual_drug_held_out },
          { name: "Edge-MPNN GNN (Molecular Graph)", color: "#0d9488", metrics: evals.individual_gnn_held_out },
        ]
      )}

      ${renderGroupedComparisonChart(
        "Drug-Combination Model Comparison (TWOSIDES Leakage-Free Splits)",
        "Pair-disjoint split (9,600 train / 2,400 test) and 15% drug-held-out cold-start benchmark (8,625 train / 3,375 test).",
        [
          { name: "Random Forest (Pair-Disjoint)", color: "#2563eb", metrics: evals.combination_pair_disjoint },
          { name: "Edge-MPNN GNN (Pair-Disjoint)", color: "#0d9488", metrics: evals.combination_gnn_pair_disjoint },
          { name: "Random Forest (Drug-Held-Out)", color: "#7c3aed", metrics: evals.combination_drug_held_out },
        ]
      )}

      <div class="eval-grid">
        ${renderDataFunnelCard("OFFSIDES Single-Drug Data Funnel", off, off.final_adr_labels, [
          ["Deduplicated Drug-ADR Pairs", Number(off.deduplicated_drug_adr_pairs || 0).toLocaleString()],
          ["Final Unique Drugs (1,024-bit)", Number(off.final_drugs || 0).toLocaleString()],
        ])}
        ${renderDataFunnelCard("TWOSIDES Combination Data Funnel", two, two.final_adr_labels, [
          ["Deduplicated Unordered Pairs", Number(two.deduplicated_unique_pairs_labeled || 0).toLocaleString()],
          ["Sampled Pairs (2,048-bit)", Number(two.final_pairs || 0).toLocaleString()],
        ])}
      </div>

      <div class="eval-grid">
        ${Object.entries(evals).map(([key, val]) => renderMetricBlock(val.title || key, val)).join("")}
      </div>
    `;
  } catch (err) {
    el.innerHTML = `<div class="alert-box alert-error">Failed to load evaluation metrics: ${escapeHtml(err.message)}</div>`;
  }
}

const EDGE_COLOR_HEX = {
  red: "#ef4444",
  orange: "#f97316",
  yellow: "#eab308",
  green: "#10b981",
  grey: "#64748b",
};

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    const active = b.dataset.tab === tabName;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

function renderRegimenChips() {
  const listEl = document.getElementById("regimen-chip-list");
  const countEl = document.getElementById("regimen-count");
  countEl.textContent = String(state.regimenDrugs.length);
  if (state.regimenDrugs.length === 0) {
    listEl.innerHTML = '<span class="muted" style="font-size:0.84rem;">No medicines selected yet. Add at least 2 medicines.</span>';
    return;
  }
  listEl.innerHTML = state.regimenDrugs
    .map(
      (d) => `
      <span class="regimen-chip">
        <span>${escapeHtml(d.drug_name)} <small class="muted">(${escapeHtml(d.drug_id)})</small></span>
        <button type="button" class="btn-remove-regimen" data-id="${escapeHtml(d.drug_id)}" title="Remove">×</button>
      </span>
    `
    )
    .join("");

  listEl.querySelectorAll(".btn-remove-regimen").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.regimenDrugs = state.regimenDrugs.filter((x) => String(x.drug_id) !== String(btn.dataset.id));
      renderRegimenChips();
    });
  });
}

function addDrugToRegimen(drugObj) {
  if (!drugObj) return;
  if (state.regimenDrugs.some((d) => String(d.drug_id) === String(drugObj.drug_id))) return;
  if (state.regimenDrugs.length >= 10) return;
  state.regimenDrugs.push(drugObj);
  renderRegimenChips();
}

function setRegimenFromNames(names) {
  state.regimenDrugs = [];
  names.forEach((rawName) => {
    const q = rawName.trim().toLowerCase();
    const match = state.drugs.find((d) => d.drug_name.toLowerCase() === q) || state.drugs.find((d) => d.drug_name.toLowerCase().includes(q));
    if (match) addDrugToRegimen(match);
  });
  renderRegimenChips();
}

function getPatientContextPayload() {
  const ageRaw = document.getElementById("pt-age").value.trim();
  const renal = document.getElementById("pt-renal").value;
  const hepatic = document.getElementById("pt-hepatic").value;
  const conditions = document.getElementById("pt-conditions").value.split(",").map((s) => s.trim()).filter(Boolean);
  const allergies = document.getElementById("pt-allergies").value.split(",").map((s) => s.trim()).filter(Boolean);
  const otherMeds = document.getElementById("pt-other-meds").value.trim();
  if (!ageRaw && renal === "normal" && hepatic === "normal" && conditions.length === 0 && allergies.length === 0 && !otherMeds) {
    return null;
  }
  return {
    age: ageRaw ? Number(ageRaw) : null,
    renal_function: renal,
    hepatic_function: hepatic,
    conditions,
    allergies,
    other_meds: otherMeds || null,
  };
}

function renderEdgeInspector(edge) {
  if (!edge) return '<div class="empty-state">Click any connection line in the network graph to inspect its interaction details.</div>';
  const mech = edge.molecular_mechanism || {};
  const sb = edge.symptom_breakdown || {};
  const comboSyms = (sb.combination_associated || []).map((s) => `<span class="sym-pill">${escapeHtml(s)}</span>`).join("");
  const indivSyms = (sb.also_seen_individually || []).map((s) => `<span class="sym-pill">${escapeHtml(s)}</span>`).join("");
  const condOverlap = (sb.underlying_condition_overlap || [])
    .map((c) => `<li><strong>${escapeHtml(c.symptom)}:</strong> ${escapeHtml(c.note)}</li>`)
    .join("");
  const refs = (edge.references || [])
    .map((r) => `<li><strong>${escapeHtml(r.source)}:</strong> ${escapeHtml(r.citation)}</li>`)
    .join("");

  const rfRows = (edge.ml_predictions?.random_forest_top || []).slice(0, 4).map((p) => `${escapeHtml(p.adr)} (${Number(p.score).toFixed(2)})`).join(", ");
  const gnnRows = (edge.ml_predictions?.gnn_top || []).slice(0, 4).map((p) => `${escapeHtml(p.adr)} (${Number(p.score).toFixed(2)})`).join(", ");

  return `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:10px;flex-wrap:wrap;">
      <h3 style="margin:0;">${escapeHtml(edge.drug_a.drug_name)} + ${escapeHtml(edge.drug_b.drug_name)}</h3>
      <span class="sev-badge sev-${escapeHtml(edge.color)}">${escapeHtml(edge.severity)}</span>
    </div>
    <div class="muted" style="font-size:0.82rem;margin:6px 0 10px;">
      <strong>Interaction Type:</strong> ${escapeHtml(edge.interaction_type)}<br/>
      <strong>Evidence Tier:</strong> ${escapeHtml(edge.evidence_status)} • <strong>TWOSIDES Signals:</strong> ${edge.twosides_observed_count}
    </div>

    ${edge.emergency_warning ? `<div class="alert-box alert-error" style="margin:8px 0;"><strong>⚠️ Medical Attention Warning:</strong> ${escapeHtml(edge.emergency_warning)}</div>` : ""}

    <p style="font-size:0.88rem;margin:8px 0;">${escapeHtml(edge.scientific_explanation)}</p>

    <div class="mech-box">
      <strong>Molecular / PK-PD Mechanism (${escapeHtml(mech.adme_stage || "")}):</strong>
      <div style="margin-top:5px;"><strong>Enzyme / Pathway:</strong> ${escapeHtml(mech.enzyme_pathway || "")}</div>
      <div style="margin-top:4px;"><strong>Pharmacodynamics:</strong> ${escapeHtml(mech.pharmacodynamics || "")}</div>
      <div class="muted" style="margin-top:4px;font-size:0.79rem;">
        <strong>Covalent Bond Formed:</strong> ${mech.covalent_bond_formed ? "Yes" : "No"} — ${escapeHtml(mech.mechanism_note || "")}
      </div>
    </div>

    <div style="margin-top:10px;">
      <strong style="font-size:0.84rem;">Combination-Associated Symptoms:</strong>
      <div class="symptom-pills">${comboSyms || '<span class="muted">None prioritized</span>'}</div>
      ${indivSyms ? `<strong style="font-size:0.84rem;">Also Seen with Individual Drug(s) (OFFSIDES):</strong><div class="symptom-pills">${indivSyms}</div>` : ""}
      ${condOverlap ? `<div class="muted" style="font-size:0.79rem;margin-top:6px;"><strong>Underlying Condition Overlap:</strong><ul style="margin:4px 0 0 18px;padding:0;">${condOverlap}</ul></div>` : ""}
      <div class="muted" style="font-size:0.78rem;margin-top:4px;">${escapeHtml(sb.individual_variability_note || "")}</div>
    </div>

    <div class="mech-box">
      <strong>ML Model Screening Scores:</strong>
      <div style="font-size:0.8rem;margin-top:4px;"><strong>Random Forest:</strong> ${rfRows || "N/A"}</div>
      <div style="font-size:0.8rem;margin-top:2px;"><strong>Edge-MPNN GNN:</strong> ${gnnRows || "N/A"}</div>
    </div>

    <div style="font-size:0.82rem;margin-top:10px;">
      <strong>Supporting References:</strong>
      <ul style="margin:4px 0 8px 18px;padding:0;">${refs}</ul>
      <strong>Research &amp; Knowledge Gaps:</strong>
      <div class="muted" style="margin-top:2px;">${escapeHtml(edge.knowledge_gaps)}</div>
    </div>

    <div style="margin-top:12px;">
      <button type="button" class="btn btn-accent btn-sm" id="btn-inspect-pair-shap">Inspect Structural TreeSHAP &amp; GNN Atoms →</button>
    </div>
  `;
}

function attachNetworkInteractions(analysis) {
  const svg = document.getElementById("ddi-network-svg");
  if (!svg) return;

  const nodes = analysis.network.nodes;
  const edges = analysis.network.edges;

  svg.querySelectorAll(".net-edge").forEach((el) => {
    el.addEventListener("click", () => {
      state.selectedEdgeId = el.dataset.edgeId;
      renderNetworkView();
    });
  });

  // Allow dragging nodes smoothly inside the SVG viewBox (560 x 380)
  let draggingId = null;
  svg.querySelectorAll(".net-node").forEach((nodeEl) => {
    nodeEl.addEventListener("mousedown", (e) => {
      e.preventDefault();
      draggingId = nodeEl.dataset.nodeId;
    });
  });

  svg.addEventListener("mousemove", (e) => {
    if (!draggingId) return;
    const rect = svg.getBoundingClientRect();
    const x = Math.max(48, Math.min(512, ((e.clientX - rect.left) / rect.width) * 560));
    const y = Math.max(44, Math.min(336, ((e.clientY - rect.top) / rect.height) * 380));
    state.nodePositions[draggingId] = { x, y };

    const gNode = svg.querySelector(`.net-node[data-node-id="${CSS.escape(draggingId)}"]`);
    if (gNode) gNode.setAttribute("transform", `translate(${x.toFixed(1)}, ${y.toFixed(1)})`);

    edges.forEach((edge) => {
      if (edge.source === draggingId || edge.target === draggingId) {
        const p1 = state.nodePositions[edge.source];
        const p2 = state.nodePositions[edge.target];
        const line = svg.querySelector(`.net-edge[data-edge-id="${CSS.escape(edge.id)}"]`);
        if (line && p1 && p2) {
          line.setAttribute("x1", p1.x.toFixed(1));
          line.setAttribute("y1", p1.y.toFixed(1));
          line.setAttribute("x2", p2.x.toFixed(1));
          line.setAttribute("y2", p2.y.toFixed(1));
        }
      }
    });
  });

  window.addEventListener("mouseup", () => {
    draggingId = null;
  });

  document.getElementById("btn-inspect-pair-shap")?.addEventListener("click", () => {
    const edge = edges.find((e) => e.id === state.selectedEdgeId) || edges[0];
    if (!edge) return;
    selectDrugByQuery(document.getElementById("combo-select-a"), document.getElementById("combo-search-a"), edge.drug_a.drug_name);
    selectDrugByQuery(document.getElementById("combo-select-b"), document.getElementById("combo-search-b"), edge.drug_b.drug_name);
    switchTab("combination");
    handlePredictCombination();
  });
}

function renderNetworkView() {
  const analysis = state.regimenAnalysis;
  if (!analysis) return;
  const outEl = document.getElementById("network-results");
  const emergEl = document.getElementById("network-emergency-banner");

  const high = analysis.highest_severity_pair;
  if (high && high.emergency_warning) {
    emergEl.className = "alert-box alert-error";
    emergEl.innerHTML = `<strong>⚠️ Highest-Risk Pair (${escapeHtml(high.pair)} — ${escapeHtml(high.severity)}):</strong> ${escapeHtml(high.emergency_warning)}`;
  } else {
    emergEl.className = "hidden";
    emergEl.innerHTML = "";
  }

  const nodes = analysis.network.nodes;
  const edges = analysis.network.edges;
  if (!state.selectedEdgeId || !edges.some((e) => e.id === state.selectedEdgeId)) {
    const sorted = [...edges].sort((a, b) => (b.weight || 0) - (a.weight || 0));
    state.selectedEdgeId = sorted[0]?.id || null;
  }
  const selectedEdge = edges.find((e) => e.id === state.selectedEdgeId) || edges[0];

  // Assign default circular layout positions if missing
  const cx = 280, cy = 190, r = nodes.length <= 2 ? 140 : 128;
  nodes.forEach((n, idx) => {
    if (!state.nodePositions[n.id]) {
      const angle = (2 * Math.PI * idx) / nodes.length - Math.PI / 2;
      state.nodePositions[n.id] = { x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle) };
    }
  });

  const edgesSvg = edges
    .map((e) => {
      const p1 = state.nodePositions[e.source];
      const p2 = state.nodePositions[e.target];
      const stroke = EDGE_COLOR_HEX[e.color] || "#64748b";
      const isSelected = e.id === state.selectedEdgeId;
      const dash = e.color === "grey" ? 'stroke-dasharray="6 4"' : "";
      return `
        <line class="net-edge" data-edge-id="${escapeHtml(e.id)}"
          x1="${p1.x.toFixed(1)}" y1="${p1.y.toFixed(1)}" x2="${p2.x.toFixed(1)}" y2="${p2.y.toFixed(1)}"
          stroke="${stroke}" stroke-width="${(e.weight * (isSelected ? 1.55 : 1)).toFixed(1)}"
          stroke-opacity="${isSelected ? "1" : "0.78"}" ${dash} stroke-linecap="round" />
      `;
    })
    .join("");

  const nodesSvg = nodes
    .map((n) => {
      const pos = state.nodePositions[n.id];
      const ringColor = EDGE_COLOR_HEX[n.max_edge_color] || "#64748b";
      const label = n.drug_name.length > 16 ? `${n.drug_name.slice(0, 14)}…` : n.drug_name;
      return `
        <g class="net-node" data-node-id="${escapeHtml(n.id)}" transform="translate(${pos.x.toFixed(1)}, ${pos.y.toFixed(1)})">
          <circle r="28" fill="var(--surface-elevated)" stroke="${ringColor}" stroke-width="4" />
          <text y="4" text-anchor="middle" font-size="11" font-weight="700" fill="var(--text)">${escapeHtml(label)}</text>
          <text y="42" text-anchor="middle" font-size="9.5" fill="var(--muted)">RxNorm: ${escapeHtml(n.drug_id)}</text>
        </g>
      `;
    })
    .join("");

  const multi = analysis.multi_drug_analysis || {};
  const multiAlertsHtml = (multi.compounding_patterns || [])
    .map(
      (m) => `
      <div class="alert-box alert-error" style="margin-top:8px;">
        <strong>🚨 Multi-Drug Pattern: ${escapeHtml(m.name)}</strong> (${escapeHtml(m.matched_drugs.join(" + "))})<br/>
        <span style="font-size:0.84rem;">${escapeHtml(m.mechanism)}</span>
      </div>
    `
    )
    .join("");

  const overlapHtml = (multi.overlapping_symptoms_across_pairs || [])
    .slice(0, 6)
    .map((s) => `<span class="sym-pill">${escapeHtml(s.symptom)} (${s.pair_count} pairs)</span>`)
    .join("");

  const patientHtml = (analysis.patient_context_advisories || [])
    .map(
      (a) => `
      <div class="mech-box">
        <strong>${escapeHtml(a.factor)} — <span style="color:var(--primary)">${escapeHtml(a.impact)}</span></strong>
        <div class="muted" style="margin-top:3px;">${escapeHtml(a.explanation)}</div>
      </div>
    `
    )
    .join("");

  const pairRows = edges
    .map(
      (e) => `
      <tr style="cursor:pointer;" class="edge-table-row" data-edge-id="${escapeHtml(e.id)}">
        <td><strong>${escapeHtml(e.drug_a.drug_name)} + ${escapeHtml(e.drug_b.drug_name)}</strong></td>
        <td><span class="sev-badge sev-${escapeHtml(e.color)}">${escapeHtml(e.severity)}</span></td>
        <td>${escapeHtml(e.evidence_status)}</td>
        <td>${e.twosides_observed_count}</td>
        <td>${escapeHtml(e.symptoms.slice(0, 3).join(", "))}</td>
      </tr>
    `
    )
    .join("");

  outEl.innerHTML = `
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-label">Medicines Analyzed</div><div class="kpi-val">${analysis.drug_count}</div></div>
      <div class="kpi-card"><div class="kpi-label">Pairwise Edges</div><div class="kpi-val">${analysis.pair_count}</div></div>
      <div class="kpi-card"><div class="kpi-label">Highest Severity Pair</div><div class="kpi-val" style="font-size:0.95rem;">${escapeHtml(high?.pair || "—")} (${escapeHtml(high?.severity || "")})</div></div>
      <div class="kpi-card"><div class="kpi-label">Multi-Drug Patterns</div><div class="kpi-val">${(multi.compounding_patterns || []).length}</div></div>
    </div>

    ${multiAlertsHtml}

    <div class="network-workspace">
      <div class="network-canvas-card">
        <h3 style="margin-top:0;">Interactive Drug Interaction Network Graph</h3>
        <div class="legend-row">
          <span class="legend-item"><span class="legend-swatch" style="background:#ef4444"></span>Severe</span>
          <span class="legend-item"><span class="legend-swatch" style="background:#f97316"></span>Major</span>
          <span class="legend-item"><span class="legend-swatch" style="background:#eab308"></span>Moderate</span>
          <span class="legend-item"><span class="legend-swatch" style="background:#10b981"></span>No Significant Known</span>
          <span class="legend-item"><span class="legend-swatch" style="background:#64748b"></span>Insufficient Evidence</span>
        </div>
        <svg id="ddi-network-svg" class="network-svg" viewBox="0 0 560 380" role="img" aria-label="Drug Interaction Network Graph">
          ${edgesSvg}
          ${nodesSvg}
        </svg>
        <div class="muted" style="font-size:0.78rem;margin-top:8px;">Tip: Drag circular drug nodes to rearrange; click any edge to inspect mechanisms, symptoms, and PubMed/FDA references.</div>

        ${overlapHtml ? `<div style="margin-top:12px;"><strong style="font-size:0.84rem;">Compounding Overlapping Symptoms Across Pairs:</strong><div class="symptom-pills">${overlapHtml}</div></div>` : ""}
        ${patientHtml ? `<div style="margin-top:12px;"><strong style="font-size:0.84rem;">Patient-Specific Contextual Modifiers:</strong>${patientHtml}</div>` : ""}
        <div class="muted" style="font-size:0.78rem;margin-top:8px;">${escapeHtml(analysis.patient_uncertainty_notice)}</div>
      </div>

      <div class="edge-inspector">
        ${renderEdgeInspector(selectedEdge)}
      </div>
    </div>

    <div style="margin-top:18px;">
      <h3>All Pairwise Interactions (${edges.length})</h3>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Drug Pair</th><th>Severity</th><th>Evidence Tier</th><th>TWOSIDES Signals</th><th>Top Symptoms</th></tr></thead>
          <tbody>${pairRows}</tbody>
        </table>
      </div>
    </div>
  `;

  outEl.querySelectorAll(".edge-table-row").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.selectedEdgeId = tr.dataset.edgeId;
      renderNetworkView();
    });
  });

  attachNetworkInteractions(analysis);
}

async function handleAnalyzeRegimen() {
  const outEl = document.getElementById("network-results");
  if (state.regimenDrugs.length < 2) {
    outEl.innerHTML = '<div class="alert-box alert-error">Please add at least 2 distinct medicines to analyze interactions.</div>';
    return;
  }

  outEl.innerHTML = '<div class="empty-state">Analyzing pairwise interactions, TWOSIDES signals, ML scores, and multi-drug cascades…</div>';
  state.nodePositions = {};
  try {
    const resp = await fetch(API.analyzeRegimen, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        drugs: state.regimenDrugs.map((d) => d.drug_id),
        patient_context: getPatientContextPayload(),
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    state.regimenAnalysis = data;
    state.selectedEdgeId = null;
    renderNetworkView();
  } catch (err) {
    outEl.innerHTML = `<div class="alert-box alert-error">${escapeHtml(err.message)}</div>`;
  }
}

function renderCaseStudies(filterCat = "") {
  const pillsEl = document.getElementById("case-category-pills");
  const gridEl = document.getElementById("case-studies-grid");
  const studies = state.caseStudies || [];
  const categories = ["All", ...new Set(studies.map((c) => c.category))];

  pillsEl.innerHTML = categories
    .map(
      (cat) =>
        `<button class="chip case-cat-btn ${(!filterCat && cat === "All") || filterCat === cat ? "badge-pred" : ""}" data-cat="${cat === "All" ? "" : escapeHtml(cat)}">${escapeHtml(cat)}</button>`
    )
    .join("");

  pillsEl.querySelectorAll(".case-cat-btn").forEach((btn) => {
    btn.addEventListener("click", () => renderCaseStudies(btn.dataset.cat));
  });

  const shown = filterCat ? studies.filter((c) => c.category === filterCat) : studies;
  gridEl.innerHTML = shown
    .map((cs) => {
      const syms = (cs.symptoms || []).map((s) => `<span class="sym-pill">${escapeHtml(s)}</span>`).join("");
      const refs = (cs.references || []).map((r) => `<li><strong>${escapeHtml(r.source)}:</strong> ${escapeHtml(r.citation)}</li>`).join("");
      const mech = cs.molecular_mechanism || {};
      return `
        <article class="case-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="badge badge-subtle">${escapeHtml(cs.category)}</span>
            <span class="sev-badge sev-${escapeHtml(cs.severity_color)}">${escapeHtml(cs.severity)}</span>
          </div>
          <h3>${escapeHtml(cs.title)}</h3>
          <div style="font-size:0.84rem;"><strong>Common Use:</strong> ${escapeHtml(cs.common_use)}</div>
          <div style="font-size:0.84rem;"><strong>Documented Interaction:</strong> ${escapeHtml(cs.documented_interaction)}</div>
          <div class="mech-box" style="margin:2px 0;">
            <strong>Molecular Mechanism (${escapeHtml(mech.adme_stage || "")}):</strong>
            <div style="margin-top:3px;">${escapeHtml(mech.enzyme_pathway || "")}</div>
            <div class="muted" style="margin-top:3px;">${escapeHtml(mech.pharmacodynamics || "")}</div>
          </div>
          <div><strong style="font-size:0.82rem;">Possible Symptoms:</strong><div class="symptom-pills">${syms}</div></div>
          <div style="font-size:0.8rem;">
            <strong>Research Evidence (${escapeHtml(cs.evidence_status)}):</strong>
            <ul style="margin:4px 0 6px 18px;padding:0;">${refs}</ul>
            <strong>Knowledge Gaps:</strong> <span class="muted">${escapeHtml(cs.knowledge_gaps)}</span>
          </div>
          <div>
            <button class="btn btn-primary btn-sm btn-load-case" data-drugs="${escapeHtml(cs.drugs.join(","))}">Load into Network Graph →</button>
          </div>
        </article>
      `;
    })
    .join("");

  gridEl.querySelectorAll(".btn-load-case").forEach((btn) => {
    btn.addEventListener("click", () => {
      setRegimenFromNames(btn.dataset.drugs.split(","));
      switchTab("network");
      handleAnalyzeRegimen();
    });
  });
}

async function loadCaseStudies() {
  const gridEl = document.getElementById("case-studies-grid");
  try {
    const resp = await fetch(API.caseStudies);
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
    state.caseStudies = data.case_studies || [];
    renderCaseStudies("");
  } catch (err) {
    gridEl.innerHTML = `<div class="alert-box alert-error">Failed to load case studies: ${escapeHtml(err.message)}</div>`;
  }
}

function selectDrugByQuery(selectEl, searchEl, query) {
  const q = query.toLowerCase();
  const match = state.drugs.find((d) => d.drug_name.toLowerCase() === q) || state.drugs.find((d) => d.drug_name.toLowerCase().includes(q));
  if (!match) return false;
  searchEl.value = "";
  populateSelect(selectEl, state.drugs, match.drug_id);
  selectEl.value = match.drug_id;
  return true;
}

function setupEventListeners() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.getElementById("regimen-drug-search").addEventListener("input", (e) => {
    populateSelect(document.getElementById("regimen-drug-select"), filterDrugList(e.target.value));
  });

  document.getElementById("btn-add-regimen-drug").addEventListener("click", () => {
    const id = document.getElementById("regimen-drug-select").value;
    const match = state.drugs.find((d) => String(d.drug_id) === String(id));
    addDrugToRegimen(match);
  });

  document.getElementById("btn-analyze-regimen").addEventListener("click", handleAnalyzeRegimen);

  document.querySelectorAll(".regimen-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      setRegimenFromNames(btn.dataset.drugs.split(","));
      handleAnalyzeRegimen();
    });
  });

  const themeBtn = document.getElementById("btn-theme-toggle");
  themeBtn.addEventListener("click", () => {
    const html = document.documentElement;
    const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
    html.setAttribute("data-theme", next);
    themeBtn.textContent = next === "dark" ? "☀️ Light Mode" : "🌙 Dark Mode";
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

  document.getElementById("single-threshold").addEventListener("input", (e) => {
    document.getElementById("single-threshold-val").textContent = Number(e.target.value).toFixed(2);
    renderSingleView();
  });
  document.getElementById("combo-threshold").addEventListener("input", (e) => {
    document.getElementById("combo-threshold-val").textContent = Number(e.target.value).toFixed(2);
    renderComboView();
  });
  document.getElementById("cold-threshold").addEventListener("input", (e) => {
    document.getElementById("cold-threshold-val").textContent = Number(e.target.value).toFixed(2);
    renderColdStartView();
  });

  document.querySelectorAll(".combo-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const okA = selectDrugByQuery(document.getElementById("combo-select-a"), document.getElementById("combo-search-a"), btn.dataset.a);
      const okB = selectDrugByQuery(document.getElementById("combo-select-b"), document.getElementById("combo-search-b"), btn.dataset.b);
      if (okA && okB) handlePredictCombination();
    });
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
  await Promise.all([initDrugs(), loadCaseStudies(), loadMetrics()]);
});

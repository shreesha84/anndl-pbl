(() => {
  // Navigation tabs
  const navTabs = document.querySelectorAll(".nav-tab");
  const views = document.querySelectorAll(".view");

  // Status
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");

  // Inspect elements
  const modelSelect = document.getElementById("modelSelect");
  const distortionSelect = document.getElementById("distortionSelect");
  const dropzone = document.getElementById("dropzone");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const fileInput = document.getElementById("fileInput");
  const previewImg = document.getElementById("previewImg");
  const clearBtn = document.getElementById("clearBtn");
  const inputMeta = document.getElementById("inputMeta");
  const metaName = document.getElementById("metaName");
  const metaDims = document.getElementById("metaDims");
  const metaSize = document.getElementById("metaSize");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const compareBtn = document.getElementById("compareBtn");
  const modelCardBody = document.getElementById("modelCardBody");

  const latencyTag = document.getElementById("latencyTag");
  const outputEmpty = document.getElementById("outputEmpty");
  const errorBanner = document.getElementById("errorBanner");
  const resultsBody = document.getElementById("resultsBody");
  const verdictBadge = document.getElementById("verdictBadge");
  const verdictDesc = document.getElementById("verdictDesc");
  const probFakeVal = document.getElementById("probFakeVal");
  const probRealVal = document.getElementById("probRealVal");
  const tauLabel = document.getElementById("tauLabel");
  const tauVal = document.getElementById("tauVal");
  const thresholdFill = document.getElementById("thresholdFill");
  const thresholdTick = document.getElementById("thresholdTick");
  const thresholdMarker = document.getElementById("thresholdMarker");
  const cropStatusVal = document.getElementById("cropStatusVal");
  const conditionVal = document.getElementById("conditionVal");
  const gateBlock = document.getElementById("gateBlock");
  const gateNums = document.getElementById("gateNums");
  const gateSegDct = document.getElementById("gateSegDct");
  const gateSegClip = document.getElementById("gateSegClip");

  const evidenceGrid = document.getElementById("evidenceGrid");
  const cropImg = document.getElementById("cropImg");
  const gradcamImg = document.getElementById("gradcamImg");
  const dctImg = document.getElementById("dctImg");
  const cropFigure = document.getElementById("cropFigure");
  const gradcamFigure = document.getElementById("gradcamFigure");
  const dctFigure = document.getElementById("dctFigure");

  const compareBlock = document.getElementById("compareBlock");
  const compareCond = document.getElementById("compareCond");
  const compareTbody = document.getElementById("compareTbody");

  const historyPanel = document.getElementById("historyPanel");
  const historyStrip = document.getElementById("historyStrip");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  // Benchmarks & Figures elements
  const benchmarkTabs = document.getElementById("benchmarkTabs");
  const benchTitle = document.getElementById("benchTitle");
  const benchSub = document.getElementById("benchSub");
  const benchThead = document.getElementById("benchThead");
  const benchTbody = document.getElementById("benchTbody");
  const figuresGrid = document.getElementById("figuresGrid");

  // Lightbox
  const lightbox = document.getElementById("lightbox");
  const lightboxTitle = document.getElementById("lightboxTitle");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxClose = document.getElementById("lightboxClose");

  let selectedFile = null;
  let previewUrl = null;
  let modelsCatalog = [];
  let benchmarkTables = [];
  let sessionHistory = [];
  let benchmarksLoaded = false;

  function setStatus(state, text) {
    statusDot.className = "status-dot" + (state === "busy" ? " busy" : state === "err" ? " err" : "");
    statusText.textContent = text;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  // Tab switching
  navTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      navTabs.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      views.forEach((v) => v.classList.toggle("active", v.id === `view-${target}`));
      if ((target === "benchmarks" || target === "figures") && !benchmarksLoaded) {
        loadBenchmarksAndFigures();
      }
    });
  });

  function renderModelCard(modelKey) {
    const info = modelsCatalog.find((m) => m.key === modelKey);
    if (!info) return;
    modelCardBody.innerHTML = `
      <div><strong>${info.short_name}</strong> &mdash; ${info.summary}</div>
      <div class="model-card-grid">
        <div class="mc-stat">
          <span class="mc-stat-k">Clean DFF AUC</span>
          <span class="mc-stat-v mono">${info.clean_auc}</span>
        </div>
        <div class="mc-stat">
          <span class="mc-stat-k">Noise σ=0.05 AUC</span>
          <span class="mc-stat-v mono">${info.noise_auc}</span>
        </div>
        <div class="mc-stat">
          <span class="mc-stat-k">Kaggle 140k AUC</span>
          <span class="mc-stat-v mono">${info.kaggle_auc}</span>
        </div>
      </div>
      <p class="mc-note">${info.note}</p>
    `;
  }

  async function loadModels() {
    try {
      const res = await fetch("/api/models");
      const data = await res.json();
      modelsCatalog = data.models || [];
      modelSelect.innerHTML = "";
      modelsCatalog.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.key;
        opt.textContent = m.short_name;
        modelSelect.appendChild(opt);
      });
      if (modelsCatalog.length > 0) renderModelCard(modelsCatalog[0].key);

      distortionSelect.innerHTML = "";
      (data.distortions || []).forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.key;
        opt.textContent = d.label;
        distortionSelect.appendChild(opt);
      });
    } catch {
      setStatus("err", "API offline");
    }
  }

  function setFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    selectedFile = file;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);

    previewImg.onload = () => {
      metaDims.textContent = `${previewImg.naturalWidth} × ${previewImg.naturalHeight}`;
    };
    previewImg.src = previewUrl;
    previewImg.hidden = false;
    dropzoneEmpty.hidden = true;
    clearBtn.hidden = false;
    inputMeta.hidden = false;
    metaName.textContent = file.name || "pasted-image.png";
    metaName.title = file.name || "pasted-image.png";
    metaSize.textContent = formatBytes(file.size);
    analyzeBtn.disabled = false;
    compareBtn.disabled = false;
    errorBanner.hidden = true;
  }

  function clearFile() {
    selectedFile = null;
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    fileInput.value = "";
    previewImg.hidden = true;
    previewImg.removeAttribute("src");
    dropzoneEmpty.hidden = false;
    clearBtn.hidden = true;
    inputMeta.hidden = true;
    analyzeBtn.disabled = true;
    compareBtn.disabled = true;
    resultsBody.hidden = true;
    compareBlock.hidden = true;
    outputEmpty.hidden = false;
    latencyTag.hidden = true;
    errorBanner.hidden = true;
  }

  function renderResultPayload(data) {
    const isFake = data.is_fake;
    const cls = isFake ? "fake" : "real";
    const pctFake = (data.prob_fake * 100).toFixed(2);
    const pctReal = (data.prob_real * 100).toFixed(2);
    const tauPct = Math.max(0, Math.min(100, data.tau_val * 100));
    const probPct = Math.max(0, Math.min(100, data.prob_fake * 100));

    verdictBadge.textContent = isFake ? "SYNTHETIC" : "AUTHENTIC";
    verdictBadge.className = `verdict-badge ${cls}`;
    verdictDesc.textContent = isFake ? "Above calibrated fake threshold" : "Below calibrated fake threshold";

    probFakeVal.textContent = `${pctFake}%`;
    probFakeVal.className = `prob-value mono ${cls}`;
    probRealVal.textContent = `${pctReal}%`;
    tauVal.textContent = data.tau_val.toFixed(4);
    tauLabel.textContent = `Calibrated threshold τ = ${data.tau_val.toFixed(4)}`;

    thresholdFill.className = `threshold-fill ${cls}`;
    thresholdFill.style.width = `${probPct}%`;
    thresholdTick.style.left = `${tauPct}%`;
    thresholdMarker.className = `threshold-marker ${cls}`;
    thresholdMarker.style.left = `${probPct}%`;

    cropStatusVal.textContent = data.crop_status;
    conditionVal.textContent = data.distortion_label || "Clean";
    latencyTag.textContent = `${data.elapsed_ms} ms · ${data.device.toUpperCase()}`;
    latencyTag.hidden = false;

    if (data.alpha !== null && data.alpha !== undefined) {
      const dctPct = (data.alpha * 100).toFixed(1);
      const clipPct = ((1 - data.alpha) * 100).toFixed(1);
      gateNums.textContent = `α = ${data.alpha.toFixed(3)} (${dctPct}% DCT / ${clipPct}% CLIP)`;
      gateSegDct.style.width = `${dctPct}%`;
      gateSegClip.style.width = `${clipPct}%`;
      gateBlock.hidden = false;
    } else {
      gateBlock.hidden = true;
    }

    cropImg.src = data.crop_png_b64;
    dctImg.src = data.dct_png_b64;
    if (data.gradcam_png_b64) {
      gradcamImg.src = data.gradcam_png_b64;
      gradcamFigure.hidden = false;
      evidenceGrid.classList.add("three-up");
    } else {
      gradcamFigure.hidden = true;
      evidenceGrid.classList.remove("three-up");
    }

    outputEmpty.hidden = true;
    resultsBody.hidden = false;
  }

  function pushHistory(data, filename) {
    sessionHistory.unshift({ filename: filename || "image", data });
    if (sessionHistory.length > 8) sessionHistory.pop();
    renderHistory();
  }

  function renderHistory() {
    if (sessionHistory.length === 0) {
      historyPanel.hidden = true;
      return;
    }
    historyPanel.hidden = false;
    historyStrip.innerHTML = "";
    sessionHistory.forEach((entry) => {
      const d = entry.data;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "hist-item";
      const cls = d.is_fake ? "fake" : "real";
      btn.innerHTML = `
        <img src="${d.crop_png_b64}" alt="" />
        <div class="hist-info">
          <span class="hist-verdict ${cls}">${d.is_fake ? "SYNTHETIC" : "AUTHENTIC"} ${(d.prob_fake * 100).toFixed(1)}%</span>
          <span class="hist-meta">${d.short_name.split(" ")[0]} · ${d.distortion_label.split(" ")[0]}</span>
          <span class="hist-meta">${entry.filename}</span>
        </div>
      `;
      btn.addEventListener("click", () => renderResultPayload(d));
      historyStrip.appendChild(btn);
    });
  }

  async function runAnalysis() {
    if (!selectedFile) return;
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("model_choice", modelSelect.value);
    form.append("distortion", distortionSelect.value);

    analyzeBtn.disabled = true;
    compareBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";
    errorBanner.hidden = true;
    setStatus("busy", "Analyzing");

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Inference failed");
      renderResultPayload(data);
      pushHistory(data, selectedFile.name);
      setStatus("ready", "Ready");
    } catch (err) {
      errorBanner.textContent = err.message || "Unexpected error during analysis.";
      errorBanner.hidden = false;
      setStatus("err", "Error");
    } finally {
      analyzeBtn.disabled = !selectedFile;
      compareBtn.disabled = !selectedFile;
      analyzeBtn.textContent = "Run Analysis";
    }
  }

  async function runCompareAll() {
    if (!selectedFile) return;
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("distortion", distortionSelect.value);
    form.append("scope", "all");

    analyzeBtn.disabled = true;
    compareBtn.disabled = true;
    compareBtn.textContent = "Comparing...";
    errorBanner.hidden = true;
    setStatus("busy", "Comparing models");

    try {
      const res = await fetch("/api/compare", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Comparison failed");

      compareCond.textContent = data.distortion_label || "Clean";
      compareTbody.innerHTML = "";
      (data.results || []).forEach((r) => {
        const tr = document.createElement("tr");
        const cls = r.is_fake ? "fake" : "real";
        tr.innerHTML = `
          <td>${r.short_name}</td>
          <td><span class="mini-pill ${cls}">${r.is_fake ? "SYNTHETIC" : "AUTHENTIC"}</span></td>
          <td class="num">${(r.prob_fake * 100).toFixed(2)}%</td>
          <td class="num">${r.tau_val.toFixed(4)}</td>
          <td class="num">${r.alpha !== null && r.alpha !== undefined ? r.alpha.toFixed(3) : "—"}</td>
          <td class="num">${r.elapsed_ms} ms</td>
        `;
        compareTbody.appendChild(tr);
      });
      outputEmpty.hidden = true;
      compareBlock.hidden = false;
      setStatus("ready", "Ready");
    } catch (err) {
      errorBanner.textContent = err.message || "Unexpected error during comparison.";
      errorBanner.hidden = false;
      setStatus("err", "Error");
    } finally {
      analyzeBtn.disabled = !selectedFile;
      compareBtn.disabled = !selectedFile;
      compareBtn.textContent = "Compare All Models";
    }
  }

  // Benchmarks & Figures loading
  function isNumericCell(val) {
    return /^[-+]?\d+(\.\d+)?(%|\s*±.*)?$/.test(String(val).trim());
  }

  function renderBenchmarkTable(tableId) {
    const tbl = benchmarkTables.find((t) => t.id === tableId);
    if (!tbl) return;
    document.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("active", b.dataset.tid === tableId));
    benchTitle.textContent = tbl.title;
    benchSub.textContent = tbl.subtitle;

    const numCols = new Set();
    tbl.columns.forEach((_, idx) => {
      const sample = tbl.rows.slice(0, 5).map((r) => r[idx]).filter(Boolean);
      if (sample.length && sample.every(isNumericCell)) numCols.add(idx);
    });

    benchThead.innerHTML = `<tr>${tbl.columns
      .map((c, idx) => `<th class="${numCols.has(idx) ? "num" : ""}">${c}</th>`)
      .join("")}</tr>`;
    benchTbody.innerHTML = tbl.rows
      .map(
        (row) =>
          `<tr>${row
            .map((cell, idx) => `<td class="${numCols.has(idx) ? "num" : ""}">${cell}</td>`)
            .join("")}</tr>`
      )
      .join("");
  }

  async function loadBenchmarksAndFigures() {
    try {
      const res = await fetch("/api/benchmarks");
      const data = await res.json();
      benchmarkTables = data.tables || [];
      benchmarksLoaded = true;

      benchmarkTabs.innerHTML = "";
      benchmarkTables.forEach((t, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "subtab" + (idx === 0 ? " active" : "");
        btn.dataset.tid = t.id;
        btn.textContent = t.title.split("(")[0].trim();
        btn.addEventListener("click", () => renderBenchmarkTable(t.id));
        benchmarkTabs.appendChild(btn);
      });
      if (benchmarkTables.length > 0) renderBenchmarkTable(benchmarkTables[0].id);

      figuresGrid.innerHTML = "";
      (data.figures || []).forEach((fig) => {
        const card = document.createElement("article");
        card.className = "fig-card";
        card.innerHTML = `
          <div class="fig-img-wrap">
            <img src="${fig.url}" alt="${fig.title}" loading="lazy" />
          </div>
          <div class="fig-body">
            <h3>${fig.title}</h3>
            <p>${fig.caption}</p>
          </div>
        `;
        card.querySelector(".fig-img-wrap").addEventListener("click", () => openLightbox(fig.title, fig.url));
        figuresGrid.appendChild(card);
      });
    } catch {
      benchTitle.textContent = "Failed to load benchmark tables.";
    }
  }

  function openLightbox(title, src) {
    if (!src) return;
    lightboxTitle.textContent = title;
    lightboxImg.src = src;
    lightbox.hidden = false;
  }

  function closeLightbox() {
    lightbox.hidden = true;
  }

  // Event wiring
  modelSelect.addEventListener("change", () => renderModelCard(modelSelect.value));
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) setFile(e.target.files[0]);
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
  });
  window.addEventListener("paste", (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        setFile(item.getAsFile());
        break;
      }
    }
  });

  clearBtn.addEventListener("click", clearFile);
  clearHistoryBtn.addEventListener("click", () => {
    sessionHistory = [];
    renderHistory();
  });
  analyzeBtn.addEventListener("click", runAnalysis);
  compareBtn.addEventListener("click", runCompareAll);

  cropFigure.addEventListener("click", () => openLightbox("YuNet 224×224 Aligned Face Crop", cropImg.src));
  gradcamFigure.addEventListener("click", () => openLightbox("Live Grad-CAM Spatial Overlay (1280×7×7)", gradcamImg.src));
  dctFigure.addEventListener("click", () => openLightbox("2D Log-Magnitude DCT Spectrum (Luminance Y)", dctImg.src));
  lightboxClose.addEventListener("click", closeLightbox);
  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) closeLightbox();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !lightbox.hidden) closeLightbox();
  });

  loadModels();
})();

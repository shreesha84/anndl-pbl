(() => {
  // Navigation
  const navTabs = document.querySelectorAll(".nav-tab");
  const views = document.querySelectorAll(".view");
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");

  // Input controls
  const modelSelect = document.getElementById("modelSelect");
  const modelHint = document.getElementById("modelHint");
  const distortionSelect = document.getElementById("distortionSelect");
  const dropzone = document.getElementById("dropzone");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const fileInput = document.getElementById("fileInput");
  const previewImg = document.getElementById("previewImg");
  const clearBtn = document.getElementById("clearBtn");
  const samplesGrid = document.getElementById("samplesGrid");
  const inputMeta = document.getElementById("inputMeta");
  const metaName = document.getElementById("metaName");
  const metaDims = document.getElementById("metaDims");
  const metaSize = document.getElementById("metaSize");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const compareBtn = document.getElementById("compareBtn");
  const stressBtn = document.getElementById("stressBtn");
  const modelCardBody = document.getElementById("modelCardBody");

  // Output elements
  const latencyTag = document.getElementById("latencyTag");
  const outputEmpty = document.getElementById("outputEmpty");
  const errorBanner = document.getElementById("errorBanner");
  const resultsBody = document.getElementById("resultsBody");
  const gaugeArc = document.getElementById("gaugeArc");
  const gaugeTauTick = document.getElementById("gaugeTauTick");
  const gaugePct = document.getElementById("gaugePct");
  const tauLabel = document.getElementById("tauLabel");
  const verdictBadge = document.getElementById("verdictBadge");
  const verdictDesc = document.getElementById("verdictDesc");
  const probRealVal = document.getElementById("probRealVal");
  const tauVal = document.getElementById("tauVal");
  const cropStatusVal = document.getElementById("cropStatusVal");
  const conditionVal = document.getElementById("conditionVal");
  const gateBlock = document.getElementById("gateBlock");
  const gateNums = document.getElementById("gateNums");
  const gateSegDct = document.getElementById("gateSegDct");
  const gateSegClip = document.getElementById("gateSegClip");

  // Optical viewport elements
  const vpButtons = document.querySelectorAll(".vp-btn");
  const vpGradcamBtn = document.getElementById("vpGradcamBtn");
  const vpZoomBtn = document.getElementById("vpZoomBtn");
  const splitCanvas = document.getElementById("splitCanvas");
  const splitBaseImg = document.getElementById("splitBaseImg");
  const splitTopImg = document.getElementById("splitTopImg");
  const splitOverlay = document.getElementById("splitOverlay");
  const splitHandle = document.getElementById("splitHandle");
  const splitRange = document.getElementById("splitRange");
  const splitRightTag = document.getElementById("splitRightTag");
  const splitLayerSelect = document.getElementById("splitLayerSelect");
  const splitControlWrap = document.getElementById("splitControlWrap");

  const blendCanvas = document.getElementById("blendCanvas");
  const blendBaseImg = document.getElementById("blendBaseImg");
  const blendHeatImg = document.getElementById("blendHeatImg");
  const opacityControlWrap = document.getElementById("opacityControlWrap");
  const opacitySlider = document.getElementById("opacitySlider");
  const opacityVal = document.getElementById("opacityVal");

  const singleCanvas = document.getElementById("singleCanvas");
  const singleImg = document.getElementById("singleImg");
  const singleTag = document.getElementById("singleTag");
  const dctInfoWrap = document.getElementById("dctInfoWrap");
  const dctInfoText = document.getElementById("dctInfoText");

  // Stress test, compare, history
  const stressBlock = document.getElementById("stressBlock");
  const stressModelName = document.getElementById("stressModelName");
  const stressChartWrap = document.getElementById("stressChartWrap");
  const compareBlock = document.getElementById("compareBlock");
  const compareCond = document.getElementById("compareCond");
  const compareTbody = document.getElementById("compareTbody");
  const historyPanel = document.getElementById("historyPanel");
  const historyStrip = document.getElementById("historyStrip");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");

  // Benchmarks & figures
  const logoChartLegend = document.getElementById("logoChartLegend");
  const logoChartWrap = document.getElementById("logoChartWrap");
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

  const ARC_LEN = Math.PI * 80; // 251.327

  let selectedFile = null;
  let previewUrl = null;
  let modelsCatalog = [];
  let benchmarkTables = [];
  let sessionHistory = [];
  let benchmarksLoaded = false;
  let currentResult = null;
  let currentVpMode = "split";

  function setStatus(state, text) {
    statusDot.className = "status-dot" + (state === "busy" ? " busy" : state === "err" ? " err" : "");
    statusText.textContent = text;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  // Navigation switching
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
        <div class="mc-stat"><span class="mc-stat-k">Clean DFF AUC</span><span class="mc-stat-v mono">${info.clean_auc}</span></div>
        <div class="mc-stat"><span class="mc-stat-k">Noise σ=0.05 AUC</span><span class="mc-stat-v mono">${info.noise_auc}</span></div>
        <div class="mc-stat"><span class="mc-stat-k">Kaggle 140k AUC</span><span class="mc-stat-v mono">${info.kaggle_auc}</span></div>
      </div>
      <p class="mc-note">${info.note}</p>
    `;
  }

  async function loadSampleIntoInput(sample, tileEl) {
    document.querySelectorAll(".sample-tile").forEach((t) => t.classList.remove("selected"));
    tileEl.classList.add("selected");
    try {
      const res = await fetch(sample.url);
      const blob = await res.blob();
      const file = new File([blob], sample.filename, { type: "image/png" });
      setFile(file);
      tileEl.classList.add("selected");
      await runAnalysis();
    } catch {
      errorBanner.textContent = "Could not load built-in sample image.";
      errorBanner.hidden = false;
    }
  }

  async function loadModels() {
    try {
      const res = await fetch("/api/models");
      if (!res.ok) throw new Error("Checkpoint list unavailable");
      const data = await res.json();
      modelsCatalog = data.models || [];
      modelSelect.innerHTML = "";
      modelSelect.disabled = modelsCatalog.length === 0;
      modelHint.textContent = modelsCatalog.length
        ? `${modelsCatalog.length} checkpoint(s) available`
        : "No checkpoints found. Place a supported .pt file in the checkpoints folder and refresh.";
      if (!modelsCatalog.length) modelSelect.add(new Option("No checkpoints available", ""));
      modelsCatalog.forEach((m) => {
        const opt = document.createElement("option");
        opt.value = m.key;
        opt.textContent = m.short_name;
        modelSelect.appendChild(opt);
      });
      // Default to Dual-Branch Robust if user wants instant offline demo, or keep E9-full first
      if (modelsCatalog.length > 0) renderModelCard(modelsCatalog[0].key);

      distortionSelect.innerHTML = "";
      (data.distortions || []).forEach((d) => {
        const opt = document.createElement("option");
        opt.value = d.key;
        opt.textContent = d.label;
        distortionSelect.appendChild(opt);
      });

      samplesGrid.innerHTML = "";
      (data.samples || []).forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "sample-tile";
        const gtCls = s.ground_truth === "Authentic" ? "real" : "fake";
        btn.innerHTML = `
          <img src="${s.url}" alt="${s.label}" />
          <span class="sample-tile-lbl">${s.label}</span>
          <span class="sample-tile-gt ${gtCls}">${s.ground_truth}</span>
        `;
        btn.addEventListener("click", () => loadSampleIntoInput(s, btn));
        samplesGrid.appendChild(btn);
      });
    } catch {
      modelSelect.disabled = true;
      modelHint.textContent = "Could not load checkpoints. Restart the app and refresh this page.";
      setStatus("err", "API offline");
    }
  }

  function setFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/") && !(file.type === "" && /\.(png|jpe?g|webp)$/i.test(file.name))) {
      errorBanner.textContent = "Please choose a PNG, JPEG, or WebP image.";
      errorBanner.hidden = false;
      return;
    }
    document.querySelectorAll(".sample-tile").forEach((tile) => tile.classList.remove("selected"));
    selectedFile = file;
    dropzone.classList.add("has-file");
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
    updateActionButtons();
    errorBanner.hidden = true;
  }

  function clearFile() {
    selectedFile = null;
    dropzone.classList.remove("has-file");
    currentResult = null;
    document.querySelectorAll(".sample-tile").forEach((t) => t.classList.remove("selected"));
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
    stressBtn.disabled = true;
    resultsBody.hidden = true;
    compareBlock.hidden = true;
    stressBlock.hidden = true;
    outputEmpty.hidden = false;
    latencyTag.hidden = true;
    errorBanner.hidden = true;
  }

  // Arc Gauge update
  function updateGauge(probFake, tau, isFake) {
    const cls = isFake ? "fake" : "real";
    const clamped = Math.max(0, Math.min(1, probFake));
    const offset = ARC_LEN * (1 - clamped);
    gaugeArc.style.strokeDashoffset = offset.toFixed(2);
    gaugeArc.setAttribute("class", `gauge-arc ${cls}`);
    gaugePct.textContent = `${(clamped * 100).toFixed(1)}%`;
    gaugePct.setAttribute("class", `gauge-pct mono ${cls}`);
    tauLabel.textContent = `τ = ${tau.toFixed(3)}`;

    // Place radial tick mark at tau on semicircle centered at (100, 104), radius 80
    const theta = Math.PI * (1 - Math.max(0.01, Math.min(0.99, tau)));
    const rIn = 70;
    const rOut = 90;
    const cx = 100;
    const cy = 104;
    gaugeTauTick.setAttribute("x1", (cx + rIn * Math.cos(theta)).toFixed(1));
    gaugeTauTick.setAttribute("y1", (cy - rIn * Math.sin(theta)).toFixed(1));
    gaugeTauTick.setAttribute("x2", (cx + rOut * Math.cos(theta)).toFixed(1));
    gaugeTauTick.setAttribute("y2", (cy - rOut * Math.sin(theta)).toFixed(1));
  }

  // Viewport layer helpers
  function updateSplitPosition(pct) {
    splitOverlay.style.clipPath = `inset(0 0 0 ${pct}%)`;
    splitHandle.style.left = `${pct}%`;
  }

  function updateSplitRightLayer() {
    if (!currentResult) return;
    const val = splitLayerSelect.value;
    if (val === "gradcam" && currentResult.gradcam_png_b64) {
      splitTopImg.src = currentResult.gradcam_png_b64;
      splitRightTag.textContent = "Live Grad-CAM";
    } else if (val === "dct_cb") {
      splitTopImg.src = currentResult.dct_cb_png_b64;
      splitRightTag.textContent = "2D DCT (Cb)";
    } else if (val === "dct_cr") {
      splitTopImg.src = currentResult.dct_cr_png_b64;
      splitRightTag.textContent = "2D DCT (Cr)";
    } else {
      splitTopImg.src = currentResult.dct_y_png_b64;
      splitRightTag.textContent = "2D DCT (Y)";
    }
  }

  function setViewportMode(mode) {
    if (!currentResult) return;
    if (mode === "gradcam" && !currentResult.gradcam_heat_png_b64) mode = "split";
    currentVpMode = mode;
    vpButtons.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));

    splitCanvas.hidden = mode !== "split";
    blendCanvas.hidden = mode !== "gradcam";
    singleCanvas.hidden = !mode.startsWith("dct_");

    splitControlWrap.hidden = mode !== "split";
    opacityControlWrap.hidden = mode !== "gradcam";
    dctInfoWrap.hidden = !mode.startsWith("dct_");

    if (mode === "split") {
      updateSplitRightLayer();
    } else if (mode === "dct_y") {
      singleImg.src = currentResult.dct_y_png_b64;
      singleTag.textContent = "2D Log-DCT · Y (Luminance)";
      dctInfoText.textContent = "Luminance (Y) orthonormal 2D DCT-II log-magnitude spectrum";
    } else if (mode === "dct_cb") {
      singleImg.src = currentResult.dct_cb_png_b64;
      singleTag.textContent = "2D Log-DCT · Cb (Blue Chroma)";
      dctInfoText.textContent = "Blue chroma (Cb) 2D DCT — captures generator chroma anomalies";
    } else if (mode === "dct_cr") {
      singleImg.src = currentResult.dct_cr_png_b64;
      singleTag.textContent = "2D Log-DCT · Cr (Red Chroma)";
      dctInfoText.textContent = "Red chroma (Cr) 2D DCT — captures generator chroma anomalies";
    }
  }

  function renderResultPayload(data) {
    currentResult = data;
    const isFake = data.is_fake;
    const cls = isFake ? "fake" : "real";

    updateGauge(data.prob_fake, data.tau_val, isFake);
    verdictBadge.textContent = isFake ? "SYNTHETIC" : "AUTHENTIC";
    verdictBadge.className = `verdict-badge ${cls}`;
    verdictDesc.textContent = isFake ? "Above calibrated threshold" : "Below calibrated threshold";

    probRealVal.textContent = `${(data.prob_real * 100).toFixed(2)}%`;
    tauVal.textContent = data.tau_val.toFixed(4);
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

    // Configure optical viewport layers
    splitBaseImg.src = data.crop_png_b64;
    blendBaseImg.src = data.crop_png_b64;
    const hasGc = Boolean(data.gradcam_png_b64 && data.gradcam_heat_png_b64);
    vpGradcamBtn.hidden = !hasGc;
    const gcOpt = splitLayerSelect.querySelector('option[value="gradcam"]');
    if (gcOpt) gcOpt.hidden = !hasGc;

    if (hasGc) {
      blendHeatImg.src = data.gradcam_heat_png_b64;
      blendHeatImg.style.opacity = String(Number(opacitySlider.value) / 100);
      splitLayerSelect.value = "gradcam";
    } else {
      splitLayerSelect.value = "dct_y";
    }

    setViewportMode("split");
    updateSplitPosition(Number(splitRange.value));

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
          <span class="hist-meta">${d.short_name.split("—")[0].trim()}</span>
          <span class="hist-meta">${entry.filename}</span>
        </div>
      `;
      btn.addEventListener("click", () => renderResultPayload(d));
      historyStrip.appendChild(btn);
    });
  }

  function updateActionButtons(busy = false) {
    const disabled = busy || !selectedFile || !modelSelect.value;
    analyzeBtn.disabled = disabled;
    compareBtn.disabled = disabled;
    stressBtn.disabled = disabled;
  }

  function setBusy(busy, label) {
    updateActionButtons(busy);
    setStatus(busy ? "busy" : "ready", label);
  }

  async function runAnalysis() {
    if (!selectedFile || !modelSelect.value) return;
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("model_choice", modelSelect.value);
    form.append("distortion", distortionSelect.value);

    errorBanner.hidden = true;
    setBusy(true, "Analyzing");
    analyzeBtn.textContent = "Analyzing...";
    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Inference failed");
      renderResultPayload(data);
      pushHistory(data, selectedFile.name);
      setBusy(false, "Ready");
    } catch (err) {
      errorBanner.textContent = err.message || "Unexpected error during analysis.";
      errorBanner.hidden = false;
      setBusy(false, "Error");
      setStatus("err", "Error");
    } finally {
      analyzeBtn.textContent = "Run Analysis";
    }
  }

  async function runCompareAll() {
    if (!selectedFile) return;
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("distortion", distortionSelect.value);
    form.append("scope", "all");

    errorBanner.hidden = true;
    setBusy(true, "Comparing models");
    compareBtn.textContent = "Comparing...";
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
      setBusy(false, "Ready");
    } catch (err) {
      errorBanner.textContent = err.message || "Comparison failed.";
      errorBanner.hidden = false;
      setBusy(false, "Error");
      setStatus("err", "Error");
    } finally {
      compareBtn.textContent = "Compare All";
    }
  }

  function renderStressSvg(points) {
    const W = 520, H = 155, padL = 44, padR = 24, padT = 18, padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const tau = points[0] ? points[0].tau_val : 0.5;
    const tauY = padT + plotH * (1 - tau);

    const coords = points.map((pt, i) => {
      const x = padL + (plotW * i) / Math.max(1, points.length - 1);
      const y = padT + plotH * (1 - pt.prob_fake);
      return { ...pt, x, y };
    });
    const pathD = coords.map((c, i) => `${i === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`).join(" ");

    const gridLines = [0, 0.5, 1].map((v) => {
      const y = (padT + plotH * (1 - v)).toFixed(1);
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>
              <text x="${padL - 8}" y="${Number(y) + 4}" text-anchor="end" font-size="10" fill="#64748b" font-family="JetBrains Mono, monospace">${v.toFixed(1)}</text>`;
    }).join("");

    const dots = coords.map((c) => {
      const col = c.is_fake ? "#dc2626" : "#059669";
      return `
        <circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="5" fill="#ffffff" stroke="${col}" stroke-width="2.5"/>
        <text x="${c.x.toFixed(1)}" y="${(c.y - 9).toFixed(1)}" text-anchor="middle" font-size="10.5" font-weight="600" fill="${col}" font-family="JetBrains Mono, monospace">${(c.prob_fake * 100).toFixed(1)}%</text>
        <text x="${c.x.toFixed(1)}" y="${H - 8}" text-anchor="middle" font-size="10.5" fill="#475569">${c.label}</text>
      `;
    }).join("");

    stressChartWrap.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
        ${gridLines}
        <line x1="${padL}" y1="${tauY.toFixed(1)}" x2="${W - padR}" y2="${tauY.toFixed(1)}" stroke="#0f172a" stroke-width="1.2" stroke-dasharray="4 4"/>
        <text x="${W - padR}" y="${(tauY - 4).toFixed(1)}" text-anchor="end" font-size="9.5" fill="#475569" font-family="JetBrains Mono, monospace">τ=${tau.toFixed(2)}</text>
        <path d="${pathD}" fill="none" stroke="#2563eb" stroke-width="2.2"/>
        ${dots}
      </svg>
    `;
  }

  async function runStressTest() {
    if (!selectedFile || !modelSelect.value) return;
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("model_choice", modelSelect.value);

    errorBanner.hidden = true;
    setBusy(true, "Running stress test");
    stressBtn.textContent = "Testing...";
    try {
      const res = await fetch("/api/stress-test", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Stress test failed");
      stressModelName.textContent = data.short_name;
      renderStressSvg(data.points || []);
      outputEmpty.hidden = true;
      stressBlock.hidden = false;
      setBusy(false, "Ready");
    } catch (err) {
      errorBanner.textContent = err.message || "Stress test failed.";
      errorBanner.hidden = false;
      setBusy(false, "Error");
      setStatus("err", "Error");
    } finally {
      stressBtn.textContent = "4-Level Curve";
    }
  }

  // Benchmarks: E3 Grouped Bar Chart (SVG) + Heatmap Matrix
  function renderLogoBarChart(logoTable) {
    if (!logoTable || !logoTable.rows.length) return;
    const folds = ["inpainting", "insight", "text2img"];
    const foldLabels = { inpainting: "Inpainting (SD)", insight: "Insight (Face-Swap)", text2img: "Text2Img (SD v1.5)" };
    const modelOrder = [
      { key: "efficientnet_b0", label: "EffNet-B0", color: "#94a3b8" },
      { key: "dual_branch", label: "Dual-Branch", color: "#f59e0b" },
      { key: "clip_vit_l14", label: "Frozen CLIP", color: "#6366f1" },
      { key: "e9_full", label: "Hybrid Robust", color: "#0d9488" },
      { key: "e9_b", label: "Hybrid Clean (#1)", color: "#2563eb" },
    ];

    logoChartLegend.innerHTML = modelOrder
      .map((m) => `<span class="legend-item"><i class="legend-dot" style="background:${m.color}"></i>${m.label}</span>`)
      .join("");

    const lookup = {};
    logoTable.rows.forEach((r) => {
      lookup[`${r[0]}|${r[1]}`] = parseFloat(r[3]);
    });

    const W = 820, H = 220, padL = 48, padR = 20, padT = 22, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const minY = 0.80, maxY = 1.00;
    const groupW = plotW / folds.length;
    const barW = 28;
    const barGap = 8;

    const yTicks = [0.80, 0.85, 0.90, 0.95, 1.00].map((v) => {
      const y = (padT + plotH * (1 - (v - minY) / (maxY - minY))).toFixed(1);
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e2e8f0" stroke-width="1"/>
              <text x="${padL - 8}" y="${Number(y) + 4}" text-anchor="end" font-size="10.5" fill="#64748b" font-family="JetBrains Mono, monospace">${v.toFixed(2)}</text>`;
    }).join("");

    let barsSvg = "";
    folds.forEach((fold, fi) => {
      const gx = padL + fi * groupW + (groupW - (modelOrder.length * barW + (modelOrder.length - 1) * barGap)) / 2;
      modelOrder.forEach((m, mi) => {
        const val = lookup[`${fold}|${m.key}`];
        if (!val) return;
        const frac = Math.max(0.02, (val - minY) / (maxY - minY));
        const bh = frac * plotH;
        const bx = gx + mi * (barW + barGap);
        const by = padT + plotH - bh;
        barsSvg += `
          <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW}" height="${bh.toFixed(1)}" rx="3" fill="${m.color}"/>
          <text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 5).toFixed(1)}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#0f172a" font-family="JetBrains Mono, monospace">${val.toFixed(3).slice(1)}</text>
        `;
      });
      const labelX = padL + fi * groupW + groupW / 2;
      barsSvg += `<text x="${labelX.toFixed(1)}" y="${H - 10}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">${foldLabels[fold]}</text>`;
    });

    logoChartWrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:240px;display:block;">${yTicks}${barsSvg}</svg>`;
  }

  function isNumericCell(val) {
    return /^[-+]?\d+(\.\d+)?(%|\s*±.*)?$/.test(String(val).trim());
  }

  function heatmapClass(tableId, colIdx, cellVal) {
    if (tableId !== "distortions" || colIdx === 0) return "";
    const n = parseFloat(cellVal);
    if (Number.isNaN(n)) return "";
    if (n >= 0.97) return " hm-high";
    if (n >= 0.85) return " hm-mid";
    return " hm-low";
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
            .map((cell, idx) => {
              const hm = heatmapClass(tableId, idx, cell);
              return `<td class="${(numCols.has(idx) ? "num" : "") + hm}">${cell}</td>`;
            })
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

      const logoTbl = benchmarkTables.find((t) => t.id === "e3_logo");
      renderLogoBarChart(logoTbl);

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
          <div class="fig-img-wrap"><img src="${fig.url}" alt="${fig.title}" loading="lazy" /></div>
          <div class="fig-body"><h3>${fig.title}</h3><p>${fig.caption}</p></div>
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

  function closeLightbox() { lightbox.hidden = true; }

  // Event bindings
  modelSelect.addEventListener("change", () => renderModelCard(modelSelect.value));
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) setFile(e.target.files[0]);
  });
  let dragDepth = 0;
  const isFileDrag = (e) => Array.from(e.dataTransfer?.types || []).includes("Files");
  window.addEventListener("dragover", (e) => {
    if (isFileDrag(e)) e.preventDefault();
  });
  window.addEventListener("drop", (e) => {
    if (isFileDrag(e)) e.preventDefault();
    dragDepth = 0;
    dropzone.classList.remove("dragover");
  });
  dropzone.addEventListener("dragenter", (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    dragDepth += 1;
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragover", (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  });
  dropzone.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) dropzone.classList.remove("dragover");
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    dropzone.classList.remove("dragover");
    if (e.dataTransfer?.files.length) setFile(e.dataTransfer.files[0]);
  });
  window.addEventListener("paste", (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) { setFile(item.getAsFile()); break; }
    }
  });

  clearBtn.addEventListener("click", clearFile);
  clearHistoryBtn.addEventListener("click", () => { sessionHistory = []; renderHistory(); });
  analyzeBtn.addEventListener("click", runAnalysis);
  compareBtn.addEventListener("click", runCompareAll);
  stressBtn.addEventListener("click", runStressTest);

  vpButtons.forEach((btn) => btn.addEventListener("click", () => setViewportMode(btn.dataset.mode)));
  splitRange.addEventListener("input", () => updateSplitPosition(Number(splitRange.value)));
  splitLayerSelect.addEventListener("change", updateSplitRightLayer);
  opacitySlider.addEventListener("input", () => {
    const v = Number(opacitySlider.value);
    opacityVal.textContent = `${v}%`;
    blendHeatImg.style.opacity = String(v / 100);
  });
  vpZoomBtn.addEventListener("click", () => {
    if (!currentResult) return;
    if (currentVpMode === "dct_y") openLightbox("2D Log-DCT Spectrum · Y (Luminance)", currentResult.dct_y_png_b64);
    else if (currentVpMode === "dct_cb") openLightbox("2D Log-DCT Spectrum · Cb (Blue Chroma)", currentResult.dct_cb_png_b64);
    else if (currentVpMode === "dct_cr") openLightbox("2D Log-DCT Spectrum · Cr (Red Chroma)", currentResult.dct_cr_png_b64);
    else if (currentVpMode === "gradcam" && currentResult.gradcam_png_b64) openLightbox("Live Grad-CAM Overlay (1280×7×7)", currentResult.gradcam_png_b64);
    else openLightbox("YuNet 224×224 Aligned Face Crop", currentResult.crop_png_b64);
  });

  lightboxClose.addEventListener("click", closeLightbox);
  lightbox.addEventListener("click", (e) => { if (e.target === lightbox) closeLightbox(); });
  window.addEventListener("keydown", (e) => { if (e.key === "Escape" && !lightbox.hidden) closeLightbox(); });

  loadModels();
})();

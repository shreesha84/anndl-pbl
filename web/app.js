(() => {
  const modelSelect = document.getElementById("modelSelect");
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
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
  const deviceVal = document.getElementById("deviceVal");
  const gateBlock = document.getElementById("gateBlock");
  const gateNums = document.getElementById("gateNums");
  const gateSegDct = document.getElementById("gateSegDct");
  const gateSegClip = document.getElementById("gateSegClip");
  const cropImg = document.getElementById("cropImg");
  const dctImg = document.getElementById("dctImg");
  const cropFigure = document.getElementById("cropFigure");
  const dctFigure = document.getElementById("dctFigure");

  const lightbox = document.getElementById("lightbox");
  const lightboxTitle = document.getElementById("lightboxTitle");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxClose = document.getElementById("lightboxClose");

  let selectedFile = null;
  let previewUrl = null;
  let modelsCatalog = [];

  function setStatus(state, text) {
    statusDot.className = "status-dot" + (state === "busy" ? " busy" : state === "err" ? " err" : "");
    statusText.textContent = text;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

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
          <span class="mc-stat-k">Severe Noise AUC</span>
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
      if (modelsCatalog.length > 0) {
        renderModelCard(modelsCatalog[0].key);
      }
    } catch (err) {
      setStatus("err", "API unreachable");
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
    resultsBody.hidden = true;
    outputEmpty.hidden = false;
    latencyTag.hidden = true;
    errorBanner.hidden = true;
  }

  async function runAnalysis() {
    if (!selectedFile) return;
    const modelKey = modelSelect.value;
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("model_choice", modelKey);

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";
    errorBanner.hidden = true;
    setStatus("busy", "Analyzing");

    try {
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Inference failed");
      }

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
      deviceVal.textContent = data.device.toUpperCase();
      latencyTag.textContent = `${data.elapsed_ms} ms`;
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

      outputEmpty.hidden = true;
      resultsBody.hidden = false;
      setStatus("ready", "Ready");
    } catch (err) {
      errorBanner.textContent = err.message || "Unexpected error during analysis.";
      errorBanner.hidden = false;
      setStatus("err", "Error");
    } finally {
      analyzeBtn.disabled = !selectedFile;
      analyzeBtn.textContent = "Run Analysis";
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

  // Events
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
  analyzeBtn.addEventListener("click", runAnalysis);
  cropFigure.addEventListener("click", () => openLightbox("YuNet 224×224 Aligned Face Crop", cropImg.src));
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

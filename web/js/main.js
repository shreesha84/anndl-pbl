// Deepfake Forensic Inspector — Main ES module controller.
// Strictly plain JS, safe textContent rendering, zero invented metrics.

import {
  el,
  clear,
  setText,
  prefersReducedMotion,
  formatBytes,
  formatPct,
  formatNum,
  readableModel,
  readableColumn,
  readableDistortion,
  isDemoMode,
  trapFocus,
  makeVerdictIcon,
  createDemoResult,
} from "./utils.js";
import {
  renderStressCurve,
  renderCollapseExplorer,
  renderLogoDotPlot,
  renderMethodologyDiagram,
} from "./charts.js";

const SAMPLE_DCT_MAP = {
  "/static/samples/sample_real_wiki.png": "/static/samples/sample_real_wiki_dct_y.png",
  "/static/samples/sample_fake_inpainting.png": "/static/samples/sample_fake_inpainting_dct_y.png",
  "/static/samples/sample_fake_insight.png": "/static/samples/sample_fake_insight_dct_y.png",
  "/static/samples/sample_fake_text2img.png": "/static/samples/sample_fake_text2img_dct_y.png",
};

const state = {
  demo: isDemoMode(),
  models: [],
  distortions: [],
  samples: [],
  benchmarks: null,
  activeTableId: null,
  file: null,
  fileName: "",
  previewUrl: "",
  activeSampleUrl: "",
  result: null,
  viewMode: "split", // split | crop | gradcam | dct
  dctChannel: "y",   // y | cb | cr | rgb
  revealTimer: null,
  revealRaf: null,
  slowTimer: null,
  history: [],
  lightboxList: [],
  lightboxIdx: 0,
  lightboxReleaseTrap: null,
  busy: false,
};

const $ = (id) => document.getElementById(id);

function setStatus(kind, text) {
  const dot = $("statusDot");
  const lbl = $("statusText");
  if (dot) {
    dot.className = "status-dot" + (kind === "busy" ? " busy" : kind === "err" ? " err" : "");
  }
  setText(lbl, text);
}

function showSystemBanner(msg) {
  const b = $("systemBanner");
  if (!b) return;
  clear(b);
  b.appendChild(el("strong", { text: "Status: " }));
  b.appendChild(document.createTextNode(msg));
  b.hidden = false;
}

function hideSystemBanner() {
  const b = $("systemBanner");
  if (b) b.hidden = true;
}

function showError(msg) {
  const box = $("errorBanner");
  if (!box) return;
  setText(box, msg);
  box.hidden = false;
}

function clearError() {
  const box = $("errorBanner");
  if (!box) return;
  box.hidden = true;
  setText(box, "");
}

// ============================================================================
// Navigation with View Transitions fallback
// ============================================================================
function switchTab(tabId) {
  const doSwitch = () => {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabId;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${tabId}`);
    });
  };
  if (document.startViewTransition && !prefersReducedMotion()) {
    document.startViewTransition(doSwitch);
  } else {
    doSwitch();
  }
}

// ============================================================================
// Idle viewer sweep (Signature moment 1)
// ============================================================================
function updateIdleSweep() {
  const stage = $("idleStage");
  if (!stage) return;
  const shouldPause =
    document.hidden ||
    !!state.file ||
    !!state.result ||
    prefersReducedMotion();
  stage.classList.toggle("paused", shouldPause);
}

// ============================================================================
// File & Sample loading
// ============================================================================
function cancelReveal() {
  if (state.revealTimer) {
    clearTimeout(state.revealTimer);
    state.revealTimer = null;
  }
  if (state.revealRaf) {
    cancelAnimationFrame(state.revealRaf);
    state.revealRaf = null;
  }
}

function setActionButtonsEnabled(enabled) {
  const analyzeBtn = $("analyzeBtn");
  const compareBtn = $("compareBtn");
  const stressBtn = $("stressBtn");
  const hasModels = state.models.length > 0 || state.demo;
  const canRun = enabled && hasModels && !state.busy;
  if (analyzeBtn) analyzeBtn.disabled = !canRun;
  if (compareBtn) compareBtn.disabled = !canRun;
  if (stressBtn) stressBtn.disabled = !canRun;
}

function loadSelectedFile(file, label, sampleUrl = "") {
  cancelReveal();
  clearError();
  if (state.previewUrl && state.previewUrl.startsWith("blob:")) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.file = file;
  state.fileName = label || file.name || "Uploaded image";
  state.activeSampleUrl = sampleUrl;
  state.previewUrl = URL.createObjectURL(file);
  state.result = null;

  $("dropEmpty").hidden = true;
  $("dropPreview").hidden = false;
  $("previewImg").src = state.previewUrl;
  setText($("metaName"), state.fileName);
  setText($("metaDetail"), formatBytes(file.size));
  $("clearBtn").hidden = false;

  // Highlight matching sample tile
  document.querySelectorAll(".sample-tile").forEach((t) => {
    t.classList.toggle("selected", Boolean(sampleUrl && t.dataset.url === sampleUrl));
  });

  // Show user's image in viewer, hide idle sweep and verdict until analyzed
  $("idleStage").hidden = true;
  $("viewerControls").hidden = true;
  $("viewerSubbar").hidden = true;
  $("splitCanvas").hidden = true;
  $("singleCanvas").hidden = false;
  $("blendCanvas").hidden = true;
  const sImg = $("singleImg");
  sImg.src = state.previewUrl;
  sImg.classList.remove("spectrum");
  setText($("singleTag"), "Input image");

  $("verdictBody").hidden = true;
  $("emptyVerdict").hidden = false;

  updateIdleSweep();
  setActionButtonsEnabled(true);
}

function clearSelection() {
  cancelReveal();
  clearError();
  if (state.previewUrl && state.previewUrl.startsWith("blob:")) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.file = null;
  state.fileName = "";
  state.previewUrl = "";
  state.activeSampleUrl = "";
  state.result = null;

  $("dropEmpty").hidden = false;
  $("dropPreview").hidden = true;
  $("clearBtn").hidden = true;
  $("fileInput").value = "";
  document.querySelectorAll(".sample-tile").forEach((t) => t.classList.remove("selected"));

  $("singleCanvas").hidden = true;
  $("splitCanvas").hidden = true;
  $("blendCanvas").hidden = true;
  $("viewerControls").hidden = true;
  $("viewerSubbar").hidden = true;
  $("idleStage").hidden = false;

  $("verdictBody").hidden = true;
  $("emptyVerdict").hidden = false;

  updateIdleSweep();
  setActionButtonsEnabled(false);
}

async function selectSample(sample) {
  try {
    setStatus("busy", "Loading sample…");
    const res = await fetch(sample.url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    const file = new File([blob], sample.filename || `${sample.id}.png`, { type: blob.type || "image/png" });
    loadSelectedFile(file, sample.label, sample.url);
    setStatus("ok", "Sample ready");
  } catch (err) {
    setStatus("err", "Load failed");
    showError(`Could not load sample image: ${err.message}`);
  }
}

// ============================================================================
// Model notes & metadata
// ============================================================================
function updateModelNotes() {
  const sel = $("modelSelect");
  if (!sel) return;
  const model = state.models.find((m) => m.key === sel.value);
  if (!model) return;
  setText($("modelSummary"), model.summary || "");
  setText($("statClean"), model.clean_auc != null && model.clean_auc !== "" ? String(model.clean_auc) : "--");
  setText($("statNoise"), model.noise_auc != null && model.noise_auc !== "" ? String(model.noise_auc) : "--");
  setText($("statKaggle"), model.kaggle_auc != null && model.kaggle_auc !== "" ? String(model.kaggle_auc) : "--");
  setText($("modelNoteText"), model.note || "");
}

// ============================================================================
// Viewer layer management (Signature moment 4)
// ============================================================================
function imgSrcFromB64(b64) {
  if (!b64) return "";
  const s = String(b64);
  return s.startsWith("data:") ? s : `data:image/png;base64,${s}`;
}

function getDctLayer(res) {
  if (!res) return { src: "", label: "DCT" };
  if (res.demo_dct_url) return { src: res.demo_dct_url, label: "DCT Y" };
  if (state.dctChannel === "cb" && res.dct_cb_png_b64) {
    return { src: imgSrcFromB64(res.dct_cb_png_b64), label: "DCT Cb" };
  }
  if (state.dctChannel === "cr" && res.dct_cr_png_b64) {
    return { src: imgSrcFromB64(res.dct_cr_png_b64), label: "DCT Cr" };
  }
  if (state.dctChannel === "rgb" && res.dct_png_b64) {
    return { src: imgSrcFromB64(res.dct_png_b64), label: "DCT RGB" };
  }
  return { src: imgSrcFromB64(res.dct_y_png_b64 || res.dct_png_b64), label: "DCT Y" };
}

function hasGradCam(res) {
  return Boolean(res && res.gradcam_png_b64);
}

function setSplitPosition(pct) {
  const clamped = Math.max(0, Math.min(100, Number(pct)));
  const ov = $("splitOverlay");
  const handle = $("splitHandle");
  const range = $("splitRange");
  if (ov) ov.style.clipPath = `inset(0 0 0 ${clamped}%)`;
  if (handle) handle.style.left = `${clamped}%`;
  if (range && Number(range.value) !== clamped) range.value = String(clamped);
}

function applyViewerMode(mode) {
  const res = state.result;
  if (!res) return;
  const gradAvailable = hasGradCam(res);
  if (mode === "gradcam" && !gradAvailable) mode = "dct";
  state.viewMode = mode;

  document.querySelectorAll(".vp-btn[data-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
    if (btn.dataset.mode === "gradcam") {
      btn.hidden = !gradAvailable;
    }
  });

  const cropSrc = res.demo_crop_url || imgSrcFromB64(res.crop_png_b64) || state.previewUrl;
  const dct = getDctLayer(res);
  const gradSrc = imgSrcFromB64(res.gradcam_png_b64);
  const gradHeatSrc = imgSrcFromB64(res.gradcam_heat_png_b64);

  const splitCanvas = $("splitCanvas");
  const singleCanvas = $("singleCanvas");
  const blendCanvas = $("blendCanvas");
  const dctCtl = $("dctCtlGroup");
  const gradCtl = $("gradCtlGroup");

  dctCtl.hidden = !(mode === "dct" || (mode === "split" && !gradAvailable));
  gradCtl.hidden = !(mode === "gradcam" && gradAvailable);
  $("viewerSubbar").hidden = dctCtl.hidden && gradCtl.hidden;

  if (mode === "split") {
    splitCanvas.hidden = false;
    singleCanvas.hidden = true;
    blendCanvas.hidden = true;
    const baseImg = $("splitBaseImg");
    const overImg = $("splitOverImg");
    baseImg.src = cropSrc;
    baseImg.classList.remove("spectrum");
    if (gradAvailable) {
      overImg.src = gradSrc;
      overImg.classList.remove("spectrum");
      setText($("splitTagLeft"), "Face crop");
      setText($("splitTagRight"), "Grad-CAM");
    } else {
      overImg.src = dct.src;
      overImg.classList.add("spectrum");
      setText($("splitTagLeft"), "Face crop");
      setText($("splitTagRight"), dct.label);
    }
  } else if (mode === "crop") {
    splitCanvas.hidden = true;
    blendCanvas.hidden = true;
    singleCanvas.hidden = false;
    const img = $("singleImg");
    img.src = cropSrc;
    img.classList.remove("spectrum");
    setText($("singleTag"), "Aligned crop");
  } else if (mode === "dct") {
    splitCanvas.hidden = true;
    blendCanvas.hidden = true;
    singleCanvas.hidden = false;
    const img = $("singleImg");
    img.src = dct.src;
    img.classList.add("spectrum");
    setText($("singleTag"), dct.label);
  } else if (mode === "gradcam" && gradAvailable) {
    splitCanvas.hidden = true;
    singleCanvas.hidden = true;
    blendCanvas.hidden = false;
    $("blendBaseImg").src = cropSrc;
    $("blendHeatImg").src = gradHeatSrc || gradSrc;
    const op = Number($("gradOpacity").value || 55) / 100;
    $("blendHeatImg").style.opacity = String(op);
  }
}

// ============================================================================
// Analyzing scan overlay (Signature moment 2)
// ============================================================================
function startScanOverlay() {
  const ov = $("scanOverlay");
  const msg = $("scanMessage");
  if (ov) ov.hidden = false;
  if (msg) msg.hidden = true;
  if (state.slowTimer) clearTimeout(state.slowTimer);
  state.slowTimer = window.setTimeout(() => {
    if (state.busy && msg) {
      setText(msg, "First run of a hybrid model downloads CLIP weights. This can take a while.");
      msg.hidden = false;
    }
  }, 8000);
}

function stopScanOverlay() {
  if (state.slowTimer) {
    clearTimeout(state.slowTimer);
    state.slowTimer = null;
  }
  const ov = $("scanOverlay");
  if (ov) ov.hidden = true;
}

// ============================================================================
// Result reveal sequence (~900ms, interruptible) (Signature moment 3)
// ============================================================================
function renderResult(res, instant = false) {
  cancelReveal();
  state.result = res;

  $("idleStage").hidden = true;
  $("viewerControls").hidden = false;
  $("emptyVerdict").hidden = true;
  $("verdictBody").hidden = false;

  const isFake = Boolean(res.is_fake);
  const probPct = Number(res.prob_fake) * 100;
  const tauPct = Number(res.tau_val ?? 0.5) * 100;

  // Prepare viewer in split mode
  applyViewerMode("split");

  // Prepare verdict word + icon (never color alone)
  const wordRow = $("verdictWordRow");
  wordRow.className = `verdict-word-row ${isFake ? "fake" : "real"}`;
  clear($("verdictIconWrap"));
  $("verdictIconWrap").appendChild(makeVerdictIcon(isFake, 28));
  setText($("verdictWord"), isFake ? "Synthetic" : "Authentic");

  // Probability scale tau line
  $("probTauLine").style.left = `${Math.max(0, Math.min(100, tauPct))}%`;
  setText($("probTauAxis"), `Threshold τ ${Number(res.tau_val ?? 0.5).toFixed(3)}`);

  const marker = $("probMarker");
  marker.className = `prob-marker ${isFake ? "fake" : "real"}`;

  // Gate α bar (shown for hybrid models only, hidden for CNNs)
  const gateBlock = $("gateBlock");
  const hasAlpha = res.alpha !== null && res.alpha !== undefined && Number.isFinite(Number(res.alpha));
  gateBlock.hidden = !hasAlpha;
  const alphaPct = hasAlpha ? Math.max(0, Math.min(100, Number(res.alpha) * 100)) : 0;
  if (hasAlpha) {
    setText($("gateValue"), `α = ${Number(res.alpha).toFixed(3)}`);
    setText($("gateDctPct"), `${alphaPct.toFixed(0)}%`);
    setText($("gateClipPct"), `${(100 - alphaPct).toFixed(0)}%`);
  }

  // Details list
  setText($("detModel"), res.short_name || readableModel(res.model_choice));
  setText($("detDistortion"), res.distortion_label || "Clean");
  setText($("detCrop"), res.crop_status || "Aligned");
  setText($("detTau"), formatNum(res.tau_val, 3));
  setText($("detDevice"), res.device || "--");
  setText($("detLatency"), res.elapsed_ms != null ? `${Math.round(res.elapsed_ms)} ms` : "--");

  const skipAnim = instant || prefersReducedMotion();
  if (skipAnim) {
    setSplitPosition(50);
    setText($("probBig"), `${probPct.toFixed(1)}%`);
    marker.style.left = `${Math.max(0, Math.min(100, probPct))}%`;
    wordRow.classList.remove("pre-reveal");
    if (hasAlpha) {
      $("gateSegDct").style.width = `${alphaPct}%`;
      $("gateSegClip").style.width = `${100 - alphaPct}%`;
    }
    return;
  }

  // Initial reveal state
  setSplitPosition(100);
  setText($("probBig"), "0.0%");
  marker.style.left = "0%";
  wordRow.classList.add("pre-reveal");
  if (hasAlpha) {
    $("gateSegDct").style.width = "0%";
    $("gateSegClip").style.width = "0%";
  }

  const start = performance.now();
  const duration = 640;
  const tick = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    setSplitPosition(100 - 50 * eased);
    setText($("probBig"), `${(probPct * eased).toFixed(1)}%`);
    marker.style.left = `${Math.max(0, Math.min(100, probPct * eased))}%`;
    if (t < 1) {
      state.revealRaf = requestAnimationFrame(tick);
    } else {
      state.revealRaf = null;
    }
  };
  state.revealRaf = requestAnimationFrame(tick);

  state.revealTimer = window.setTimeout(() => {
    wordRow.classList.remove("pre-reveal");
    if (hasAlpha) {
      $("gateSegDct").style.width = `${alphaPct}%`;
      $("gateSegClip").style.width = `${100 - alphaPct}%`;
    }
    state.revealTimer = null;
  }, 600);
}

// ============================================================================
// Session history
// ============================================================================
function pushHistory(res) {
  const thumb = res.demo_crop_url || imgSrcFromB64(res.crop_png_b64) || state.previewUrl;
  state.history.unshift({
    id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    fileName: state.fileName || "Image",
    thumb,
    result: res,
  });
  if (state.history.length > 20) state.history.pop();
  renderHistory();
}

function renderHistory() {
  const list = $("historyList");
  const clearBtn = $("clearHistoryBtn");
  clear(list);
  clearBtn.hidden = state.history.length === 0;

  if (!state.history.length) {
    list.appendChild(el("p", { className: "pane-empty", text: "Analyzed images appear here for quick recall." }));
    return;
  }

  for (const item of state.history) {
    const r = item.result;
    const isFake = Boolean(r.is_fake);
    const btn = el(
      "button",
      {
        type: "button",
        className: "hist-item",
        onClick: () => {
          renderResult(r, true);
          switchTab("inspect");
        },
      },
      [
        el("img", { src: item.thumb, alt: "" }),
        el("span", { className: "hist-info" }, [
          el("span", {
            className: `hist-verdict ${isFake ? "fake" : "real"}`,
            text: `${isFake ? "Synthetic" : "Authentic"} ${formatPct(r.prob_fake)}`,
          }),
          el("span", {
            className: "hist-meta",
            text: `${item.fileName} — ${r.short_name || readableModel(r.model_choice)}`,
          }),
        ]),
      ]
    );
    list.appendChild(btn);
  }
}

// ============================================================================
// API actions: Analyze, Compare, Stress test
// ============================================================================
async function runAnalyze() {
  if (!state.file || state.busy) return;
  const modelKey = $("modelSelect").value;
  const distortion = $("distortionSelect").value;
  clearError();

  if (state.demo) {
    const res = createDemoResult(modelKey, distortion);
    renderResult(res, false);
    pushHistory(res);
    return;
  }

  state.busy = true;
  setActionButtonsEnabled(true);
  setStatus("busy", "Analyzing…");
  startScanOverlay();

  try {
    const fd = new FormData();
    fd.append("file", state.file);
    fd.append("model_choice", modelKey);
    fd.append("distortion", distortion);

    const resp = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `Server error (${resp.status})`);

    renderResult(data, false);
    pushHistory(data);
    setStatus("ok", `${data.device || "cpu"} ${Math.round(data.elapsed_ms || 0)} ms`);
  } catch (err) {
    setStatus("err", "Analysis failed");
    showError(`Could not analyze image: ${err.message}`);
  } finally {
    state.busy = false;
    stopScanOverlay();
    setActionButtonsEnabled(Boolean(state.file));
  }
}

async function runCompare() {
  if (!state.file || state.busy) return;
  const distortion = $("distortionSelect").value;
  clearError();
  const body = $("compareBody");
  clear(body);

  if (state.demo) {
    const demoRows = ["e9_full", "e9_b", "dual_branch_distaug", "dual_branch"].map((k, i) => ({
      short_name: readableModel(k),
      is_fake: i !== 3,
      prob_fake: [0.874, 0.791, 0.912, 0.448][i],
      tau_val: 0.5,
      alpha: i < 2 ? [0.62, 0.49][i] : null,
      elapsed_ms: 0,
    }));
    renderCompareRows(demoRows, readableDistortion(distortion));
    return;
  }

  state.busy = true;
  setActionButtonsEnabled(true);
  setStatus("busy", "Comparing models…");
  startScanOverlay();

  try {
    const fd = new FormData();
    fd.append("file", state.file);
    fd.append("distortion", distortion);
    fd.append("scope", "all");

    const resp = await fetch("/api/compare", { method: "POST", body: fd });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `Server error (${resp.status})`);

    renderCompareRows(data.results || [], data.distortion_label || readableDistortion(distortion));
    setStatus("ok", "Comparison ready");
  } catch (err) {
    setStatus("err", "Compare failed");
    showError(`Could not compare models: ${err.message}`);
  } finally {
    state.busy = false;
    stopScanOverlay();
    setActionButtonsEnabled(Boolean(state.file));
  }
}

function renderCompareRows(rows, distLabel) {
  const wrap = $("compareBody");
  clear(wrap);
  if (!rows.length) {
    wrap.appendChild(el("p", { className: "pane-empty", text: "No comparison results returned." }));
    return;
  }
  const table = el("table", { className: "data-table compact" });
  table.appendChild(
    el("thead", {}, [
      el("tr", {}, [
        el("th", { text: "Model" }),
        el("th", { text: "Verdict" }),
        el("th", { className: "num", text: "P(fake)" }),
        el("th", { className: "num", text: "α" }),
        el("th", { className: "num", text: "ms" }),
      ]),
    ])
  );
  const tbody = el("tbody");
  for (const r of rows) {
    const isFake = Boolean(r.is_fake);
    tbody.appendChild(
      el("tr", {}, [
        el("td", { text: r.short_name || readableModel(r.model_choice) }),
        el("td", {}, [
          el("span", {
            className: `mini-pill ${isFake ? "fake" : "real"}`,
            text: isFake ? "▲ Synthetic" : "● Authentic",
          }),
        ]),
        el("td", { className: "num", text: formatPct(r.prob_fake) }),
        el("td", { className: "num", text: r.alpha != null ? Number(r.alpha).toFixed(2) : "—" }),
        el("td", { className: "num", text: r.elapsed_ms != null ? String(Math.round(r.elapsed_ms)) : "—" }),
      ])
    );
  }
  table.appendChild(tbody);
  wrap.appendChild(el("div", { className: "table-scroll" }, [table]));
  setText($("compareSubtitle"), distLabel ? `Condition: ${distLabel}` : "");
}

async function runStressTest() {
  if (!state.file || state.busy) return;
  const modelKey = $("modelSelect").value;
  clearError();

  if (state.demo) {
    renderStressCurve(
      $("stressSvgWrap"),
      [
        { key: "none", label: "Clean", prob_fake: 0.874, is_fake: true, tau_val: 0.5 },
        { key: "jpeg_q30", label: "JPEG q30", prob_fake: 0.812, is_fake: true, tau_val: 0.5 },
        { key: "blur_s2.0", label: "Blur σ=2", prob_fake: 0.728, is_fake: true, tau_val: 0.5 },
        { key: "noise_s0.05", label: "Noise 0.05", prob_fake: 0.654, is_fake: true, tau_val: 0.5 },
      ],
      prefersReducedMotion()
    );
    return;
  }

  state.busy = true;
  setActionButtonsEnabled(true);
  setStatus("busy", "Running stress test…");
  startScanOverlay();

  try {
    const fd = new FormData();
    fd.append("file", state.file);
    fd.append("model_choice", modelKey);

    const resp = await fetch("/api/stress-test", { method: "POST", body: fd });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `Server error (${resp.status})`);

    renderStressCurve($("stressSvgWrap"), data.points || [], prefersReducedMotion());
    setStatus("ok", "Stress test done");
  } catch (err) {
    setStatus("err", "Stress test failed");
    showError(`Could not run stress test: ${err.message}`);
  } finally {
    state.busy = false;
    stopScanOverlay();
    setActionButtonsEnabled(Boolean(state.file));
  }
}

// ============================================================================
// Benchmarks & Figures tabs
// ============================================================================
function cellHeatClass(colName, rawVal) {
  const n = Number(rawVal);
  if (!Number.isFinite(n)) return "";
  const lower = String(colName).toLowerCase();
  if (lower.includes("eer")) {
    if (n <= 0.05) return "hm-high";
    if (n <= 0.15) return "hm-mid";
    return "hm-low";
  }
  if (n >= 0 && n <= 1.0 && (lower.includes("auc") || lower.includes("acc") || lower.includes("e9") || lower.includes("clip") || lower.includes("efficient") || lower.includes("dual"))) {
    if (n >= 0.90) return "hm-high";
    if (n >= 0.70) return "hm-mid";
    return "hm-low";
  }
  return "";
}

function renderBenchmarkTable(tableObj) {
  const wrap = $("benchTableWrap");
  clear(wrap);
  if (!tableObj) return;

  setText($("benchTableTitle"), tableObj.title || "");
  setText($("benchTableSubtitle"), tableObj.subtitle || "");

  const cols = tableObj.columns || [];
  const rows = tableObj.rows || [];
  const table = el("table", { className: "data-table" });
  const headRow = el("tr");
  for (const col of cols) {
    headRow.appendChild(el("th", { text: readableColumn(col) }));
  }
  table.appendChild(el("thead", {}, [headRow]));

  const tbody = el("tbody");
  for (const row of rows) {
    const tr = el("tr");
    cols.forEach((col, idx) => {
      const val = row[col];
      const isNum = val !== "" && val !== null && val !== undefined && Number.isFinite(Number(val));
      let display = val == null ? "" : String(val);
      if (idx === 0) {
        if (tableObj.id === "distortions") display = readableDistortion(display);
        else display = readableModel(display);
      } else if (col === "Model") {
        display = readableModel(display);
      }
      const cls = [isNum ? "num" : "", isNum && idx > 0 ? cellHeatClass(col, val) : ""].filter(Boolean).join(" ");
      tr.appendChild(el("td", { className: cls, text: display }));
    });
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(el("div", { className: "table-scroll" }, [table]));
}

function renderBenchmarks(data) {
  state.benchmarks = data;
  const tables = data.tables || [];
  const figures = data.figures || [];

  // Interactive Collapse Explorer (table3 distortions)
  const distTable = tables.find((t) => t.id === "distortions");
  renderCollapseExplorer($("collapseControls"), $("collapseAxis"), distTable);

  // Unseen-generator dot plot (table6 e3_logo)
  const logoTable = tables.find((t) => t.id === "e3_logo");
  renderLogoDotPlot($("logoLegend"), $("logoDotPlot"), logoTable);

  // Subtabs for all 8 tables
  const subtabs = $("tableSubtabs");
  clear(subtabs);
  tables.forEach((t, idx) => {
    const btn = el("button", {
      type: "button",
      className: `subtab${idx === 0 ? " active" : ""}`,
      text: t.title || t.id,
      onClick: () => {
        state.activeTableId = t.id;
        subtabs.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("active", b === btn));
        renderBenchmarkTable(t);
      },
    });
    subtabs.appendChild(btn);
  });
  if (tables.length) {
    state.activeTableId = tables[0].id;
    renderBenchmarkTable(tables[0]);
  }

  // Editorial Figures gallery (white plates)
  const gallery = $("figuresGallery");
  clear(gallery);
  if (!figures.length) {
    gallery.appendChild(el("p", { className: "pane-empty", text: "No benchmark figures found." }));
    return;
  }
  state.lightboxList = figures.map((f) => ({
    title: f.title || f.id,
    src: f.url,
    dark: false,
    spectrum: false,
  }));

  figures.forEach((fig, idx) => {
    const plate = el(
      "button",
      {
        type: "button",
        className: "fig-plate",
        "aria-label": `Open figure: ${fig.title || fig.id}`,
        onClick: () => openLightbox(state.lightboxList, idx),
      },
      [el("img", { src: fig.url, alt: fig.title || fig.id, loading: "lazy" })]
    );
    gallery.appendChild(
      el("figure", { className: "fig-entry" }, [
        plate,
        el("h3", { text: fig.title || fig.id }),
        el("figcaption", { text: fig.caption || "" }),
      ])
    );
  });
}

// ============================================================================
// Lightbox (zoom, arrow keys, Escape, focus trap)
// ============================================================================
function openLightbox(items, idx = 0) {
  if (!items || !items.length) return;
  state.lightboxList = items;
  state.lightboxIdx = Math.max(0, Math.min(items.length - 1, idx));

  const modal = $("lightbox");
  modal.hidden = false;
  updateLightboxFrame();
  if (state.lightboxReleaseTrap) state.lightboxReleaseTrap();
  state.lightboxReleaseTrap = trapFocus(modal);
  $("lbClose").focus();
}

function updateLightboxFrame() {
  const item = state.lightboxList[state.lightboxIdx];
  if (!item) return;
  setText($("lbTitle"), item.title || "Figure");
  const stage = $("lbStage");
  const img = $("lbImg");
  stage.classList.toggle("dark-plate", Boolean(item.dark));
  img.classList.remove("zoomed");
  img.classList.toggle("spectrum", Boolean(item.spectrum));
  img.src = item.src;
  img.alt = item.title || "";
  $("lbPrev").hidden = state.lightboxList.length <= 1;
  $("lbNext").hidden = state.lightboxList.length <= 1;
  setText($("lbZoom"), "Zoom");
}

function closeLightbox() {
  const modal = $("lightbox");
  modal.hidden = true;
  if (state.lightboxReleaseTrap) {
    state.lightboxReleaseTrap();
    state.lightboxReleaseTrap = null;
  }
}

function stepLightbox(delta) {
  if (state.lightboxList.length <= 1) return;
  state.lightboxIdx = (state.lightboxIdx + delta + state.lightboxList.length) % state.lightboxList.length;
  updateLightboxFrame();
}

function expandCurrentViewer() {
  if (!state.result) return;
  const res = state.result;
  const cropSrc = res.demo_crop_url || imgSrcFromB64(res.crop_png_b64) || state.previewUrl;
  const dct = getDctLayer(res);
  const items = [
    { title: "Aligned face crop", src: cropSrc, dark: true, spectrum: false },
    { title: dct.label, src: dct.src, dark: true, spectrum: true },
  ];
  if (hasGradCam(res)) {
    items.push({ title: "Grad-CAM overlay", src: imgSrcFromB64(res.gradcam_png_b64), dark: true, spectrum: false });
  }
  const startIdx = state.viewMode === "dct" ? 1 : state.viewMode === "gradcam" && items[2] ? 2 : 0;
  openLightbox(items, startIdx);
}

// ============================================================================
// Bootstrap & Event wiring
// ============================================================================
async function loadBootstrap() {
  if (state.demo) {
    $("demoBanner").hidden = false;
  }
  setStatus("busy", "Connecting…");

  try {
    const resp = await fetch("/api/models");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();

    state.models = data.models || [];
    state.distortions = data.distortions || [];
    state.samples = data.samples || [];

    const modelSel = $("modelSelect");
    clear(modelSel);
    if (!state.models.length && !state.demo) {
      modelSel.appendChild(el("option", { value: "", text: "No checkpoints found" }));
      showSystemBanner("No checkpoints found. Put .pt files in checkpoints/.");
      setStatus("err", "No checkpoints");
    } else {
      hideSystemBanner();
      const list = state.models.length
        ? state.models
        : [{ key: "e9_full", short_name: "Spectrum Gate E9-full (demo)", summary: "Demo fixture" }];
      for (const m of list) {
        modelSel.appendChild(el("option", { value: m.key, text: m.short_name || m.key }));
      }
      setStatus("ok", state.demo ? "Demo mode" : "Ready");
    }
    updateModelNotes();

    const distSel = $("distortionSelect");
    clear(distSel);
    for (const d of state.distortions) {
      distSel.appendChild(el("option", { value: d.key, text: d.label || readableDistortion(d.key) }));
    }

    const sGrid = $("samplesGrid");
    clear(sGrid);
    for (const s of state.samples) {
      const gt = String(s.ground_truth || "").toLowerCase();
      const tile = el(
        "button",
        {
          type: "button",
          className: "sample-tile",
          dataset: { url: s.url },
          onClick: () => selectSample(s),
        },
        [
          el("img", { src: s.url, alt: s.label || s.id }),
          el("span", { className: "sample-text" }, [
            el("span", { className: "sample-lbl", text: s.label || s.id }),
            el("span", { className: `sample-gt ${gt === "authentic" || gt === "real" ? "real" : gt === "synthetic" || gt === "fake" ? "fake" : ""}`, text: gt === "authentic" || gt === "real" ? "Authentic" : gt === "synthetic" || gt === "fake" ? "Synthetic" : "" }),
          ]),
        ]
      );
      sGrid.appendChild(tile);
    }

    // Ensure idle viewer has valid DCT paired PNG
    const idleBase = $("idleBaseImg");
    const idleOver = $("idleOverImg");
    if (idleBase && idleOver && SAMPLE_DCT_MAP[idleBase.getAttribute("src")]) {
      idleOver.src = SAMPLE_DCT_MAP[idleBase.getAttribute("src")];
    }
  } catch (err) {
    setStatus("err", "API offline");
    showSystemBanner("API offline. Start the server with python app.py and reload.");
  }

  try {
    const resp = await fetch("/api/benchmarks");
    if (resp.ok) {
      const benchData = await resp.json();
      renderBenchmarks(benchData);
    }
  } catch {
    // Benchmarks stay quiet if offline
  }
}

function initEvents() {
  // Tabs
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  // Dropzone & file input
  const dz = $("dropzone");
  const fi = $("fileInput");
  dz.addEventListener("click", () => fi.click());
  dz.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fi.click();
    }
  });
  fi.addEventListener("change", () => {
    if (fi.files && fi.files[0]) loadSelectedFile(fi.files[0], fi.files[0].name);
  });
  ["dragenter", "dragover"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
    });
  });
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) loadSelectedFile(f, f.name);
  });

  // Paste Ctrl+V image
  window.addEventListener("paste", (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          loadSelectedFile(file, "Pasted image");
          switchTab("inspect");
          break;
        }
      }
    }
  });

  $("clearBtn").addEventListener("click", clearSelection);
  $("modelSelect").addEventListener("change", updateModelNotes);

  // Action buttons
  $("analyzeBtn").addEventListener("click", runAnalyze);
  $("compareBtn").addEventListener("click", runCompare);
  $("stressBtn").addEventListener("click", runStressTest);
  $("clearHistoryBtn").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  // Viewer mode buttons
  document.querySelectorAll(".vp-btn[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => applyViewerMode(btn.dataset.mode));
  });
  $("splitRange").addEventListener("input", (e) => setSplitPosition(e.target.value));
  $("dctChannel").addEventListener("change", (e) => {
    state.dctChannel = e.target.value;
    applyViewerMode(state.viewMode);
  });
  $("gradOpacity").addEventListener("input", (e) => {
    const op = Number(e.target.value) / 100;
    $("blendHeatImg").style.opacity = String(op);
    setText($("gradOpacityVal"), `${e.target.value}%`);
  });
  $("expandBtn").addEventListener("click", expandCurrentViewer);

  // Lightbox controls
  $("lbClose").addEventListener("click", closeLightbox);
  $("lbPrev").addEventListener("click", () => stepLightbox(-1));
  $("lbNext").addEventListener("click", () => stepLightbox(1));
  $("lbZoom").addEventListener("click", () => {
    const z = $("lbImg").classList.toggle("zoomed");
    setText($("lbZoom"), z ? "Reset zoom" : "Zoom");
  });
  $("lbImg").addEventListener("click", () => {
    const z = $("lbImg").classList.toggle("zoomed");
    setText($("lbZoom"), z ? "Reset zoom" : "Zoom");
  });
  $("lightbox").addEventListener("click", (e) => {
    if (e.target === $("lightbox")) closeLightbox();
  });
  window.addEventListener("keydown", (e) => {
    if ($("lightbox").hidden) return;
    if (e.key === "Escape") closeLightbox();
    if (e.key === "ArrowLeft") stepLightbox(-1);
    if (e.key === "ArrowRight") stepLightbox(1);
  });

  // Pause idle sweep when tab hidden
  document.addEventListener("visibilitychange", updateIdleSweep);
}

// Initialize
initEvents();
renderMethodologyDiagram($("archDiagramWrap"));
renderHistory();
renderStressCurve($("stressSvgWrap"), [], true);
loadBootstrap();

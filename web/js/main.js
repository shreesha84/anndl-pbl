// Deepfake Forensic Inspector — Rebuild controller (Inspect + Evidence)
// Uses vendored GSAP (ScrollTrigger, SplitText, Draggable, Flip) and Three.js.
// Zero runtime CDN, safe textContent rendering, zero invented metrics.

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
  readableGenerator,
  normalizeTable,
  isDemoMode,
  trapFocus,
  makeVerdictIcon,
  createDemoResult,
} from "./utils.js";
import { createFrequencyScene } from "./scene.js";
import {
  renderJuryChart,
  renderStressCurve,
  renderInDomainChart,
  renderPressureAxis,
  renderLogoDotPlot,
  renderKaggleChart,
  renderMethodologyDiagram,
} from "./charts.js";

const SAMPLE_DCT_MAP = {
  "/static/samples/sample_real_wiki.png": "/static/samples/sample_real_wiki_dct_y.png",
  "/static/samples/sample_fake_inpainting.png": "/static/samples/sample_fake_inpainting_dct_y.png",
  "/static/samples/sample_fake_insight.png": "/static/samples/sample_fake_insight_dct_y.png",
  "/static/samples/sample_fake_text2img.png": "/static/samples/sample_fake_text2img_dct_y.png",
};

const CHAPTER_META = [
  { title: "In-domain ROC-AUC", caption: "18,000-image test set" },
  { title: "Holds under pressure", caption: "13 fixed distortion conditions" },
  { title: "Unseen generators", caption: "Leave-one-generator-out evaluation" },
  { title: "Kaggle 140k transfer", caption: "Cross-dataset generalization" },
  { title: "How it sees", caption: "Dual-branch stream & visual diagnostics" },
];

const EVIDENCE_TABLES = [
  { id: "in_domain", label: "In-domain" },
  { id: "distortions", label: "Distortions" },
  { id: "e3_logo", label: "Unseen generators" },
  { id: "cross_dataset", label: "Kaggle 140k" },
  { id: "ablations", label: "Ablations" },
  { id: "e0_shortcuts", label: "Metadata study" },
  { id: "sig_e9", label: "Significance (E9)" },
  { id: "sig_e3", label: "Significance (E3)" },
];

// All 6 publication figures from results/figures/, with concise factual captions authored in web/
const ALL_EVIDENCE_FIGURES = [
  {
    filename: "combined_e4_e5_e9_robustness.png",
    tag: "Fig 1",
    title: "Distortion robustness curves (E4 / E5 / E9)",
    caption: "ROC-AUC across all 13 JPEG, resize, blur, and noise conditions. Robust Hybrid stays at or above 0.970 throughout, while distortion-trained Dual-Branch CNN reaches 0.988 at noise σ=0.05.",
  },
  {
    filename: "e8_mean_dct_spectra_ycbcr.png",
    tag: "Fig 2",
    title: "Mean 2D log-magnitude YCbCr DCT spectra",
    caption: "Average frequency energy across 2,000 test images for luminance (Y) and chroma (Cb, Cr) channels across authentic and synthetic sources.",
  },
  {
    filename: "e9_gate_alpha_vs_distortion.png",
    tag: "Fig 3",
    title: "Spectrum gate α(x) across distortions",
    caption: "Learned per-image gate values stay active across every distortion condition, balancing semantic CLIP features and YCbCr DCT frequency residuals.",
  },
  {
    filename: "e8_gradcam_overlays.png",
    tag: "Fig 4",
    title: "Spatial Grad-CAM attention overlays",
    caption: "Side-by-side Grad-CAM heatmaps on (1280, 7, 7) spatial feature maps illustrating where the CNN branches focus on authentic and synthetic faces.",
  },
  {
    filename: "e0_forensic_distributions.png",
    tag: "Fig 5",
    title: "Dataset forensic distributions (E0)",
    caption: "Image dimension, channel, and compression distributions across the evaluation pool that motivated matched-preprocessing controls.",
  },
  {
    filename: "e4_robustness_curves.png",
    tag: "Fig 6",
    title: "Baseline frequency-vs-semantic crossover (E4)",
    caption: "Clean-trained baseline response curves across JPEG, resize, blur, and Gaussian noise that guided the dual-branch spectrum-gated architecture.",
  },
];

const EVIDENCE_FIGURES = ALL_EVIDENCE_FIGURES.filter(
  (f) => f.filename === "e8_mean_dct_spectra_ycbcr.png" || f.filename === "e8_gradcam_overlays.png"
);

const state = {
  demo: isDemoMode(),
  models: [],
  distortions: [],
  samples: [],
  benchmarks: null,
  file: null,
  fileName: "",
  previewUrl: "",
  activeSampleUrl: "",
  result: null,
  viewMode: "split",
  dctChannel: "y",
  busy: false,
  history: [],
  revealTl: null,
  slowTimer: null,
  lightboxList: [],
  lightboxIdx: 0,
  lightboxReleaseTrap: null,
  heroScene: null,
  morphVal: 0,
  evidenceTriggers: [],
  evidenceReady: false,
  degradeSourceImg: null,
};

const $ = (id) => document.getElementById(id);
const gsapLib = window.gsap || null;
const ScrollTriggerLib = window.ScrollTrigger || null;
const SplitTextLib = window.SplitText || null;
const DraggableLib = window.Draggable || null;

if (gsapLib) {
  const plugins = [ScrollTriggerLib, SplitTextLib, DraggableLib, window.Flip].filter(Boolean);
  if (plugins.length) gsapLib.registerPlugin(...plugins);
}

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
  setText(b, msg);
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
// Hash Routing (two destinations: inspect | evidence; redirect old hashes)
// ============================================================================
function resolveRoute(rawHash) {
  const h = String(rawHash || "").replace(/^#/, "").toLowerCase();
  if (h === "figures" || h === "methodology" || h === "benchmarks" || h === "evidence") {
    return "evidence";
  }
  return "inspect";
}

function applyRoute(updateHash = false) {
  const raw = window.location.hash || "#inspect";
  const dest = resolveRoute(raw);
  if (updateHash && raw !== `#${dest}` && raw !== "#workbench") {
    window.history.replaceState(null, "", `#${dest}`);
  } else if (raw === "#figures" || raw === "#methodology" || raw === "#benchmarks") {
    window.history.replaceState(null, "", "#evidence");
  }

  document.querySelectorAll(".nav-link").forEach((a) => {
    a.classList.toggle("active", a.dataset.dest === dest);
  });
  document.querySelectorAll(".dest").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `dest-${dest}`);
  });

  if (dest === "evidence") {
    setupEvidenceScroll();
    if (ScrollTriggerLib) {
      requestAnimationFrame(() => ScrollTriggerLib.refresh());
    }
  } else if (raw === "#workbench") {
    requestAnimationFrame(() => {
      const wb = $("workbench");
      if (wb) wb.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth" });
    });
  }
}

// ============================================================================
// Hero WebGL Point-Cloud Scene + Morph Handle + 2D Fallback
// ============================================================================
function setMorphUI(val) {
  const clamped = Math.max(0, Math.min(1, Number(val) || 0));
  state.morphVal = clamped;
  const pct = clamped * 100;

  const fill = $("morphRailFill");
  const handle = $("morphHandle");
  const range = $("morphRange");
  if (fill) fill.style.width = `${pct}%`;
  if (handle) handle.style.left = `${pct}%`;
  if (range && Math.abs(Number(range.value) - pct) > 0.5) range.value = String(Math.round(pct));

  if (state.heroScene && state.heroScene.supported) {
    state.heroScene.setMorph(clamped);
  } else {
    const over = $("fallbackOver");
    const line = $("fallbackLine");
    if (over) over.style.clipPath = `inset(0 0 0 ${100 - pct}%)`;
    if (line) line.style.left = `${100 - pct}%`;
  }
}

function initHeroScene() {
  const wrap = $("heroCanvasWrap");
  const fallback = $("heroFallback");
  const reduced = prefersReducedMotion();

  const scene = createFrequencyScene(wrap, { reducedMotion: reduced });
  state.heroScene = scene;

  if (scene.supported) {
    fallback.hidden = true;
    scene.loadPair("/static/samples/sample_real_wiki.png", "/static/samples/sample_real_wiki_dct_y.png").catch(() => {
      fallback.hidden = false;
    });
  } else {
    fallback.hidden = false;
  }

  setMorphUI(0);

  const range = $("morphRange");
  range.addEventListener("input", () => setMorphUI(Number(range.value) / 100));

  // Draggable handle using GSAP Draggable when available
  const track = $("morphTrack");
  const handle = $("morphHandle");
  if (DraggableLib && track && handle) {
    DraggableLib.create(handle, {
      type: "x",
      bounds: track,
      onDrag() {
        const w = track.getBoundingClientRect().width || 1;
        setMorphUI(this.x / w);
        // Keep CSS left synced cleanly without stacking transform offset
        if (gsapLib) gsapLib.set(handle, { x: 0 });
      },
    });
  }

  // Scrub morph on scroll when WebGL active and motion allowed
  if (scene.supported && ScrollTriggerLib && !reduced) {
    ScrollTriggerLib.create({
      trigger: "#heroSection",
      start: "top top",
      end: "bottom top",
      scrub: 0.4,
      onUpdate(self) {
        if (!state.busy && !state.result) {
          setMorphUI(self.progress);
        }
      },
    });
  }
}

// ============================================================================
// File & Sample loading (drop anywhere, click, paste)
// ============================================================================
function setActionButtonsEnabled(enabled) {
  const hasModels = state.models.length > 0 || state.demo;
  const canRun = enabled && hasModels && !state.busy;
  $("analyzeBtn").disabled = !canRun;
  $("compareBtn").disabled = !canRun;
  $("stressBtn").disabled = !canRun;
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

  document.querySelectorAll(".sample-tile").forEach((t) => {
    t.classList.toggle("selected", Boolean(sampleUrl && t.dataset.url === sampleUrl));
  });

  $("splitCanvas").hidden = true;
  $("blendCanvas").hidden = true;
  $("singleCanvas").hidden = false;
  const sImg = $("singleImg");
  sImg.src = state.previewUrl;
  sImg.classList.remove("spectrum");
  setText($("singleTag"), "Input image");

  $("verdictBody").hidden = true;
  $("emptyVerdict").hidden = false;

  // Update hero scene if it's a sample with a paired DCT PNG
  const sampleDct = sampleUrl ? SAMPLE_DCT_MAP[sampleUrl] : null;
  if (sampleDct) {
    if (state.heroScene && state.heroScene.supported) {
      state.heroScene.loadPair(sampleUrl, sampleDct).catch(() => {});
    } else {
      $("fallbackFaceImg").src = sampleUrl;
      $("fallbackSpecImg").src = sampleDct;
    }
  }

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
  $("blendCanvas").hidden = true;
  $("splitCanvas").hidden = false;
  $("splitBaseImg").src = "/static/samples/sample_real_wiki.png";
  $("splitOverImg").src = "/static/samples/sample_real_wiki_dct_y.png";
  $("splitOverImg").classList.add("spectrum");
  setText($("splitTagLeft"), "Face crop");
  setText($("splitTagRight"), "DCT Y");
  setSplitPosition(50);

  $("verdictBody").hidden = true;
  $("emptyVerdict").hidden = false;
  setActionButtonsEnabled(false);
}

async function selectSample(sample) {
  try {
    setStatus("busy", "Loading sample…");
    const resp = await fetch(sample.url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const blob = await resp.blob();
    const file = new File([blob], sample.filename || `${sample.id}.png`, { type: blob.type || "image/png" });
    loadSelectedFile(file, sample.label, sample.url);
    setStatus("ok", "Sample ready");
  } catch (err) {
    setStatus("err", "Load failed");
    showError(`Could not load sample: ${err.message}`);
  }
}

// ============================================================================
// Model summary (positive facts only — NO note, NO Cross-set stat)
// ============================================================================
function updateModelSummary() {
  const sel = $("modelSelect");
  const model = state.models.find((m) => m.key === sel.value);
  if (!model) return;
  setText($("modelSummary"), model.summary || "");
  setText($("statClean"), model.clean_auc != null && model.clean_auc !== "" ? String(model.clean_auc) : "--");
  setText($("statNoise"), model.noise_auc != null && model.noise_auc !== "" ? String(model.noise_auc) : "--");
}

// ============================================================================
// Viewer layer controls
// ============================================================================
function imgSrcFromB64(b64) {
  if (!b64) return "";
  const s = String(b64);
  return s.startsWith("data:") ? s : `data:image/png;base64,${s}`;
}

function getDctLayer(res) {
  if (!res) return { src: "/static/samples/sample_real_wiki_dct_y.png", label: "DCT Y" };
  if (res.demo_dct_url) return { src: res.demo_dct_url, label: "DCT Y" };
  if (state.dctChannel === "cb" && res.dct_cb_png_b64) return { src: imgSrcFromB64(res.dct_cb_png_b64), label: "DCT Cb" };
  if (state.dctChannel === "cr" && res.dct_cr_png_b64) return { src: imgSrcFromB64(res.dct_cr_png_b64), label: "DCT Cr" };
  if (state.dctChannel === "rgb" && res.dct_png_b64) return { src: imgSrcFromB64(res.dct_png_b64), label: "DCT RGB" };
  return { src: imgSrcFromB64(res.dct_y_png_b64 || res.dct_png_b64), label: "DCT Y" };
}

function hasGradCam(res) {
  return Boolean(res && res.gradcam_png_b64);
}

function setSplitPosition(pct) {
  const clamped = Math.max(0, Math.min(100, Number(pct)));
  $("splitOverlay").style.clipPath = `inset(0 0 0 ${clamped}%)`;
  $("splitHandle").style.left = `${clamped}%`;
  const range = $("splitRange");
  if (Number(range.value) !== clamped) range.value = String(clamped);
}

function applyViewerMode(mode) {
  const res = state.result;
  const gradAvailable = hasGradCam(res);
  if (mode === "gradcam" && !gradAvailable) mode = "dct";
  state.viewMode = mode;

  document.querySelectorAll(".vp-btn[data-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
    if (btn.dataset.mode === "gradcam") btn.hidden = !gradAvailable;
  });

  const cropSrc = res
    ? res.demo_crop_url || imgSrcFromB64(res.crop_png_b64) || state.previewUrl
    : state.previewUrl || "/static/samples/sample_real_wiki.png";
  const dct = getDctLayer(res);
  const gradSrc = res ? imgSrcFromB64(res.gradcam_png_b64) : "";
  const gradHeatSrc = res ? imgSrcFromB64(res.gradcam_heat_png_b64) : "";

  const dctCtl = $("dctCtlGroup");
  const gradCtl = $("gradCtlGroup");
  dctCtl.hidden = !(mode === "dct" || (mode === "split" && !gradAvailable));
  gradCtl.hidden = !(mode === "gradcam" && gradAvailable);

  if (mode === "split") {
    $("splitCanvas").hidden = false;
    $("singleCanvas").hidden = true;
    $("blendCanvas").hidden = true;
    $("splitBaseImg").src = cropSrc;
    $("splitBaseImg").classList.remove("spectrum");
    if (gradAvailable) {
      $("splitOverImg").src = gradSrc;
      $("splitOverImg").classList.remove("spectrum");
      setText($("splitTagLeft"), "Face crop");
      setText($("splitTagRight"), "Grad-CAM");
    } else {
      $("splitOverImg").src = dct.src;
      $("splitOverImg").classList.add("spectrum");
      setText($("splitTagLeft"), "Face crop");
      setText($("splitTagRight"), dct.label);
    }
  } else if (mode === "crop") {
    $("splitCanvas").hidden = true;
    $("blendCanvas").hidden = true;
    $("singleCanvas").hidden = false;
    $("singleImg").src = cropSrc;
    $("singleImg").classList.remove("spectrum");
    setText($("singleTag"), "Aligned crop");
  } else if (mode === "dct") {
    $("splitCanvas").hidden = true;
    $("blendCanvas").hidden = true;
    $("singleCanvas").hidden = false;
    $("singleImg").src = dct.src;
    $("singleImg").classList.add("spectrum");
    setText($("singleTag"), dct.label);
  } else if (mode === "gradcam" && gradAvailable) {
    $("splitCanvas").hidden = true;
    $("singleCanvas").hidden = true;
    $("blendCanvas").hidden = false;
    $("blendBaseImg").src = cropSrc;
    $("blendHeatImg").src = gradHeatSrc || gradSrc;
    $("blendHeatImg").style.opacity = String(Number($("gradOpacity").value || 55) / 100);
  }
}

// ============================================================================
// Analyzing scan state (indeterminate only, 8s CLIP message)
// ============================================================================
function startScan() {
  $("scanOverlay").hidden = false;
  $("scanMessage").hidden = true;
  if (state.heroScene && state.heroScene.supported) state.heroScene.setScanActive(true);
  if (state.slowTimer) clearTimeout(state.slowTimer);
  state.slowTimer = window.setTimeout(() => {
    if (state.busy) {
      setText($("scanMessage"), "First run of a hybrid model downloads CLIP weights. This can take a while.");
      $("scanMessage").hidden = false;
    }
  }, 8000);
}

function stopScan() {
  if (state.slowTimer) {
    clearTimeout(state.slowTimer);
    state.slowTimer = null;
  }
  $("scanOverlay").hidden = true;
  if (state.heroScene && state.heroScene.supported) state.heroScene.setScanActive(false);
}

// ============================================================================
// Verdict Reveal (~1.2s, skippable, SplitText + GSAP timeline)
// ============================================================================
function cancelReveal() {
  if (state.revealTl) {
    state.revealTl.progress(1).kill();
    state.revealTl = null;
  }
  $("skipRevealBtn").hidden = true;
}

function renderResult(res, instant = false) {
  cancelReveal();
  state.result = res;

  $("emptyVerdict").hidden = true;
  $("verdictBody").hidden = false;

  const isFake = Boolean(res.is_fake);
  const probPct = Number(res.prob_fake) * 100;
  const tauPct = Number(res.tau_val ?? 0.5) * 100;

  // Update hero Three.js scene with returned crop & DCT
  const cropSrc = res.demo_crop_url || imgSrcFromB64(res.crop_png_b64) || state.previewUrl;
  const dctSrc = res.demo_dct_url || imgSrcFromB64(res.dct_y_png_b64 || res.dct_png_b64);
  if (cropSrc && dctSrc) {
    if (state.heroScene && state.heroScene.supported) {
      state.heroScene.loadPair(cropSrc, dctSrc).catch(() => {});
    } else {
      $("fallbackFaceImg").src = cropSrc;
      $("fallbackSpecImg").src = dctSrc;
    }
  }

  applyViewerMode("split");

  const wordRow = $("verdictWordRow");
  wordRow.className = `verdict-word-row ${isFake ? "fake" : "real"}`;
  clear($("verdictIconWrap"));
  $("verdictIconWrap").appendChild(makeVerdictIcon(isFake, 30));
  const wordEl = $("verdictWord");
  setText(wordEl, isFake ? "Synthetic" : "Authentic");

  $("probTauLine").style.left = `${Math.max(0, Math.min(100, tauPct))}%`;
  setText($("probTauAxis"), `τ ${Number(res.tau_val ?? 0.5).toFixed(3)}`);

  const marker = $("probMarker");
  marker.className = `prob-marker ${isFake ? "fake" : "real"}`;

  const hasAlpha = res.alpha !== null && res.alpha !== undefined && Number.isFinite(Number(res.alpha));
  $("gateBlock").hidden = !hasAlpha;
  const alphaPct = hasAlpha ? Math.max(0, Math.min(100, Number(res.alpha) * 100)) : 0;
  if (hasAlpha) {
    setText($("gateValue"), `α = ${Number(res.alpha).toFixed(3)}`);
    setText($("gateDctPct"), `${alphaPct.toFixed(0)}%`);
    setText($("gateClipPct"), `${(100 - alphaPct).toFixed(0)}%`);
  }

  setText($("detModel"), res.short_name || readableModel(res.model_choice));
  setText($("detDistortion"), res.distortion_label || "Clean");
  setText($("detCrop"), res.crop_status || "Aligned");
  setText($("detTau"), formatNum(res.tau_val, 3));
  setText($("detDevice"), res.device || "--");
  setText($("detLatency"), res.elapsed_ms != null ? `${Math.round(res.elapsed_ms)} ms` : "--");

  if (instant || prefersReducedMotion() || !gsapLib) {
    setSplitPosition(50);
    setText($("probBig"), `${probPct.toFixed(1)}%`);
    marker.style.left = `${Math.max(0, Math.min(100, probPct))}%`;
    if (hasAlpha) {
      $("gateSegDct").style.width = `${alphaPct}%`;
      $("gateSegClip").style.width = `${100 - alphaPct}%`;
    }
    if (state.heroScene && state.heroScene.supported) setMorphUI(1);
    return;
  }

  // Skippable ~1.2s GSAP timeline
  const skipBtn = $("skipRevealBtn");
  skipBtn.hidden = false;

  const counter = { p: 0, split: 100, morph: state.morphVal };
  let splitInstance = null;
  if (SplitTextLib) {
    try {
      splitInstance = SplitTextLib.create(wordEl, { type: "chars" });
    } catch {
      splitInstance = null;
    }
  }

  const tl = gsapLib.timeline({
    onComplete() {
      skipBtn.hidden = true;
      if (splitInstance && typeof splitInstance.revert === "function") splitInstance.revert();
      state.revealTl = null;
    },
  });

  if (splitInstance && splitInstance.chars && splitInstance.chars.length) {
    tl.from(splitInstance.chars, {
      opacity: 0,
      y: 18,
      duration: 0.42,
      stagger: 0.025,
      ease: "power3.out",
    }, 0.05);
  }

  tl.to(
    counter,
    {
      p: probPct,
      split: 50,
      morph: 1,
      duration: 0.72,
      ease: "power2.out",
      onUpdate() {
        setText($("probBig"), `${counter.p.toFixed(1)}%`);
        marker.style.left = `${Math.max(0, Math.min(100, counter.p))}%`;
        setSplitPosition(counter.split);
        if (state.heroScene && state.heroScene.supported) setMorphUI(counter.morph);
      },
    },
    0
  );

  if (hasAlpha) {
    tl.fromTo($("gateSegDct"), { width: "0%" }, { width: `${alphaPct}%`, duration: 0.38, ease: "power2.out" }, 0.72);
    tl.fromTo($("gateSegClip"), { width: "0%" }, { width: `${100 - alphaPct}%`, duration: 0.38, ease: "power2.out" }, 0.72);
  }

  state.revealTl = tl;
}

// ============================================================================
// Session History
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
  clear(list);
  $("clearHistoryBtn").hidden = state.history.length === 0;
  if (!state.history.length) {
    list.appendChild(el("p", { className: "pane-empty", text: "Analyzed images appear here for quick recall." }));
    return;
  }
  for (const item of state.history) {
    const r = item.result;
    const isFake = Boolean(r.is_fake);
    list.appendChild(
      el(
        "button",
        {
          type: "button",
          className: "hist-item",
          onClick: () => {
            renderResult(r, true);
            window.location.hash = "#workbench";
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
      )
    );
  }
}

// ============================================================================
// API Calls: analyze, compare (jury), stress-test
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
  startScan();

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
    stopScan();
    setActionButtonsEnabled(Boolean(state.file));
  }
}

async function runCompare() {
  if (!state.file || state.busy) return;
  const distortion = $("distortionSelect").value;
  clearError();

  if (state.demo) {
    renderJuryChart($("juryWrap"), [
      { short_name: "Spectrum Gate E9-full", is_fake: true, prob_fake: 0.874, tau_val: 0.5 },
      { short_name: "Spectrum Gate E9-b", is_fake: true, prob_fake: 0.791, tau_val: 0.52 },
      { short_name: "Dual-Branch DistAug", is_fake: true, prob_fake: 0.912, tau_val: 0.48 },
      { short_name: "Dual-Branch Clean", is_fake: false, prob_fake: 0.448, tau_val: 0.5 },
    ]);
    setText($("jurySubtitle"), readableDistortion(distortion));
    return;
  }

  state.busy = true;
  setActionButtonsEnabled(true);
  setStatus("busy", "Comparing models…");
  startScan();

  try {
    const fd = new FormData();
    fd.append("file", state.file);
    fd.append("distortion", distortion);
    fd.append("scope", "all");
    const resp = await fetch("/api/compare", { method: "POST", body: fd });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.detail || `Server error (${resp.status})`);
    renderJuryChart($("juryWrap"), data.results || []);
    setText($("jurySubtitle"), data.distortion_label || readableDistortion(distortion));
    setStatus("ok", "Jury ready");
  } catch (err) {
    setStatus("err", "Compare failed");
    showError(`Could not compare models: ${err.message}`);
  } finally {
    state.busy = false;
    stopScan();
    setActionButtonsEnabled(Boolean(state.file));
  }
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
  startScan();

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
    stopScan();
    setActionButtonsEnabled(Boolean(state.file));
  }
}

// ============================================================================
// Evidence: 5-Chapter ScrollTrigger Story + Selected Results Drawer
// ============================================================================
function activateChapter(idx) {
  const meta = CHAPTER_META[idx] || CHAPTER_META[0];
  setText($("stageTitle"), meta.title);
  setText($("stageCaption"), meta.caption);

  document.querySelectorAll(".story-chapter").forEach((c) => {
    c.classList.toggle("active", Number(c.dataset.chapter) === idx);
  });
  document.querySelectorAll(".stage-panel").forEach((p) => {
    p.classList.toggle("active", Number(p.dataset.panel) === idx);
  });
  document.querySelectorAll(".step-btn").forEach((b) => {
    b.classList.toggle("active", Number(b.dataset.step) === idx);
  });
}

function setupEvidenceScroll() {
  if (state.evidenceReady) return;
  if (!ScrollTriggerLib || prefersReducedMotion() || window.innerWidth <= 980) return;

  state.evidenceReady = true;
  document.querySelectorAll(".story-chapter").forEach((chap) => {
    const idx = Number(chap.dataset.chapter);
    const st = ScrollTriggerLib.create({
      trigger: chap,
      start: "top 58%",
      end: "bottom 42%",
      onEnter: () => activateChapter(idx),
      onEnterBack: () => activateChapter(idx),
    });
    state.evidenceTriggers.push(st);
  });
}

function applyIllustrativeDegradation(distKey) {
  const canvas = $("degradeCanvas");
  const img = state.degradeSourceImg;
  if (!canvas || !img) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.filter = "none";

  const key = String(distKey || "");
  if (key.startsWith("blur_s")) {
    const sigma = Number(key.replace("blur_s", "")) || 1;
    ctx.filter = `blur(${(sigma * 2.2).toFixed(1)}px)`;
    ctx.drawImage(img, 0, 0, W, H);
    ctx.filter = "none";
  } else if (key.startsWith("resize_")) {
    const ratio = Number(key.replace("resize_", "")) || 0.5;
    const sw = Math.max(8, Math.round(W * ratio));
    const sh = Math.max(8, Math.round(H * ratio));
    const tmp = document.createElement("canvas");
    tmp.width = sw;
    tmp.height = sh;
    tmp.getContext("2d").drawImage(img, 0, 0, sw, sh);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tmp, 0, 0, sw, sh, 0, 0, W, H);
    ctx.imageSmoothingEnabled = true;
  } else if (key.startsWith("noise_s")) {
    ctx.drawImage(img, 0, 0, W, H);
    const sigma = Number(key.replace("noise_s", "")) || 0.03;
    const id = ctx.getImageData(0, 0, W, H);
    const data = id.data;
    const amp = sigma * 255 * 2.2;
    // Deterministic pseudo-random grain so slider feels stable
    let seed = 42;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296 - 0.5;
    };
    for (let i = 0; i < data.length; i += 4) {
      const n = rand() * amp;
      data[i] = Math.max(0, Math.min(255, data[i] + n));
      data[i + 1] = Math.max(0, Math.min(255, data[i + 1] + n));
      data[i + 2] = Math.max(0, Math.min(255, data[i + 2] + n));
    }
    ctx.putImageData(id, 0, 0);
  } else if (key.startsWith("jpeg_q")) {
    const q = Number(key.replace("jpeg_q", "")) || 50;
    const blocks = Math.max(16, Math.round(W * (0.2 + (q / 100) * 0.8)));
    const tmp = document.createElement("canvas");
    tmp.width = blocks;
    tmp.height = blocks;
    const tctx = tmp.getContext("2d");
    tctx.drawImage(img, 0, 0, blocks, blocks);
    ctx.drawImage(tmp, 0, 0, blocks, blocks, 0, 0, W, H);
  } else {
    ctx.drawImage(img, 0, 0, W, H);
  }
}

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
    if (n >= 0.9) return "hm-high";
    if (n >= 0.7) return "hm-mid";
    return "hm-low";
  }
  return "";
}

function renderDrawerTable(tableObj) {
  const wrap = $("drawerTableWrap");
  clear(wrap);
  if (!tableObj) return;
  const cols = tableObj.columns || [];
  const rows = tableObj.rows || [];
  const table = el("table", { className: "data-table" });
  table.appendChild(el("thead", {}, [el("tr", {}, cols.map((c) => el("th", { text: readableColumn(c) })))]));
  const tbody = el("tbody");
  for (const row of rows) {
    const tr = el("tr");
    cols.forEach((col, idx) => {
      const val = row[col];
      const isNum = val !== "" && val !== null && val !== undefined && Number.isFinite(Number(val));
      let display = val == null ? "" : String(val);
      if (col === "distortion_name") {
        display = readableDistortion(display);
      } else if (col === "Held-Out Generator") {
        display = readableGenerator(display);
      } else if (col === "Model") {
        display = readableModel(display);
      } else if (col === "Dataset") {
        const d = display.toLowerCase();
        display = d === "kaggle_140k" ? "Kaggle 140k" : d === "openfake_core_test" ? "OpenFake core test" : display;
      }
      const cls = [isNum ? "num" : "", isNum && idx > 0 ? cellHeatClass(col, val) : ""].filter(Boolean).join(" ");
      tr.appendChild(el("td", { className: cls, text: display }));
    });
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrap.appendChild(el("div", { className: "table-scroll" }, [table]));
}

function renderEvidence(data) {
  state.benchmarks = data;
  // app.py returns CSV rows as arrays; normalize to column-keyed objects for all charts and tables
  const tables = (data.tables || []).map(normalizeTable);
  const distTable = tables.find((t) => t.id === "distortions");
  const inDomainTable = tables.find((t) => t.id === "in_domain");
  const logoTable = tables.find((t) => t.id === "e3_logo");
  const crossTable = tables.find((t) => t.id === "cross_dataset");

  // Chapter 1
  renderInDomainChart($("inDomainChart"), inDomainTable);

  // Chapter 2: interactive slider + chips + illustrative degraded face
  const updatePressure = renderPressureAxis($("pressureChart"), distTable);
  const slider = $("pressureSlider");
  const chipsWrap = $("pressureChips");
  clear(chipsWrap);

  const sampleImg = new Image();
  sampleImg.onload = () => {
    state.degradeSourceImg = sampleImg;
    if (distTable && distTable.rows[Number(slider.value)]) {
      applyIllustrativeDegradation(distTable.rows[Number(slider.value)][distTable.columns[0]]);
    }
  };
  sampleImg.src = "/static/samples/sample_fake_inpainting.png";

  if (distTable && distTable.rows.length) {
    slider.max = String(distTable.rows.length - 1);
    const chipBtns = distTable.rows.map((row, idx) => {
      const key = row[distTable.columns[0]];
      const btn = el("button", {
        type: "button",
        className: "chip-btn",
        text: readableDistortion(key),
        onClick: () => selectDist(idx),
      });
      chipsWrap.appendChild(btn);
      return btn;
    });

    const selectDist = (idx) => {
      const clamped = Math.max(0, Math.min(distTable.rows.length - 1, idx));
      slider.value = String(clamped);
      const key = updatePressure(clamped);
      setText($("pressureLabel"), readableDistortion(key));
      chipBtns.forEach((b, i) => b.classList.toggle("active", i === clamped));
      applyIllustrativeDegradation(key);
    };

    slider.addEventListener("input", () => selectDist(Number(slider.value)));
    selectDist(distTable.rows.length - 1);
  }

  // Chapter 3
  renderLogoDotPlot($("logoLegend"), $("logoDotPlot"), logoTable);

  // Chapter 4
  renderKaggleChart($("kaggleChart"), crossTable);

  // Chapter 5: animated SVG + white-plate figures (positive captions written in web/)
  renderMethodologyDiagram($("archDiagramWrap"));
  const figWrap = $("evidenceFigPair");
  clear(figWrap);
  const apiFigs = data.figures || [];
  const chosenFigs = EVIDENCE_FIGURES.filter((ef) => apiFigs.some((af) => String(af.url).endsWith(ef.filename)));
  const lbItems = chosenFigs.map((ef) => ({
    title: ef.title,
    src: `/results-figures/${ef.filename}`,
    dark: false,
    spectrum: false,
  }));
  chosenFigs.forEach((ef, idx) => {
    figWrap.appendChild(
      el(
        "button",
        {
          type: "button",
          className: "fig-plate",
          "aria-label": `Open ${ef.title}`,
          onClick: () => openLightbox(lbItems, idx),
        },
        [
          el("img", { src: `/results-figures/${ef.filename}`, alt: ef.title, loading: "lazy" }),
          el("span", { className: "fig-plate-cap", text: ef.caption }),
        ]
      )
    );
  });

  // Full 6-figure editorial gallery below the story
  const allGal = $("allFiguresGallery");
  clear(allGal);
  const availableAll = ALL_EVIDENCE_FIGURES.filter((ef) =>
    apiFigs.some((af) => String(af.url).endsWith(ef.filename))
  );
  const allLbItems = availableAll.map((ef) => ({
    title: `${ef.tag} — ${ef.title}`,
    src: `/results-figures/${ef.filename}`,
    dark: false,
    spectrum: false,
  }));
  availableAll.forEach((ef, idx) => {
    allGal.appendChild(
      el("figure", { className: "ev-fig" }, [
        el(
          "button",
          {
            type: "button",
            className: "ev-fig-plate",
            "aria-label": `Zoom ${ef.title}`,
            onClick: () => openLightbox(allLbItems, idx),
          },
          [el("img", { src: `/results-figures/${ef.filename}`, alt: ef.title, loading: "lazy" })]
        ),
        el("div", { className: "ev-fig-meta" }, [
          el("div", { className: "ev-fig-title-row" }, [
            el("h3", { className: "ev-fig-title", text: ef.title }),
            el("span", { className: "ev-fig-tag", text: ef.tag }),
          ]),
          el("figcaption", { className: "ev-fig-cap", text: ef.caption }),
        ]),
      ])
    );
  });

  // Selected Results Drawer (all 8 tables with clean web/-authored labels)
  const subtabs = $("drawerSubtabs");
  clear(subtabs);
  const available = EVIDENCE_TABLES.map((spec) => ({ spec, table: tables.find((t) => t.id === spec.id) })).filter((x) => x.table);
  available.forEach((item, idx) => {
    const btn = el("button", {
      type: "button",
      className: `subtab${idx === 0 ? " active" : ""}`,
      text: item.spec.label,
      onClick: () => {
        subtabs.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("active", b === btn));
        renderDrawerTable(item.table);
      },
    });
    subtabs.appendChild(btn);
  });
  if (available.length) renderDrawerTable(available[0].table);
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
  setText($("lbTitle"), item.title || "Image");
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
  $("lightbox").hidden = true;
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
  const res = state.result;
  const cropSrc = res
    ? res.demo_crop_url || imgSrcFromB64(res.crop_png_b64) || state.previewUrl
    : state.previewUrl || "/static/samples/sample_real_wiki.png";
  const dct = getDctLayer(res);
  const items = [
    { title: "Aligned face crop", src: cropSrc, dark: true, spectrum: false },
    { title: dct.label, src: dct.src, dark: true, spectrum: true },
  ];
  if (hasGradCam(res)) {
    items.push({ title: "Grad-CAM overlay", src: imgSrcFromB64(res.gradcam_png_b64), dark: true, spectrum: false });
  }
  const idx = state.viewMode === "dct" ? 1 : state.viewMode === "gradcam" && items[2] ? 2 : 0;
  openLightbox(items, idx);
}

// ============================================================================
// Bootstrap & Events
// ============================================================================
async function loadBootstrap() {
  if (state.demo) $("demoBanner").hidden = false;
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
        : [{ key: "e9_full", short_name: "Spectrum-Gated Hybrid (demo)", summary: "Demo fixture" }];
      for (const m of list) {
        modelSel.appendChild(el("option", { value: m.key, text: m.short_name || m.key }));
      }
      setStatus("ok", state.demo ? "Demo mode" : "Ready");
    }
    updateModelSummary();

    const distSel = $("distortionSelect");
    clear(distSel);
    for (const d of state.distortions) {
      distSel.appendChild(el("option", { value: d.key, text: d.label || readableDistortion(d.key) }));
    }

    const sGrid = $("samplesGrid");
    clear(sGrid);
    for (const s of state.samples) {
      const gt = String(s.ground_truth || "").toLowerCase();
      const isReal = gt === "authentic" || gt === "real";
      const isFake = gt === "synthetic" || gt === "fake";
      sGrid.appendChild(
        el(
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
              el("span", { className: `sample-gt ${isReal ? "real" : isFake ? "fake" : ""}`, text: s.ground_truth || "" }),
            ]),
          ]
        )
      );
    }
  } catch {
    setStatus("err", "API offline");
    showSystemBanner("API offline. Start the server with python app.py and reload.");
  }

  try {
    const resp = await fetch("/api/benchmarks");
    if (resp.ok) {
      const benchData = await resp.json();
      renderEvidence(benchData);
    }
  } catch {
    // Keep UI clean when offline
  }
}

function initEvents() {
  window.addEventListener("hashchange", () => applyRoute(false));

  // Evidence chapter stepper jump buttons
  document.querySelectorAll(".step-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.step);
      activateChapter(idx);
      const target = document.querySelector(`.story-chapter[data-chapter="${idx}"]`);
      if (target && window.innerWidth > 980) {
        target.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "center" });
      }
    });
  });

  // Full-page drag anywhere to upload
  let dragDepth = 0;
  const pageOverlay = $("pageDropOverlay");
  window.addEventListener("dragenter", (e) => {
    if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
      dragDepth++;
      pageOverlay.hidden = false;
    }
  });
  window.addEventListener("dragover", (e) => {
    if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
      e.preventDefault();
    }
  });
  window.addEventListener("dragleave", () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) pageOverlay.hidden = true;
  });
  window.addEventListener("drop", (e) => {
    dragDepth = 0;
    pageOverlay.hidden = true;
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) {
      e.preventDefault();
      loadSelectedFile(f, f.name);
      if (resolveRoute(window.location.hash) !== "inspect") window.location.hash = "#workbench";
    }
  });

  // Dropzone click & keyboard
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

  // Paste Ctrl+V
  window.addEventListener("paste", (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) {
          loadSelectedFile(f, "Pasted image");
          window.location.hash = "#workbench";
          break;
        }
      }
    }
  });

  $("clearBtn").addEventListener("click", clearSelection);
  $("modelSelect").addEventListener("change", updateModelSummary);
  $("analyzeBtn").addEventListener("click", runAnalyze);
  $("compareBtn").addEventListener("click", runCompare);
  $("stressBtn").addEventListener("click", runStressTest);
  $("skipRevealBtn").addEventListener("click", cancelReveal);
  $("clearHistoryBtn").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  // Viewer controls
  document.querySelectorAll(".vp-btn[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => applyViewerMode(btn.dataset.mode));
  });
  $("splitRange").addEventListener("input", (e) => setSplitPosition(e.target.value));
  $("dctChannel").addEventListener("change", (e) => {
    state.dctChannel = e.target.value;
    applyViewerMode(state.viewMode);
  });
  $("gradOpacity").addEventListener("input", (e) => {
    $("blendHeatImg").style.opacity = String(Number(e.target.value) / 100);
    setText($("gradOpacityVal"), `${e.target.value}%`);
  });
  $("expandBtn").addEventListener("click", expandCurrentViewer);

  // Lightbox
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
}

// Start
initEvents();
renderJuryChart($("juryWrap"), []);
renderStressCurve($("stressSvgWrap"), [], true);
renderHistory();
initHeroScene();
applyRoute(false);
loadBootstrap();

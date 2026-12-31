// Shared safe DOM helpers, formatters, and strictly opt-in ?demo=1 fixtures.

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "className") {
      node.className = String(v);
    } else if (k === "text") {
      node.textContent = String(v);
    } else if (k === "dataset" && typeof v === "object") {
      for (const [dk, dv] of Object.entries(v)) {
        node.dataset[dk] = String(dv);
      }
    } else if (k.startsWith("on") && typeof v === "function") {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (v === true) {
      node.setAttribute(k, "");
    } else {
      node.setAttribute(k, String(v));
    }
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

export function svgEl(tag, attrs = {}, children = []) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    node.setAttribute(k, String(v));
  }
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    if (typeof child === "string" || typeof child === "number") {
      node.appendChild(document.createTextNode(String(child)));
    } else {
      node.appendChild(child);
    }
  }
  return node;
}

export function clear(node) {
  if (!node) return;
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

export function setText(node, text) {
  if (node) node.textContent = text == null ? "" : String(text);
}

export function prefersReducedMotion() {
  return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatPct(prob, decimals = 1) {
  const n = Number(prob);
  if (!Number.isFinite(n)) return "--";
  return `${(n * 100).toFixed(decimals)}%`;
}

export function formatNum(val, decimals = 4) {
  const n = Number(val);
  if (!Number.isFinite(n)) return String(val ?? "");
  return n.toFixed(decimals);
}

export const MODEL_LABEL_MAP = {
  efficientnet_b0: "EfficientNet-B0",
  clip_vit_l14: "CLIP ViT-L/14",
  dual_branch: "Dual-Branch (E2)",
  dual_branch_distaug: "Dual-Branch DistAug (E5)",
  e9_b: "Spectrum Gate E9-b",
  e9_full: "Spectrum Gate E9-full",
  e9_a: "Spectrum Gate E9-a",
  xception: "Xception",
  resnet50: "ResNet-50",
  vit_base: "ViT-B/16",
};

export const MODEL_COLORS = {
  efficientnet_b0: "#FF5D6C",
  dual_branch: "#C87D55",
  e9_b: "#932667",
  clip_vit_l14: "#5AD8C4",
  e9_full: "#FCA50A",
  dual_branch_distaug: "#F7D060",
};

export const COLUMN_LABEL_MAP = {
  distortion_name: "Distortion condition",
  efficientnet_b0: "EfficientNet-B0",
  clip_vit_l14: "CLIP ViT-L/14",
  dual_branch: "Dual-Branch (E2)",
  dual_branch_distaug: "Dual-Branch DistAug (E5)",
  e9_b: "E9-b",
  e9_full: "E9-full",
  "Held-Out Generator": "Held-out generator",
  Model: "Model",
  Seeds: "Seeds",
  "ROC-AUC": "ROC-AUC",
  EER: "EER",
  "Acc@tau_val": "Acc at τ (val)",
  "Acc@tau_oracle": "Acc at τ (oracle)",
};

export const DISTORTION_LABEL_MAP = {
  jpeg_q90: "JPEG q90",
  jpeg_q70: "JPEG q70",
  jpeg_q50: "JPEG q50",
  jpeg_q30: "JPEG q30",
  resize_0_75: "Resize 0.75×",
  "resize_0.75": "Resize 0.75×",
  "resize_0.50": "Resize 0.50×",
  "resize_0.5": "Resize 0.50×",
  "resize_0.25": "Resize 0.25×",
  "blur_s0.5": "Blur σ=0.5",
  "blur_s1.0": "Blur σ=1.0",
  "blur_s2.0": "Blur σ=2.0",
  "noise_s0.01": "Noise σ=0.01",
  "noise_s0.03": "Noise σ=0.03",
  "noise_s0.05": "Noise σ=0.05",
  none: "Clean (none)",
};

export const GENERATOR_LABEL_MAP = {
  inpainting: "Inpainting",
  insight: "Insight",
  text2img: "Text-to-image",
};

export function readableModel(raw) {
  const key = String(raw ?? "").trim();
  return MODEL_LABEL_MAP[key] || key;
}

export function readableColumn(raw) {
  const key = String(raw ?? "").trim();
  return COLUMN_LABEL_MAP[key] || key.replaceAll("_", " ");
}

export function readableDistortion(raw) {
  const key = String(raw ?? "").trim();
  return DISTORTION_LABEL_MAP[key] || key.replaceAll("_", " ");
}

export function readableGenerator(raw) {
  const key = String(raw ?? "").trim();
  return GENERATOR_LABEL_MAP[key.toLowerCase()] || key;
}

/**
 * Normalize /api/benchmarks table objects.
 * app.py returns { columns: string[], rows: string[][] } (array of arrays).
 * Convert each row into an object keyed by columns so charts and tables read real values.
 */
export function normalizeTable(table) {
  if (!table || !Array.isArray(table.columns) || !Array.isArray(table.rows)) return table;
  const cols = table.columns;
  const rows = table.rows.map((row) => {
    if (row && typeof row === "object" && !Array.isArray(row)) return row;
    const obj = {};
    cols.forEach((col, i) => {
      obj[col] = Array.isArray(row) ? (row[i] ?? "") : "";
    });
    return obj;
  });
  return { ...table, rows };
}

export function isDemoMode() {
  return new URLSearchParams(window.location.search).get("demo") === "1";
}

export function trapFocus(container) {
  const selector = 'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])';
  function onKeyDown(e) {
    if (e.key !== "Tab") return;
    const items = Array.from(container.querySelectorAll(selector)).filter(
      (node) => !node.disabled && node.offsetParent !== null
    );
    if (!items.length) return;
    const first = items[0];
    const last = items[items.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }
  container.addEventListener("keydown", onKeyDown);
  return () => container.removeEventListener("keydown", onKeyDown);
}

export function makeVerdictIcon(isFake, size = 26) {
  const icon = svgEl("svg", {
    viewBox: "0 0 24 24",
    width: size,
    height: size,
    fill: "none",
    stroke: "currentColor",
    "stroke-width": "2.2",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    class: "verdict-icon",
    "aria-hidden": "true",
  });
  if (isFake) {
    icon.appendChild(
      svgEl("path", {
        d: "M12 3l9 16H3L12 3z",
      })
    );
    icon.appendChild(svgEl("line", { x1: "12", y1: "9", x2: "12", y2: "13.5" }));
    icon.appendChild(svgEl("circle", { cx: "12", cy: "16.5", r: "0.8", fill: "currentColor" }));
  } else {
    icon.appendChild(svgEl("circle", { cx: "12", cy: "12", r: "9" }));
    icon.appendChild(svgEl("path", { d: "M8.5 12.5l2.4 2.4 4.8-5.2" }));
  }
  return icon;
}

export function createDemoResult(modelKey = "e9_full", distortion = "none") {
  const isHybrid = modelKey === "e9_full" || modelKey === "e9_b";
  return {
    is_fake: true,
    verdict: "SYNTHETIC",
    prob_fake: 0.874,
    prob_real: 0.126,
    tau_val: 0.502,
    alpha: isHybrid ? 0.62 : null,
    crop_status: "Demo fixture",
    distortion_label: readableDistortion(distortion),
    device: "demo",
    elapsed_ms: 0,
    model_choice: modelKey,
    short_name: readableModel(modelKey),
    demo_crop_url: "/static/samples/sample_fake_inpainting.png",
    demo_dct_url: "/static/samples/sample_fake_inpainting_dct_y.png",
  };
}


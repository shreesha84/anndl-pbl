// Pure SVG charts using CSS variables from tokens.css.
// Every number comes directly from API tables or responses.

import {
  clear,
  el,
  svgEl,
  MODEL_COLORS,
  readableModel,
  readableDistortion,
  readableGenerator,
} from "./utils.js";

/**
 * Jury comparison: one marker per model on a shared 0%–100% axis, each with its own τ tick.
 */
export function renderJuryChart(container, rows) {
  clear(container);
  if (!Array.isArray(rows) || !rows.length) {
    container.appendChild(
      el("p", { className: "pane-empty", text: "Run compare models to plot every loaded checkpoint on a shared axis with its own threshold τ." })
    );
    return;
  }

  const W = 500;
  const rowH = 44;
  const padL = 175;
  const padR = 64;
  const padT = 22;
  const padB = 26;
  const plotW = W - padL - padR;
  const H = padT + rows.length * rowH + padB;
  const xFor = (p) => padL + Math.max(0, Math.min(1, Number(p))) * plotW;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: "100%",
    role: "img",
    "aria-label": "Jury comparison of models on a shared synthetic probability axis with each model's threshold",
  });

  for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
    const x = xFor(tick);
    svg.appendChild(
      svgEl("line", {
        x1: x,
        y1: padT - 4,
        x2: x,
        y2: H - padB,
        stroke: "var(--line)",
        "stroke-width": "1",
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x,
          y: H - 8,
          "text-anchor": "middle",
          fill: "var(--muted)",
          "font-size": "10",
          "font-family": "var(--font-mono)",
        },
        `${Math.round(tick * 100)}%`
      )
    );
  }

  rows.forEach((r, idx) => {
    const y = padT + idx * rowH + rowH / 2;
    const isFake = Boolean(r.is_fake);
    const col = isFake ? "var(--fake)" : "var(--real)";
    const prob = Number(r.prob_fake);
    const tau = Number(r.tau_val ?? 0.5);
    const label = String(r.short_name || readableModel(r.model_choice)).replace(/\(.*\)/, "").trim();

    svg.appendChild(
      svgEl(
        "text",
        {
          x: padL - 10,
          y: y + 4,
          "text-anchor": "end",
          fill: "var(--text)",
          "font-size": "11.5",
          "font-family": "var(--font-ui)",
        },
        label.length > 26 ? `${label.slice(0, 25)}…` : label
      )
    );

    // Axis track
    svg.appendChild(
      svgEl("line", {
        x1: padL,
        y1: y,
        x2: W - padR,
        y2: y,
        stroke: "var(--line)",
        "stroke-width": "2",
      })
    );

    // Model's own τ tick
    const tx = xFor(tau);
    svg.appendChild(
      svgEl("line", {
        x1: tx,
        y1: y - 10,
        x2: tx,
        y2: y + 10,
        stroke: "var(--text)",
        "stroke-width": "2",
      })
    );

    // Score marker
    const mx = xFor(prob);
    const marker = isFake
      ? svgEl("polygon", {
          points: `${mx},${y - 7} ${mx + 7},${y + 6} ${mx - 7},${y + 6}`,
          fill: col,
          stroke: "var(--bg)",
          "stroke-width": "1.5",
        })
      : svgEl("circle", {
          cx: mx,
          cy: y,
          r: "6.5",
          fill: col,
          stroke: "var(--bg)",
          "stroke-width": "1.5",
        });
    marker.appendChild(
      svgEl(
        "title",
        {},
        `${label}: ${(prob * 100).toFixed(1)}% vs τ ${(tau * 100).toFixed(1)}% (${isFake ? "Synthetic" : "Authentic"})`
      )
    );
    svg.appendChild(marker);

    svg.appendChild(
      svgEl(
        "text",
        {
          x: W - padR + 8,
          y: y + 4,
          fill: col,
          "font-size": "11",
          "font-family": "var(--font-mono)",
        },
        `${(prob * 100).toFixed(1)}%`
      )
    );
  });

  container.appendChild(svg);
}

/**
 * Stress curve (Clean -> JPEG q30 -> Blur s=2.0 -> Noise s=0.05)
 */
export function renderStressCurve(container, points, reducedMotion = false) {
  clear(container);
  if (!Array.isArray(points) || !points.length) {
    container.appendChild(
      el("p", { className: "pane-empty", text: "Run the stress test to trace this image's score across four distortion levels." })
    );
    return;
  }

  const W = 400;
  const H = 166;
  const padL = 42;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const tau = Number(points[0].tau_val ?? 0.5);
  const xFor = (i) => (points.length === 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW);
  const yFor = (p) => padT + (1 - Math.max(0, Math.min(1, Number(p)))) * plotH;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: "100%",
    role: "img",
    "aria-label": "Stress test score curve across four distortion levels",
  });

  for (const tick of [0, 0.5, 1]) {
    const y = yFor(tick);
    svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "var(--line)", "stroke-width": "1" }));
    svg.appendChild(
      svgEl("text", { x: padL - 8, y: y + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": "10.5", "font-family": "var(--font-mono)" }, `${Math.round(tick * 100)}%`)
    );
  }

  const tauY = yFor(tau);
  svg.appendChild(svgEl("line", { x1: padL, y1: tauY, x2: W - padR, y2: tauY, stroke: "var(--text)", "stroke-width": "1.2", "stroke-dasharray": "4 4", opacity: "0.75" }));

  const d = points.map((pt, i) => `${i === 0 ? "M" : "L"}${xFor(i).toFixed(1)},${yFor(pt.prob_fake).toFixed(1)}`).join(" ");
  const path = svgEl("path", { d, fill: "none", stroke: "var(--signal)", "stroke-width": "2.4", "stroke-linecap": "round", "stroke-linejoin": "round" });
  svg.appendChild(path);

  const dots = points.map((pt, i) => {
    const cx = xFor(i);
    const cy = yFor(pt.prob_fake);
    const col = pt.is_fake ? "var(--fake)" : "var(--real)";
    const c = svgEl("circle", { cx, cy, r: "5", fill: reducedMotion ? col : "var(--bg)", stroke: col, "stroke-width": "2.2", opacity: reducedMotion ? "1" : "0" });
    const vl = svgEl("text", { x: cx, y: cy < padT + 20 ? cy + 16 : cy - 10, "text-anchor": "middle", fill: "var(--text)", "font-size": "10", "font-family": "var(--font-mono)", opacity: reducedMotion ? "1" : "0" }, `${(Number(pt.prob_fake) * 100).toFixed(1)}%`);
    svg.appendChild(c);
    svg.appendChild(vl);
    svg.appendChild(svgEl("text", { x: cx, y: H - 10, "text-anchor": "middle", fill: "var(--muted)", "font-size": "10", "font-family": "var(--font-ui)" }, pt.label || pt.key));
    return { c, vl, col };
  });

  container.appendChild(svg);

  if (!reducedMotion && typeof path.getTotalLength === "function") {
    const len = path.getTotalLength();
    path.style.strokeDasharray = `${len}`;
    path.style.strokeDashoffset = `${len}`;
    requestAnimationFrame(() => {
      path.style.transition = "stroke-dashoffset 660ms cubic-bezier(.2,.8,.2,1)";
      path.style.strokeDashoffset = "0";
    });
    dots.forEach(({ c, vl, col }, idx) => {
      window.setTimeout(() => {
        c.style.transition = "opacity 180ms ease, fill 180ms ease";
        c.setAttribute("opacity", "1");
        c.setAttribute("fill", col);
        vl.setAttribute("opacity", "1");
      }, 130 + idx * 140);
    });
  }
}

/**
 * Chapter 1: In-domain ROC-AUC (table2_in_domain_summary.csv)
 */
export function renderInDomainChart(container, table) {
  clear(container);
  if (!table || !Array.isArray(table.rows) || !table.rows.length) {
    container.appendChild(el("p", { className: "pane-empty", text: "In-domain summary unavailable." }));
    return;
  }

  const parsed = table.rows
    .map((r) => {
      const m = String(r["ROC-AUC"] || "").match(/[\d.]+/);
      return {
        key: r["Model"],
        val: m ? Number(m[0]) : NaN,
        raw: r["ROC-AUC"],
      };
    })
    .filter((d) => Number.isFinite(d.val))
    .sort((a, b) => a.val - b.val);

  const MIN = 0.985;
  const MAX = 1.0;
  const W = 680;
  const rowH = 38;
  const padL = 190;
  const padR = 86;
  const padT = 22;
  const padB = 30;
  const plotW = W - padL - padR;
  const H = padT + parsed.length * rowH + padB;
  const xFor = (v) => padL + ((Math.max(MIN, Math.min(MAX, v)) - MIN) / (MAX - MIN)) * plotW;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: "100%",
    role: "img",
    "aria-label": "In-domain ROC-AUC on the 18,000-image test set",
  });

  for (const t of [0.985, 0.99, 0.995, 1.0]) {
    const x = xFor(t);
    svg.appendChild(svgEl("line", { x1: x, y1: padT - 4, x2: x, y2: H - padB + 4, stroke: "var(--line)", "stroke-width": "1" }));
    svg.appendChild(svgEl("text", { x, y: H - 10, "text-anchor": "middle", fill: "var(--muted)", "font-size": "11", "font-family": "var(--font-mono)" }, t.toFixed(3)));
  }

  parsed.forEach((d, i) => {
    const y = padT + i * rowH + rowH / 2;
    const isTop = d.key === "e9_b";
    const col = isTop ? "var(--inf-4)" : MODEL_COLORS[d.key] || "var(--inf-2)";
    svg.appendChild(
      svgEl("text", { x: padL - 12, y: y + 4, "text-anchor": "end", fill: isTop ? "var(--text)" : "var(--muted)", "font-size": "13", "font-weight": isTop ? "600" : "400", "font-family": "var(--font-ui)" }, readableModel(d.key))
    );
    svg.appendChild(
      svgEl("rect", { x: padL, y: y - 7, width: Math.max(4, xFor(d.val) - padL), height: "14", rx: "3", fill: col, opacity: isTop ? "1" : "0.78" })
    );
    svg.appendChild(
      svgEl("text", { x: W - padR + 10, y: y + 4, fill: isTop ? "var(--inf-4)" : "var(--text)", "font-size": "12", "font-family": "var(--font-mono)" }, d.val.toFixed(4))
    );
  });

  container.appendChild(svg);
}

/**
 * Chapter 2: Holds under pressure (13 distortion conditions, 0.40–1.00 axis)
 */
export function renderPressureAxis(container, distTable) {
  clear(container);
  if (!distTable || !Array.isArray(distTable.rows) || !distTable.rows.length) {
    return () => {};
  }

  const cols = distTable.columns || Object.keys(distTable.rows[0]);
  const distCol = cols[0];
  const modelCols = cols.slice(1);
  const rows = distTable.rows;

  const W = 540;
  const rowH = 38;
  const padL = 165;
  const padR = 62;
  const padT = 28;
  const padB = 30;
  const plotW = W - padL - padR;
  const H = padT + modelCols.length * rowH + padB;
  const MIN = 0.4;
  const MAX = 1.0;
  const xFor = (v) => padL + ((Math.max(MIN, Math.min(MAX, Number(v))) - MIN) / (MAX - MIN)) * plotW;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: "100%",
    role: "img",
    "aria-label": "ROC-AUC across models under the selected distortion",
  });

  for (const t of [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) {
    const x = xFor(t);
    const isChance = Math.abs(t - 0.5) < 0.001;
    svg.appendChild(
      svgEl("line", {
        x1: x,
        y1: padT - 4,
        x2: x,
        y2: H - padB + 4,
        stroke: isChance ? "var(--fake)" : "var(--line)",
        "stroke-width": isChance ? "1.5" : "1",
        "stroke-dasharray": isChance ? "5 4" : null,
      })
    );
    svg.appendChild(svgEl("text", { x, y: H - 10, "text-anchor": "middle", fill: isChance ? "var(--fake)" : "var(--muted)", "font-size": "10.5", "font-family": "var(--font-mono)" }, t.toFixed(1)));
    if (isChance) {
      svg.appendChild(svgEl("text", { x, y: 15, "text-anchor": "middle", fill: "var(--fake)", "font-size": "10.5", "font-family": "var(--font-ui)" }, "0.50"));
    }
  }

  const markers = modelCols.map((key, i) => {
    const y = padT + i * rowH + rowH / 2;
    svg.appendChild(svgEl("text", { x: padL - 10, y: y + 4, "text-anchor": "end", fill: "var(--text)", "font-size": "12", "font-family": "var(--font-ui)" }, readableModel(key)));
    svg.appendChild(svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "var(--line)", "stroke-width": "1" }));
    const g = svgEl("g");
    g.style.transition = "transform 280ms cubic-bezier(.2,.8,.2,1)";
    g.appendChild(svgEl("circle", { cx: 0, cy: y, r: "6.5", fill: MODEL_COLORS[key] || "var(--signal)", stroke: "var(--bg)", "stroke-width": "2" }));
    const txt = svgEl("text", { x: W - padR + 8, y: y + 4, fill: "var(--text)", "font-size": "11.5", "font-family": "var(--font-mono)" }, "--");
    svg.appendChild(g);
    svg.appendChild(txt);
    return { key, g, txt };
  });

  container.appendChild(svg);

  return function update(idx) {
    const row = rows[Math.max(0, Math.min(rows.length - 1, idx))];
    for (const m of markers) {
      const val = Number(row[m.key]);
      if (!Number.isFinite(val)) continue;
      m.g.style.transform = `translateX(${xFor(val).toFixed(1)}px)`;
      m.txt.textContent = val.toFixed(3);
    }
    return row[distCol];
  };
}

/**
 * Chapter 3: Leave-one-generator-out dot plot
 */
export function renderLogoDotPlot(legendContainer, plotContainer, logoTable) {
  clear(legendContainer);
  clear(plotContainer);
  if (!logoTable || !Array.isArray(logoTable.rows) || !logoTable.rows.length) return;

  const rows = logoTable.rows;
  const generators = Array.from(new Set(rows.map((r) => r["Held-Out Generator"])));
  const models = Array.from(new Set(rows.map((r) => r["Model"])));

  for (const m of models) {
    legendContainer.appendChild(
      el("span", { className: "legend-item" }, [
        el("span", { className: "legend-dot", style: `background:${MODEL_COLORS[m] || "var(--signal)"}` }),
        el("span", { text: readableModel(m) }),
      ])
    );
  }

  const aucs = rows.map((r) => Number(r["ROC-AUC"])).filter(Number.isFinite);
  const MIN = Math.max(0.4, Math.floor((Math.min(...aucs) - 0.03) * 20) / 20);
  const MAX = 1.0;

  const W = 680;
  const rowH = 68;
  const padL = 135;
  const padR = 26;
  const padT = 20;
  const padB = 34;
  const plotW = W - padL - padR;
  const H = padT + generators.length * rowH + padB;
  const xFor = (v) => padL + ((Math.max(MIN, Math.min(MAX, Number(v))) - MIN) / (MAX - MIN)) * plotW;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: "100%",
    role: "img",
    "aria-label": "Leave-one-generator-out ROC-AUC dot plot",
  });

  for (let t = MIN; t <= MAX + 0.001; t += 0.05) {
    const val = Math.round(t * 100) / 100;
    const x = xFor(val);
    svg.appendChild(svgEl("line", { x1: x, y1: padT - 4, x2: x, y2: H - padB + 4, stroke: "var(--line)", "stroke-width": "1" }));
    svg.appendChild(svgEl("text", { x, y: H - 10, "text-anchor": "middle", fill: "var(--muted)", "font-size": "10.5", "font-family": "var(--font-mono)" }, val.toFixed(2)));
  }

  generators.forEach((gen, gi) => {
    const yBase = padT + gi * rowH + rowH / 2;
    svg.appendChild(svgEl("text", { x: padL - 12, y: yBase + 4, "text-anchor": "end", fill: "var(--text)", "font-size": "13.5", "font-weight": "500", "font-family": "var(--font-ui)" }, readableGenerator(gen)));
    svg.appendChild(svgEl("line", { x1: padL, y1: yBase, x2: W - padR, y2: yBase, stroke: "var(--line)", "stroke-width": "1.2" }));

    const genRows = rows.filter((r) => r["Held-Out Generator"] === gen).sort((a, b) => Number(a["ROC-AUC"]) - Number(b["ROC-AUC"]));
    genRows.forEach((r, idx) => {
      const val = Number(r["ROC-AUC"]);
      const cx = xFor(val);
      const offsetY = (idx % 2 === 0 ? -1 : 1) * 15;
      const color = MODEL_COLORS[r["Model"]] || "var(--signal)";
      const circle = svgEl("circle", { cx, cy: yBase, r: "6.5", fill: color, stroke: "var(--bg)", "stroke-width": "2" });
      circle.appendChild(svgEl("title", {}, `${readableGenerator(gen)} — ${readableModel(r["Model"])}: ${val.toFixed(4)}`));
      svg.appendChild(circle);
      svg.appendChild(svgEl("text", { x: cx, y: yBase + (offsetY > 0 ? 22 : -13), "text-anchor": "middle", fill: "var(--muted)", "font-size": "10", "font-family": "var(--font-mono)" }, val.toFixed(3)));
    });
  });

  plotContainer.appendChild(svg);
}

/**
 * Chapter 4: Travels further — Kaggle 140k comparison (E9-b vs Frozen CLIP)
 */
export function renderKaggleChart(container, crossTable) {
  clear(container);
  const rows = (crossTable && crossTable.rows ? crossTable.rows : []).filter(
    (r) => String(r["Dataset"]).toLowerCase() === "kaggle_140k" && (r["Model"] === "e9_b" || r["Model"] === "clip_vit_l14")
  );
  if (!rows.length) {
    container.appendChild(el("p", { className: "pane-empty", text: "Kaggle 140k results unavailable." }));
    return;
  }

  const ordered = rows.sort((a, b) => Number(a["ROC-AUC"]) - Number(b["ROC-AUC"]));
  const W = 640;
  const H = 180;
  const padL = 200;
  const padR = 90;
  const padT = 26;
  const padB = 34;
  const plotW = W - padL - padR;
  const MIN = 0.5;
  const MAX = 0.9;
  const xFor = (v) => padL + ((Math.max(MIN, Math.min(MAX, Number(v))) - MIN) / (MAX - MIN)) * plotW;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: "100%",
    role: "img",
    "aria-label": "Kaggle 140k transfer ROC-AUC comparison",
  });

  for (const t of [0.5, 0.6, 0.7, 0.8, 0.9]) {
    const x = xFor(t);
    svg.appendChild(svgEl("line", { x1: x, y1: padT - 6, x2: x, y2: H - padB + 4, stroke: "var(--line)", "stroke-width": "1" }));
    svg.appendChild(svgEl("text", { x, y: H - 10, "text-anchor": "middle", fill: "var(--muted)", "font-size": "11", "font-family": "var(--font-mono)" }, t.toFixed(1)));
  }

  ordered.forEach((r, i) => {
    const y = padT + i * 54 + 24;
    const val = Number(r["ROC-AUC"]);
    const isHybrid = r["Model"] === "e9_b";
    svg.appendChild(svgEl("text", { x: padL - 12, y: y + 5, "text-anchor": "end", fill: "var(--text)", "font-size": "13.5", "font-weight": isHybrid ? "600" : "400", "font-family": "var(--font-ui)" }, isHybrid ? "Spectrum-Gated Hybrid" : "Frozen CLIP ViT-L/14"));
    svg.appendChild(svgEl("rect", { x: padL, y: y - 12, width: Math.max(8, xFor(val) - padL), height: "24", rx: "4", fill: isHybrid ? "var(--inf-4)" : "var(--real)" }));
    svg.appendChild(svgEl("text", { x: W - padR + 12, y: y + 5, fill: isHybrid ? "var(--inf-4)" : "var(--real)", "font-size": "13.5", "font-family": "var(--font-mono)", "font-weight": "600" }, val.toFixed(4)));
  });

  container.appendChild(svg);
}

/**
 * Chapter 5: Animated SVG diagram (face splits into CLIP and DCT streams joined by gate α)
 */
export function renderMethodologyDiagram(container) {
  clear(container);
  const svg = svgEl("svg", {
    viewBox: "0 0 700 190",
    width: "100%",
    role: "img",
    "aria-label": "Dual-branch spectrum-gated detector architecture",
  });

  const box = (x, y, w, h, title, sub, stroke) => {
    const g = svgEl("g");
    g.appendChild(svgEl("rect", { x, y, width: w, height: h, rx: "6", fill: "var(--bg)", stroke, "stroke-width": "1.6" }));
    g.appendChild(svgEl("text", { x: x + w / 2, y: y + h / 2 - 4, "text-anchor": "middle", fill: "var(--text)", "font-size": "12.5", "font-weight": "600", "font-family": "var(--font-display)" }, title));
    g.appendChild(svgEl("text", { x: x + w / 2, y: y + h / 2 + 12, "text-anchor": "middle", fill: "var(--muted)", "font-size": "10.5", "font-family": "var(--font-mono)" }, sub));
    return g;
  };

  for (const [d, stroke] of [
    ["M140,95 C176,95 176,46 212,46", "var(--inf-2)"],
    ["M140,95 C176,95 176,144 212,144", "var(--inf-4)"],
    ["M398,46 C434,46 434,84 468,84", "var(--inf-2)"],
    ["M398,144 C434,144 434,106 468,106", "var(--inf-4)"],
    ["M586,95 L612,95", "var(--real)"],
  ]) {
    svg.appendChild(svgEl("path", { d, fill: "none", stroke, "stroke-width": "2.2", class: "flow-dash" }));
  }

  svg.appendChild(box(12, 64, 128, 62, "Aligned face", "224 × 224 RGB", "var(--line)"));
  svg.appendChild(box(212, 16, 186, 60, "Frozen CLIP ViT-L/14", "Semantic stream", "var(--inf-2)"));
  svg.appendChild(box(212, 114, 186, 60, "YCbCr 2D DCT CNN", "Frequency stream", "var(--inf-4)"));
  svg.appendChild(box(468, 64, 118, 62, "Gate α(x)", "Adaptive blend", "var(--inf-4)"));
  svg.appendChild(box(612, 64, 76, 62, "Score", "vs τ", "var(--real)"));

  container.appendChild(svg);
}

// Pure SVG charts using CSS variables from tokens.css.
// No hard-coded light-theme colors, no animation libraries.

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
 * 1) Stress curve (Clean -> JPEG q30 -> Blur s=2.0 -> Noise s=0.05)
 * Line draws left to right with stroke-dashoffset; points turn --real or --fake as they land.
 */
export function renderStressCurve(container, points, reducedMotion = false) {
  clear(container);
  if (!Array.isArray(points) || points.length === 0) {
    container.appendChild(
      el("p", { className: "pane-empty", text: "Run the stress test to see how the score shifts across distortions." })
    );
    return;
  }

  const W = 420;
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
    "aria-label": "Stress test probability curve across distortion levels",
  });

  // Grid lines
  for (const tick of [0, 0.5, 1]) {
    const y = yFor(tick);
    svg.appendChild(
      svgEl("line", {
        x1: padL,
        y1: y,
        x2: W - padR,
        y2: y,
        stroke: "var(--line)",
        "stroke-width": "1",
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: padL - 8,
          y: y + 4,
          "text-anchor": "end",
          fill: "var(--muted)",
          "font-size": "11",
          "font-family": "var(--font-mono)",
        },
        `${Math.round(tick * 100)}%`
      )
    );
  }

  // Threshold tau line
  const tauY = yFor(tau);
  svg.appendChild(
    svgEl("line", {
      x1: padL,
      y1: tauY,
      x2: W - padR,
      y2: tauY,
      stroke: "var(--text)",
      "stroke-width": "1.2",
      "stroke-dasharray": "4 4",
      opacity: "0.75",
    })
  );
  svg.appendChild(
    svgEl(
      "text",
      {
        x: W - padR,
        y: Math.max(padT + 10, tauY - 5),
        "text-anchor": "end",
        fill: "var(--text)",
        "font-size": "10",
        "font-family": "var(--font-mono)",
      },
      `τ ${tau.toFixed(2)}`
    )
  );

  // Polyline path
  const d = points
    .map((pt, i) => `${i === 0 ? "M" : "L"}${xFor(i).toFixed(1)},${yFor(pt.prob_fake).toFixed(1)}`)
    .join(" ");

  const path = svgEl("path", {
    d,
    fill: "none",
    stroke: "var(--signal)",
    "stroke-width": "2.4",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
  });
  svg.appendChild(path);

  // Points + labels
  const dots = points.map((pt, i) => {
    const cx = xFor(i);
    const cy = yFor(pt.prob_fake);
    const col = pt.is_fake ? "var(--fake)" : "var(--real)";
    const circle = svgEl("circle", {
      cx,
      cy,
      r: "5.5",
      fill: reducedMotion ? col : "var(--bg)",
      stroke: col,
      "stroke-width": "2.2",
      opacity: reducedMotion ? "1" : "0",
    });
    const valLbl = svgEl(
      "text",
      {
        x: cx,
        y: cy < padT + 20 ? cy + 16 : cy - 10,
        "text-anchor": "middle",
        fill: "var(--text)",
        "font-size": "10",
        "font-family": "var(--font-mono)",
        opacity: reducedMotion ? "1" : "0",
      },
      `${(Number(pt.prob_fake) * 100).toFixed(1)}%`
    );
    const xLbl = svgEl(
      "text",
      {
        x: cx,
        y: H - 10,
        "text-anchor": "middle",
        fill: "var(--muted)",
        "font-size": "10.5",
        "font-family": "var(--font-ui)",
      },
      pt.label || pt.key
    );
    svg.appendChild(circle);
    svg.appendChild(valLbl);
    svg.appendChild(xLbl);
    return { circle, valLbl, col };
  });

  container.appendChild(svg);

  if (!reducedMotion && typeof path.getTotalLength === "function") {
    const len = path.getTotalLength();
    path.style.strokeDasharray = `${len}`;
    path.style.strokeDashoffset = `${len}`;
    requestAnimationFrame(() => {
      path.style.transition = "stroke-dashoffset 680ms cubic-bezier(.2,.8,.2,1)";
      path.style.strokeDashoffset = "0";
    });
    dots.forEach(({ circle, valLbl, col }, idx) => {
      const delay = 140 + idx * 145;
      window.setTimeout(() => {
        circle.style.transition = "opacity 180ms ease, fill 180ms ease";
        circle.setAttribute("opacity", "1");
        circle.setAttribute("fill", col);
        valLbl.style.transition = "opacity 180ms ease";
        valLbl.setAttribute("opacity", "1");
      }, delay);
    });
  }
}

/**
 * 2) Benchmarks "the collapse" explorer
 * Interactive slider + 13 distortion chips stepping through table3_e4_e5_e9_distortions.csv.
 * Axis ranges from 0.40 to 1.00 with a labelled 0.50 chance line.
 */
export function renderCollapseExplorer(controlsContainer, axisContainer, distTable) {
  clear(controlsContainer);
  clear(axisContainer);

  if (!distTable || !Array.isArray(distTable.rows) || !distTable.rows.length) {
    axisContainer.appendChild(el("p", { className: "pane-empty", text: "Distortion benchmark data is unavailable." }));
    return;
  }

  const columns = distTable.columns || Object.keys(distTable.rows[0]);
  const distCol = columns[0];
  const modelCols = columns.slice(1);
  const rows = distTable.rows;

  // Start at noise_s0.05 or last row so the collapse is immediately tangible on click or inspection
  let activeIdx = Math.max(
    0,
    rows.findIndex((r) => String(r[distCol]).includes("noise_s0.05"))
  );
  if (activeIdx === -1) activeIdx = 0;

  const currentLabel = el("div", { className: "collapse-current" });
  const slider = el("input", {
    type: "range",
    min: "0",
    max: String(rows.length - 1),
    step: "1",
    value: String(activeIdx),
    "aria-label": "Select distortion condition",
  });
  const stepHint = el("span", { className: "mono", text: `${activeIdx + 1}/${rows.length}` });
  const chipsWrap = el("div", { className: "collapse-chips", role: "group", "aria-label": "Distortion conditions" });

  const chipBtns = rows.map((row, idx) => {
    const rawName = row[distCol];
    const btn = el("button", {
      type: "button",
      className: "chip-btn",
      text: readableDistortion(rawName),
      onClick: () => update(idx),
    });
    chipsWrap.appendChild(btn);
    return btn;
  });

  controlsContainer.appendChild(
    el("div", { className: "collapse-top" }, [
      currentLabel,
      stepHint,
    ])
  );
  controlsContainer.appendChild(
    el("div", { className: "collapse-slider-row" }, [
      el("span", { className: "field-label", text: "Mild" }),
      slider,
      el("span", { className: "field-label", text: "Severe" }),
    ])
  );
  controlsContainer.appendChild(chipsWrap);

  // SVG horizontal axis (0.40 -> 1.00)
  const W = 820;
  const rowH = 38;
  const padL = 200;
  const padR = 68;
  const padT = 30;
  const padB = 34;
  const plotW = W - padL - padR;
  const H = padT + modelCols.length * rowH + padB;
  const MIN = 0.4;
  const MAX = 1.0;
  const xFor = (v) => padL + ((Math.max(MIN, Math.min(MAX, Number(v))) - MIN) / (MAX - MIN)) * plotW;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: "100%",
    role: "img",
    "aria-label": "ROC-AUC by model under the selected distortion condition",
  });

  // Grid ticks
  for (const tick of [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) {
    const x = xFor(tick);
    const isChance = Math.abs(tick - 0.5) < 0.001;
    svg.appendChild(
      svgEl("line", {
        x1: x,
        y1: padT - 6,
        x2: x,
        y2: H - padB + 4,
        stroke: isChance ? "var(--fake)" : "var(--line)",
        "stroke-width": isChance ? "1.6" : "1",
        "stroke-dasharray": isChance ? "5 4" : null,
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x,
          y: H - 10,
          "text-anchor": "middle",
          fill: isChance ? "var(--fake)" : "var(--muted)",
          "font-size": "11",
          "font-family": "var(--font-mono)",
        },
        tick.toFixed(1)
      )
    );
    if (isChance) {
      svg.appendChild(
        svgEl(
          "text",
          {
            x,
            y: 16,
            "text-anchor": "middle",
            fill: "var(--fake)",
            "font-size": "11",
            "font-family": "var(--font-ui)",
          },
          "Chance (0.50)"
        )
      );
    }
  }

  const markers = modelCols.map((colKey, i) => {
    const y = padT + i * rowH + rowH / 2;
    const color = MODEL_COLORS[colKey] || "var(--signal)";

    svg.appendChild(
      svgEl(
        "text",
        {
          x: padL - 14,
          y: y + 4,
          "text-anchor": "end",
          fill: "var(--text)",
          "font-size": "13",
          "font-family": "var(--font-ui)",
        },
        readableModel(colKey)
      )
    );

    svg.appendChild(
      svgEl("line", {
        x1: padL,
        y1: y,
        x2: W - padR,
        y2: y,
        stroke: "var(--line)",
        "stroke-width": "1",
      })
    );

    const g = svgEl("g", { class: "collapse-marker" });
    g.appendChild(
      svgEl("circle", {
        cx: 0,
        cy: y,
        r: "7",
        fill: color,
        stroke: "var(--bg)",
        "stroke-width": "2",
      })
    );
    const valText = svgEl(
      "text",
      {
        x: W - padR + 12,
        y: y + 4,
        fill: "var(--text)",
        "font-size": "12",
        "font-family": "var(--font-mono)",
      },
      "--"
    );
    svg.appendChild(g);
    svg.appendChild(valText);
    return { colKey, g, valText };
  });

  axisContainer.appendChild(svg);

  function update(idx) {
    activeIdx = Math.max(0, Math.min(rows.length - 1, idx));
    slider.value = String(activeIdx);
    const row = rows[activeIdx];
    currentLabel.textContent = readableDistortion(row[distCol]);
    stepHint.textContent = `${activeIdx + 1} / ${rows.length}`;
    chipBtns.forEach((btn, i) => btn.classList.toggle("active", i === activeIdx));

    for (const m of markers) {
      const val = Number(row[m.colKey]);
      if (!Number.isFinite(val)) {
        m.valText.textContent = "n/a";
        continue;
      }
      const x = xFor(val);
      m.g.style.transform = `translateX(${x.toFixed(1)}px)`;
      m.valText.textContent = val.toFixed(4);
    }
  }

  slider.addEventListener("input", () => update(Number(slider.value)));
  update(activeIdx);
}

/**
 * 3) Unseen-generator dot plot (replaces truncated 0.80 bar chart)
 * One row per held-out generator, one colored dot per model.
 */
export function renderLogoDotPlot(legendContainer, plotContainer, logoTable) {
  clear(legendContainer);
  clear(plotContainer);

  if (!logoTable || !Array.isArray(logoTable.rows) || !logoTable.rows.length) {
    plotContainer.appendChild(el("p", { className: "pane-empty", text: "Unseen-generator data is unavailable." }));
    return;
  }

  const rows = logoTable.rows;
  const generators = Array.from(new Set(rows.map((r) => r["Held-Out Generator"])));
  const models = Array.from(new Set(rows.map((r) => r["Model"])));

  for (const m of models) {
    const color = MODEL_COLORS[m] || "var(--signal)";
    legendContainer.appendChild(
      el("span", { className: "legend-item" }, [
        el("span", { className: "legend-dot", style: `background:${color}` }),
        el("span", { text: readableModel(m) }),
      ])
    );
  }

  // Compute dynamic min rounded down to nearest 0.05 (so honest scale without hiding differences)
  const aucs = rows.map((r) => Number(r["ROC-AUC"])).filter(Number.isFinite);
  const dataMin = aucs.length ? Math.min(...aucs) : 0.5;
  const MIN = Math.max(0.4, Math.floor((dataMin - 0.03) * 20) / 20);
  const MAX = 1.0;

  const W = 820;
  const rowH = 68;
  const padL = 150;
  const padR = 32;
  const padT = 24;
  const padB = 34;
  const plotW = W - padL - padR;
  const H = padT + generators.length * rowH + padB;
  const xFor = (v) => padL + ((Math.max(MIN, Math.min(MAX, Number(v))) - MIN) / (MAX - MIN)) * plotW;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: "100%",
    role: "img",
    "aria-label": "Unseen-generator ROC-AUC dot plot across three held-out generators",
  });

  // Ticks
  const step = MAX - MIN > 0.3 ? 0.1 : 0.05;
  for (let t = MIN; t <= MAX + 0.0001; t += step) {
    const val = Math.round(t * 100) / 100;
    const x = xFor(val);
    svg.appendChild(
      svgEl("line", {
        x1: x,
        y1: padT - 4,
        x2: x,
        y2: H - padB + 4,
        stroke: "var(--line)",
        "stroke-width": "1",
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x,
          y: H - 10,
          "text-anchor": "middle",
          fill: "var(--muted)",
          "font-size": "11",
          "font-family": "var(--font-mono)",
        },
        val.toFixed(2)
      )
    );
  }

  generators.forEach((gen, gi) => {
    const yBase = padT + gi * rowH + rowH / 2;
    svg.appendChild(
      svgEl(
        "text",
        {
          x: padL - 16,
          y: yBase + 4,
          "text-anchor": "end",
          fill: "var(--text)",
          "font-size": "14",
          "font-weight": "500",
          "font-family": "var(--font-ui)",
        },
        readableGenerator(gen)
      )
    );
    svg.appendChild(
      svgEl("line", {
        x1: padL,
        y1: yBase,
        x2: W - padR,
        y2: yBase,
        stroke: "var(--line)",
        "stroke-width": "1.2",
      })
    );

    const genRows = rows
      .filter((r) => r["Held-Out Generator"] === gen)
      .sort((a, b) => Number(a["ROC-AUC"]) - Number(b["ROC-AUC"]));

    genRows.forEach((r, idx) => {
      const val = Number(r["ROC-AUC"]);
      if (!Number.isFinite(val)) return;
      const cx = xFor(val);
      // Slight vertical stagger if dots are close so labels never collide
      const offsetY = (idx % 2 === 0 ? -1 : 1) * 14;
      const color = MODEL_COLORS[r["Model"]] || "var(--signal)";

      svg.appendChild(
        svgEl("line", {
          x1: cx,
          y1: yBase,
          x2: cx,
          y2: yBase + (offsetY > 0 ? 8 : -8),
          stroke: color,
          "stroke-width": "1",
          opacity: "0.5",
        })
      );
      const circle = svgEl("circle", {
        cx,
        cy: yBase,
        r: "6.5",
        fill: color,
        stroke: "var(--bg)",
        "stroke-width": "2",
      });
      circle.appendChild(
        svgEl("title", {}, `${readableGenerator(gen)} — ${readableModel(r["Model"])}: ${val.toFixed(4)} ROC-AUC`)
      );
      svg.appendChild(circle);

      svg.appendChild(
        svgEl(
          "text",
          {
            x: cx,
            y: yBase + (offsetY > 0 ? 22 : -13),
            "text-anchor": "middle",
            fill: "var(--muted)",
            "font-size": "10",
            "font-family": "var(--font-mono)",
          },
          val.toFixed(3)
        )
      );
    });
  });

  plotContainer.appendChild(svg);
}

/**
 * 4) Methodology animated SVG architecture diagram
 * Face splits into Frozen CLIP ViT-L/14 and 3-channel YCbCr 2D DCT branches joined by Gate α(x).
 */
export function renderMethodologyDiagram(container) {
  clear(container);
  const svg = svgEl("svg", {
    viewBox: "0 0 740 240",
    width: "100%",
    role: "img",
    "aria-label": "Dual-branch spectrum-gated detector architecture diagram",
  });

  const box = (x, y, w, h, title, sub, stroke = "var(--line)") => {
    const g = svgEl("g");
    g.appendChild(
      svgEl("rect", {
        x,
        y,
        width: w,
        height: h,
        rx: "6",
        fill: "var(--bg)",
        stroke,
        "stroke-width": "1.6",
      })
    );
    g.appendChild(
      svgEl(
        "text",
        {
          x: x + w / 2,
          y: y + h / 2 - (sub ? 5 : -4),
          "text-anchor": "middle",
          fill: "var(--text)",
          "font-size": "13",
          "font-weight": "600",
          "font-family": "var(--font-display)",
        },
        title
      )
    );
    if (sub) {
      g.appendChild(
        svgEl(
          "text",
          {
            x: x + w / 2,
            y: y + h / 2 + 13,
            "text-anchor": "middle",
            fill: "var(--muted)",
            "font-size": "11",
            "font-family": "var(--font-mono)",
          },
          sub
        )
      );
    }
    return g;
  };

  // Animated flow paths
  const flows = [
    ["M156,120 C192,120 192,62 228,62", "var(--spectrum)"],
    ["M156,120 C192,120 192,178 228,178", "var(--signal)"],
    ["M418,62 C454,62 454,108 486,108", "var(--spectrum)"],
    ["M418,178 C454,178 454,132 486,132", "var(--signal)"],
    ["M612,120 L642,120", "var(--real)"],
  ];
  for (const [d, stroke] of flows) {
    svg.appendChild(
      svgEl("path", {
        d,
        fill: "none",
        stroke,
        "stroke-width": "2.2",
        class: "flow-dash",
      })
    );
  }

  svg.appendChild(box(16, 86, 140, 68, "Aligned face", "224 × 224 RGB", "var(--line)"));
  svg.appendChild(box(228, 28, 190, 68, "Frozen CLIP ViT-L/14", "Semantic features", "var(--spectrum)"));
  svg.appendChild(box(228, 144, 190, 68, "YCbCr 2D DCT CNN", "Frequency residuals", "var(--signal)"));
  svg.appendChild(box(486, 86, 126, 68, "Gate α(x)", "Per-image blend", "var(--signal)"));
  svg.appendChild(box(642, 86, 84, 68, "Verdict", "vs τ", "var(--real)"));

  container.appendChild(svg);
}


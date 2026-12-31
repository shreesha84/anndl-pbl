---
name: forensic-ui
description: Design and motion rules for the Deepfake Forensic Inspector frontend. Use for any change in web/.
---

## 2. Design direction: "the frequency light table"

The idea of this project: fakes that look convincing to the eye leave traces in the frequency domain. The UI should let people *see* that. The face and its DCT spectrum are the hero. Everything else stays quiet.

**Colour** (from the inferno colormap the spectra already use). Define as CSS variables, dark theme only:

| Token | Hex | Use |
|---|---|---|
| `--bg` | `#100C1F` | page |
| `--surface` | `#1A1530` | work areas |
| `--line` | `#302950` | dividers |
| `--text` | `#EFECF8` | primary text |
| `--muted` | `#A8A1C4` | secondary text |
| `--signal` | `#FCA50A` | primary action, active state |
| `--spectrum` | `#932667` | data and glow, never small text |
| `--real` | `#5AD8C4` | authentic |
| `--fake` | `#FF5D6C` | synthetic |

Real and fake must also differ by word and icon, never colour alone.

**Type** (Google Fonts, with system fallbacks): Bricolage Grotesque for headings and the big verdict, Instrument Sans for UI and body, IBM Plex Mono only for numbers in tables and readouts. Use tabular figures. Scale: 13, 15, 18, 24, 36, 64px.

**Layout** (desktop):

```
+--------------------------------------------------------------+
| name            Inspect  Benchmarks  Figures  Method   status|
+---------------+------------------------------+---------------+
| image input   |                              | verdict       |
| samples       |   LARGE VIEWER (square)      | probability   |
| model         |   face <-> spectrum / CAM    | vs threshold  |
| distortion    |                              | gate split    |
| Run analysis  |   layer switcher             | details       |
+---------------+------------------------------+---------------+
| stress curve | model comparison | session history            |
+--------------------------------------------------------------+
```

Below 980px: one column, in the order input, viewer, verdict, the rest.

**Avoid:** grids of identical rounded cards, gradient text, glassmorphism everywhere, neon glow on every border, all-caps tracked labels, small labels above every heading, strings joined with middle dots, emoji, floating blobs, fade-up on every section, hover lift on everything. Use space and thin dividers to group. Spend the boldness on the viewer.

## 3. Signature moments (make these superb)

1. **Idle viewer:** a sample face with a slow vertical sweep that reveals its real DCT spectrum behind it, with a short line: "What the eye misses, the spectrum keeps." Generate the spectrum PNGs for the four files in `web/samples/` once, using `compute_ycbcr_dct_previews` from `app.py`, and save them as static assets. Pause the sweep when the tab is hidden or an image is loaded.
2. **While analysing:** a scan line passes over the user's image with a fine grid. It is indeterminate. Do not show fake progress or fake processing steps. If the request passes 8 seconds, say "First run of a hybrid model downloads CLIP weights. This can take a while."
3. **Result reveal** (about 900ms in total, interruptible): the split curtain wipes across to the Grad-CAM or DCT layer, the probability counts up, the marker travels along a horizontal scale and settles relative to the threshold τ, then the verdict word appears and the gate bar fills.
4. **Split viewer:** drag with mouse, touch or arrow keys. Smooth crossfade between layers. Upscale the 224px images with `image-rendering: pixelated` for spectra only.
5. **Stress test:** the line draws from Clean to Noise, each point turning real or fake colour as it lands, with the threshold drawn across.
6. **Benchmarks, "the collapse" explorer:** using the distortion table from `/api/benchmarks`, let the user step through the 13 distortion conditions with a slider or chips while each model's ROC-AUC marker moves on a 0.4 to 1.0 axis with a labelled 0.5 chance line. The viewer should feel the clean CNN fall to about 0.50 under noise σ=0.05 while the robust models hold.

## 4. Other screens

- **Unseen-generator chart:** replace the bars that start at 0.80 with a dot plot (one row per generator, one dot per model). A truncated bar chart exaggerates the gaps.
- **Benchmark tables:** readable names for columns and models, sticky header and first column, heatmap with numbers always visible, horizontal scroll inside its own container.
- **Figures:** an editorial gallery. The plots have white backgrounds, so mount each on a white plate with padding. Lightbox with zoom, arrow keys, Escape and focus trap.
- **Methodology:** a readable column with an animated SVG diagram of the model (face splits into frozen CLIP and YCbCr DCT branches, joined by gate α). Keep the hypothesis scorecard, including the "Not supported" results, and all limitations.

## 5. Motion rules

- CSS transitions, Web Animations API, SVG and View Transitions (with fallback) only.
- Micro interactions 120 to 200ms, layout changes 250 to 400ms, ease `cubic-bezier(.2,.8,.2,1)`.
- Animate `transform`, `opacity`, `clip-path`, stroke offsets. Keep 60fps.
- Motion should show what changed. Only the idle sweep loops unprompted.
- `prefers-reduced-motion`: show final states instantly, no sweep or scan.

## 6. Quality floor

- WCAG AA contrast, visible focus rings, full keyboard use, `aria-live` for verdict and errors.
- No horizontal page scroll at 360px. Touch targets at least 44px.
- Designed states for loading, empty, error, API offline and "no checkpoints found" (tell the user to put `.pt` files in `checkpoints/`).
- Plain sentence-case copy. Buttons say what they do: "Run analysis", "Compare models", "Run stress test".
- Next to every verdict, a quiet line: "Trained on one dataset. Newer generators can pass as authentic." Never present the result as proof.
- Insert file names and API strings with `textContent`, not `innerHTML`.


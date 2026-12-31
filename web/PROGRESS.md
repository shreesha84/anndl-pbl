# Frontend Redesign Progress (`FRONTEND_BRIEF.md`)

## Phase 1 — Foundation: Done
- Created `.agents/skills/forensic-ui/SKILL.md` with design and motion rules (sections 2–6).
- Generated static Y-channel DCT spectrum PNGs for all 4 sample images via `app.compute_ycbcr_dct_previews`:
  - `web/samples/sample_real_wiki_dct_y.png`
  - `web/samples/sample_fake_inpainting_dct_y.png`
  - `web/samples/sample_fake_insight_dct_y.png`
  - `web/samples/sample_fake_text2img_dct_y.png`
- Created modular CSS:
  - `web/css/tokens.css` (Inferno-derived dark tokens, Google Fonts, type scale, reduced-motion overrides)
  - `web/css/base.css` (topbar, nav tabs, banners, buttons, focus rings, responsive topbar)
  - `web/css/inspect.css` (desktop 3-column layout, viewer, verdict readout, bottom strip, mobile stack)
  - `web/css/tabs.css` (KPI strip, collapse explorer, dot plot, sticky tables, figures white plates, methodology, lightbox)
- Replaced `web/index.html` with semantic dark-theme shell loading ES modules and new stylesheets.
- Fixed KPI text from `"+31% AUC vs CNNs"` to `"+0.31 AUC over the best CNN"`.

## Phase 2 — Viewer and Results: Done
- Created `web/js/utils.js` (safe DOM helpers using `textContent`, formatters, label maps, focus trap, verdict SVG icon, strictly opt-in `?demo=1` fixture).
- Created `web/js/charts.js` (pure SVG stress curve with `stroke-dashoffset` animation, collapse explorer, unseen-generator dot plot, animated methodology diagram).
- Created `web/js/main.js` implementing all 5 inspect signature moments:
  1. Idle viewer: real sample face swept by its real DCT spectrum with `"What the eye misses, the spectrum keeps."`; pauses when tab hidden or image loaded.
  2. Analyzing scan overlay: indeterminate scan beam and fine grid; shows 8s note for CLIP weight download.
  3. Result reveal (~900ms, interruptible): split curtain wipe, count-up probability, horizontal scale marker vs τ, verdict word + icon, gate α bar (hybrid models only).
  4. Split viewer: mouse/touch/keyboard slider, smooth layer crossfade, `image-rendering: pixelated` for DCT only, Grad-CAM opacity slider (CNN models only), lightbox expand.
  5. Stress curve: animated line from Clean to Noise with threshold τ and per-point real/fake coloring.

## Phase 3 — Other Tabs: Done
- **Benchmarks:** interactive "The collapse" explorer (slider + 13 distortion chips, 0.4–1.0 axis, labelled 0.5 chance line), unseen-generator dot plot (replacing truncated 0.80 bar chart), all 8 tables with sticky header and first column, readable names, visible-text heatmap, internal horizontal scroll.
- **Figures:** editorial gallery mounting plots on `#FFFFFF` plates with padding; lightbox with zoom toggle, arrow keys, Escape, and focus trap.
- **Methodology:** readable 780px column with animated SVG architecture diagram, hypothesis scorecard (including "Not supported"), and limitations.

## Phase 4 — Polish & Verification: Done
- Removed the decorative outer glow (`box-shadow: 0 24px 60px -24px var(--spectrum-glow)`) from `.viewer-stage` so the crisp hairline border carries the instrument frame.
- Preserved old `web/styles.css` and `web/app.js` unreferenced on disk for rollback safety.
- No changes made to `app.py`, `src/`, `results/`, `paper/`, or Kaggle kernels.

## Next / Known Problems
- Interactive visual verification at 1440px and 390px in a real browser is needed if running outside CLI-only tooling.
- `app.py` serves `web/index.html` and `/static/*` cleanly; verify via local HTTP probe below.


## Rebuild (`ANTIGRAVITY_BRIEF.md`)

### Phase 1 — Content and structure: Done
- Rewrote `.agents/skills/forensic-ui/SKILL.md` to match `ANTIGRAVITY_BRIEF.md`.
- Vendored `gsap@3.13.0` (`gsap`, `ScrollTrigger`, `Flip`, `SplitText`, `Draggable`) and `three@0.170.0` (`three.module.min.js`) into `web/vendor/` via `npm pack`.
- Self-hosted `Bricolage Grotesque`, `Instrument Sans`, and `IBM Plex Mono` woff2 files in `web/vendor/fonts/` (zero runtime CDN).
- Applied the showcase-of-strengths content rule: removed scorecard, limitations, failed hypotheses, negative notes, Cross-set stat, and API figure captions/table subtitles.
- Replaced 4 tabs with 2 destinations (`Inspect`, `Evidence`) with hash routing and `#figures` / `#methodology` redirects to `#evidence`.

### Phase 2 — Hero scene: Done
- Created `web/js/scene.js`: Three.js WebGL point cloud (224×224 = 50,176 points) morphing from flat face to 3D inferno frequency terrain driven by real DCT spectrum PNGs.
- Pointer tilt, ScrollTrigger scrub, Draggable `Pixels ↔ Frequencies` handle, capped DPR at 2, pauses when hidden/off-screen, disposes GPU resources on image change, 2D split fallback for reduced motion or missing WebGL.

### Phase 3 — Inspect workbench: Done
- Full-page drag-to-upload, click, Ctrl+V paste, clear, 4 sample images.
- Indeterminate scan plane on WebGL point cloud + workbench overlay (8s CLIP note).
- Skippable ~1.2s GSAP verdict reveal (SplitText word, count-up score vs τ, morph to frequencies, hybrid-only gate α split).
- Kept DCT Y/Cb/Cr/RGB, Grad-CAM (CNN only), stress curve, session history, and upgraded comparison to the shared-axis **Model jury**.

### Phase 4 — Evidence scroll story: Done
- Pinned 5-chapter ScrollTrigger story (`Sharp on faces`, `Holds under pressure`, `Meets new generators`, `Travels further`, `How it sees`) with one sticky chart stage.
- Chapter 2 includes interactive 13-condition distortion slider/chips and illustrative degraded face canvas.
- Chapter 5 includes animated SVG architecture diagram and white-plate figures (`e8_mean_dct_spectra_ycbcr.png`, `e8_gradcam_overlays.png`) with lightbox zoom/pan.
- Added `Selected results` drawer with tables for chapters 1–4 and reference `results/results_summary.md`.

### Phase 5 — Audit & verification: Done
- Verified HTML IDs vs JS refs, zero `innerHTML`, all vendored assets/fonts, JS syntax (`node --check`), and FastAPI `TestClient` routes.
- No visual browser tool is available in this environment, so live screenshots at 1440px and 390px could not be captured; run `python app.py` and open `http://127.0.0.1:7860` to inspect visually.

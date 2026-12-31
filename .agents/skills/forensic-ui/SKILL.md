---
name: forensic-ui
description: Design, motion, and content rules for the Deepfake Forensic Inspector frontend. Overrides earlier redesign rules. Use for any change in web/.
---

# Forensic UI — "Cross into the frequency domain"

## Hard constraints
- Edit only `web/` and `.agents/skills/forensic-ui/`. Never touch `app.py`, `src/`, `results/`, `paper/`.
- No build step, no framework, no CDN at runtime. Self-host `gsap@3.13.0` (ScrollTrigger, Flip, SplitText, Draggable) and `three@0.170.0` in `web/vendor/`, and fonts in `web/vendor/fonts/`.
- Keep API calls working: `/api/models`, `/api/benchmarks`, `/api/analyze`, `/api/compare`, `/api/stress-test`, `?demo=1`.
- Every number comes from the API or `results/`. Never invent a metric, a progress step, or a finding.
- Insert file names and API strings with `textContent`, never `innerHTML`.

## Content rule: showcase of strengths
- No scorecard, limitations section, failed hypotheses, or negative commentary.
- Do not render the model `note` or Cross-set stat from `/api/models`, or API figure captions/table subtitles. Use short positive captions written in `web/`.
- Only use the verified headline claims:
  - Spectrum-Gated Hybrid (clean-trained): ROC-AUC 0.998 on the 18,000-image in-domain test set.
  - The same model ranks first on all 3 held-out generators (leave-one-generator-out).
  - Robust Hybrid: ROC-AUC 0.970 or higher on all 13 distortions.
  - Distortion-trained Dual-Branch CNN: 0.988 at noise σ=0.05, up from 0.505 for the baseline.
  - Kaggle 140k transfer: clean-trained hybrid 0.788, ahead of Frozen CLIP by 0.054.

## Visual system
- Page `#07050F`, surface `#130F24`, line `#2D2650`, text `#F3F0FC`, muted `#A8A1C4`.
- Inferno ramp: `#420A68`, `#932667`, `#DD513A`, `#FCA50A`, `#FCFFA4`.
- Real `#5AD8C4`, synthetic `#FF5D6C` (always paired with word + icon).
- Type (self-hosted): Bricolage Grotesque (display up to `clamp(3rem, 9vw, 9rem)`), Instrument Sans (body), IBM Plex Mono (numbers only).
- Full-bleed layouts, strong scale contrast, thin rules instead of boxes.
- Avoid: rows of identical cards, gradient text, glassmorphism, neon borders, tiny all-caps labels, emoji, fade-up on every section.

## Structure
Two destinations only:
1. **Inspect** (`#inspect`, default): full-screen WebGL point-cloud hero (`Pixels ↔ Frequencies`), then the workbench (input | viewer | verdict, jury comparison, stress curve, history).
2. **Evidence** (`#evidence`): 5-chapter pinned ScrollTrigger story + Selected results drawer.
Old `#figures` and `#methodology` redirect to `#evidence`.

## Motion & Accessibility
- GSAP (`ScrollTrigger`, `Flip`, `SplitText`, `Draggable`) for all UI motion; Three.js for the hero point cloud.
- `prefers-reduced-motion`: final states immediately, no pinning, 2D split fallback.
- Cap Three.js pixel ratio at 2, pause when hidden/off-screen, dispose textures on image change.
- WCAG AA contrast, visible focus rings, `aria-live` for verdict and errors, no horizontal scroll at 360px.

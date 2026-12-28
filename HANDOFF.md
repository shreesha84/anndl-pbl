# HANDOFF — v5 Reproduction Gate (Kaggle T4 batch run)

Written: 2026-12-28 (UTC), before laptop shutdown.

## Kaggle batch run (submitted)

- **Run link:** https://www.kaggle.com/code/suhasraghavendra014/anndl-v5-full-gate-t4
- **Status at handoff:** SUBMITTED and **RUNNING** (`KernelWorkerStatus.RUNNING`), version 1,
  script kernel, private, GPU `NvidiaTeslaT4`, internet enabled, timeout 43200 s.
- **Result location:** everything is saved under **`/kaggle/working`** (persisted as the kernel
  output). Key files:
  - `/kaggle/working/results_v3_full/gate_quick_matching_precision.csv`
  - `/kaggle/working/results_v3_full/gate_full.csv`
  - `/kaggle/working/results_v3_full/gate_full_summary.json`
  - `/kaggle/working/results_v3_full/matched_precision_per_model.json`
  - `/kaggle/working/results_v3_full/failure_diagnostics.json`
  - `/kaggle/working/results_v3_full/gate_full_clip_encoder_float16_fallback.csv` (only if fallback ran)
  - `/kaggle/working/results_v3_full/log.txt`
  - `/kaggle/working/preds_setA_quick/*.npz`, `/kaggle/working/preds_setA_full/*.npz`
  - `/kaggle/working/setA_quick_metadata.csv`, `/kaggle/working/setA_full_metadata.csv`
- **Artifact dataset used by the run:** https://www.kaggle.com/datasets/suhasraghavendra014/anndl-v5-gate-artifacts
  (36 checkpoints, 36 needed saved test-prediction `.npz`, `metadata.csv`, code snapshot,
  local environment versions, local Quick PNG SHA-256 manifest; raw DFF is downloaded inside
  the kernel from pinned `OpenRL/DeepFakeFace` rev `eb2a54fbf2567790bd3dc61d09fdaade6bb6c31c`).
- **Scripts/kernel source:** `scripts/v5_kaggle_gate.py` (committed on `Features`; the identical
  script was pushed as the kernel code file).

### What the batch run does

1. Downloads pinned DFF raw archives on Kaggle, extracts only needed images, rebuilds
   **Quick Set A** (750 test source_ids, seed 42, 3,000 PNGs) and **Full Set A**
   (1,500 test source_ids, seed 42, 6,000 PNGs) with the original
   `src/data/preprocess.py` YuNet pipeline.
2. **Quick gate fix:** reruns all 15 audited Quick CNN models with matching autocast
   precision and writes old vs new mean absolute probability diffs. The 4 old failures are:
   - `E1/resnet50/s42` (old mean abs diff `0.0112744`)
   - `E3_LOGO_insight/efficientnet_b0/s42` (old `0.0119492`)
   - `E3_LOGO_text2img/efficientnet_b0/s42` (old `0.0111958`)
   - `E7/freq_only/s42` (old `0.0361023`)
3. **Full gate:** runs all **36 available checkpoints** (all available seeds, CNN, 4 CLIP
   probes, and all E9 hybrid variants, including E3_LOGO E9 hybrids) on Full Set A with
   matching precision, compares against saved original test predictions with the unchanged
   threshold **mean abs prob diff < 0.01**, saves per-model precision rows, and records
   passed/excluded models.
4. Writes failure diagnostics if anything still fails: Quick rebuilt PNG byte-hash comparison
   vs the local rebuild, face-crop fallback rates, Kaggle vs local library versions, and
   CLIP encoder `bfloat16` vs `float16` fallback results where applicable.

### Precision policy now in force (replaces earlier fp32 instruction)

- Saved-logit precision audit across all 36 checkpoints:
  - All 32 non-CLIP checkpoints (CNNs + E9 hybrids) are `float16`-exact.
  - 31 of those 32 are also `bfloat16`-exact → use CUDA autocast `bfloat16`.
  - **`E7/spatial_only/s42` is `float16`-exact only** → use CUDA autocast `float16`.
  - The 4 CLIP linear probes (`*.joblib`) have sklearn float64 logits (not AMP-quantized);
    their matching precision is the CLIP ViT-L/14 encoder autocast: `bfloat16` default
    (the original pipeline was predominantly bf16-capable), with `float16` CLIP-encoder
    embeddings tested automatically and reported if any CLIP-dependent model fails.
- On Kaggle T4, PyTorch allows `bfloat16` autocast via software emulation (slower but
  produces bfloat16 results); this is intentional per instruction.
- Every model that passes the Full gate keeps its matching precision on **every set
  (`A, B, D, S, J, C`)** going forward. Recorded in
  `matched_precision_per_model.json` and in the log/write-up notes
  (`results/v3/precision_policy.md`, `results/v3/log.txt`).

## Finished before shutdown

- Earlier v5 Quick Steps 1–4: inventory (267 files, 0 load failures), local environment,
  data sample (Quick), Set A build, CPU float32 reproduction gate (15 Quick CNN models:
  11 pass, 4 fail), all committed on `Features` at `1b927cb`; `main` unchanged at `8570eda`.
- Backup: `C:\Users\Suhas Raghavendra\Desktop\anndl-pbl-backup-v5-20261228` (623 files).
- Diagnosed old gate failure cause: old saved `.npz` logits are half-precision quantized
  (AMP on original GPU), while local CPU gate ran fp32; `get_amp_config()` disables AMP on CPU.
  Secondary unverified caveat: original Colab preprocessed PNGs are absent; sets were rebuilt
  from raw DFF using the same `src/data/preprocess.py`.
- Kaggle CLI installed in `.venv`, token auth verified (account `suhasraghavendra014`,
  30 GPU hours remaining at check). Artifacts dataset uploaded and status `ready`.
- `scripts/v5_kaggle_gate.py` implemented and pushed as batch kernel v1; run is RUNNING.
- Precision change recorded in `results/v3/log.txt`, `results/v3/precision_policy.md`, and
  kernel log (`/kaggle/working/results_v3_full/log.txt`).

## Next step (after the Kaggle batch run finishes)

1. Open the run link and confirm status `COMPLETE` (or inspect logs if failed).
2. Read `/kaggle/working/results_v3_full/gate_quick_matching_precision.csv` and report
   **old and new mean absolute diffs for all four old failures**.
3. Read `gate_full.csv` / `gate_full_summary.json`: report all 36 Full-scope gate results,
   list any excluded failures, and inspect `failure_diagnostics.json` if any failed.
4. Report the matched precision per passing model (to be reused on sets A, B, D, S, J, C).
5. **STOP and wait for the user to review the gate results before starting Step 5.**
6. If the kernel failed early or results are missing, pull logs/files via Kaggle CLI using
   `.env` `KAGGLE_API_TOKEN`, fix and resubmit as a new kernel version, still saving to
   `/kaggle/working`.

## User instructions to preserve

- **Do not start Step 5 yet.**
- **Do not change the gate threshold** (mean absolute prob diff `< 0.01`).
- Gate fix:
  1. Rerun Set A on a Kaggle T4 for the 4 failed models using autocast: `bfloat16` for
     models whose saved logits are exactly bfloat16-representable, `float16` for the one
     that is not.
  2. Report old and new mean absolute differences for all four.
  3. If any model still fails, compare rebuilt images and library versions as possible cause
     and report findings.
  4. For each model that passes, use its matching precision on every set
     (`A, B, D, S, J, C`). This replaces the earlier fp32 instruction.
  5. Scope is **Full**: 1,500 source_ids, all available seeds and models, including CLIP and
     hybrid. Run the gate for all with matching precision. Exclude any that fail and report
     them. Explain why Quick was used previously (earlier context chose Quick: 750 source_ids,
     CNN only, seed 42, despite the Full requirement — now corrected to Full).
  6. Record the precision change in the log and the write-up.
- Shutdown:
  7. Submit as a **Kaggle batch run** (not interactive) saving results to `/kaggle/working`.
  8. Before shutdown write `HANDOFF.md` with run link, status, what is finished, next step,
     and these instructions.
  9. Tell the user when it is safe to turn off the laptop.
- All commits only on `Features`; `main` must remain unchanged.
- Never print/commit `.env` secrets (`KAGGLE_API_TOKEN`, `HF_TOKEN`).

## Quick commands (from repo root, after loading `.env` into environment)

- Status: `.venv\Scripts\python.exe -m kaggle kernels status suhasraghavendra014/anndl-v5-full-gate-t4`
- Logs: `.venv\Scripts\python.exe -m kaggle kernels logs suhasraghavendra014/anndl-v5-full-gate-t4`
- Output download: `.venv\Scripts\python.exe -m kaggle kernels output suhasraghavendra014/anndl-v5-full-gate-t4 -p <dir>`

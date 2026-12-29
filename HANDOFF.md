# HANDOFF — v5 Reproduction Gate (Kaggle T4 batch run)

Updated: 2026-12-29 (UTC).

## Current status: BLOCKED on Kaggle GPU access (phone verification)

- **Run link:** https://www.kaggle.com/code/suhasraghavendra014/anndl-v5-full-gate-t4
- **Latest run:** kernel version 3, status **`KernelWorkerStatus.ERROR`**.
- **Failure reason:** the Kaggle session was launched on a **CPU-only image**:
  `torch=2.11.0+cpu built_cuda=None cuda_available=False device_count=0`,
  `nvidia-smi: command not found`. The script intentionally stops with
  `RuntimeError: CUDA GPU is required for this Kaggle T4 batch run`.
- **Root cause evidence:** a fresh script probe kernel and a fresh notebook probe kernel
  both requested `"enable_gpu": true` + `"machine_shape": "NvidiaTeslaT4"` explicitly in
  `kernel-metadata.json` and also received CPU-only containers (`torch 2.11.0+cpu`,
  no `nvidia-smi`). Kaggle quota shows `30.00h` GPU remaining. This matches Kaggle's
  **phone-verification gate**: GPU/TPU options and GPU allocation require a
  phone-verified Kaggle account; without it, pushed GPU metadata is stored but the run
  is placed on CPU.
- **Action needed from user:** verify the phone number on the Kaggle account
  `suhasraghavendra014` at https://www.kaggle.com/settings (Phone Verification), then
  re-push the gate kernel (commands below). No gate results exist yet.

## Offline batch gate is ready to run once GPU is enabled

- **Artifact dataset:** https://www.kaggle.com/datasets/suhasraghavendra014/anndl-v5-gate-artifacts
  - Current dataset status: `ready`.
  - Verified via paginated Kaggle Files API: 8,403 files:
    `pngs/` 7,984 files (`573,208,310` bytes), `checkpoints/` 36, `preds/` 36,
    `results_v3/` 9, `code/` 40, `vendor/` 292, `clip_weights/` 1
    (`vit_l14_openai_visual_fp32.safetensors`, `1,215,899,968` bytes),
    `setA_quick_metadata.csv`, `setA_full_metadata.csv`, `metadata.csv`,
    `local_versions.json`, `quick_png_sha256.csv`.
  - The kernel no longer downloads DFF or runs pip: it consumes prebuilt Set A PNGs
    (Quick 750 source_ids / 3,000 rows; Full 1,500 source_ids / 6,000 rows, seed 42),
    the bundled OpenCLIP ViT-L-14 OpenAI visual weights, and Linux Python 3.13 vendor
    packages (`open_clip` 4.2.2, `ftfy`, `wcwidth`, `regex` cp313, `safetensors` abi3).
- **Kernel source:** `scripts/v5_kaggle_gate.py` (matches kernel v3 except only the
  local metadata update below). Staged kernel folder:
  `C:\Users\Suhas Raghavendra\AppData\Local\Temp\opencode\kaggle_stage\kernel`.
- **Dataset staging folder:** `C:\Users\Suhas Raghavendra\AppData\Local\Temp\opencode\kaggle_stage\artifacts`.
- **Local prebuilt Set A data:**
  - `C:\content\setA_metadata.csv` (Quick) and `C:\content\setA_full_metadata.csv` (Full).
  - `C:\content\setA_full_preprocess.json`: 6,000 images, 0 missing PNGs,
    overall fallback rate `0.011667`.
  - Quick fallback rate `0.013333`; 0 missing PNGs.
  - Alignment verified locally for all 36 checkpoints on Full (all_test 6,000 rows;
    E3_LOGO 3,000 rows each; E7 2,460 rows each).
- **Local CLIP verification:** visual-only weights load strictly (296 tensors) into
  `open_clip.create_model_and_transforms("ViT-L-14", pretrained=None,
  force_quick_gelu=True, pretrained_text=False)`; preprocess identical, embedding
  max diff `0.0` vs full local checkpoint load.

## What the batch run does

1. Loads prebuilt offline Quick/Full Set A metadata + PNGs from the artifact dataset
   and verifies deterministic seed-42 source_id selection, 4 rows/source_id, 0 missing PNGs.
2. **Quick gate fix:** reruns all 15 audited Quick CNN models with matching autocast
   precision and records old vs new mean absolute probability diffs. The 4 old failures:
   - `E1/resnet50/s42` (old mean abs diff `0.0112744`)
   - `E3_LOGO_insight/efficientnet_b0/s42` (old `0.0119492`)
   - `E3_LOGO_text2img/efficientnet_b0/s42` (old `0.0111958`)
   - `E7/freq_only/s42` (old `0.0361023`)
3. **Full gate:** runs all 36 available checkpoints (all seeds, CNN, 4 CLIP probes,
   all E9 hybrid variants incl. E3_LOGO hybrids) on Full Set A with matching precision,
   threshold unchanged (**mean abs prob diff < 0.01**), writes pass/excluded precision map.
4. Writes diagnostics: Quick PNG SHA-256 comparison, fallback rates, Kaggle vs local
   library versions, CLIP encoder `bfloat16`/`float16` fallback if a CLIP-dependent
   model fails, and failure details.
5. All outputs go to **`/kaggle/working`**:
   - `results_v3_full/gate_quick_matching_precision.csv`
   - `results_v3_full/gate_full.csv`
   - `results_v3_full/gate_full_summary.json`
   - `results_v3_full/matched_precision_per_model.json`
   - `results_v3_full/failure_diagnostics.json`
   - `results_v3_full/gate_full_clip_encoder_float16_fallback.csv` (only if needed)
   - `results_v3_full/log.txt`
   - `preds_setA_quick/*.npz`, `preds_setA_full/*.npz`, CLIP embedding caches

## Precision policy now in force (replaces earlier fp32 instruction)

- Saved-logit audit across all 36 checkpoints:
  - All 32 non-CLIP checkpoints (19 CNNs + 13 E9 hybrids) are `float16`-exact.
  - 31 of those 32 are also `bfloat16`-exact → CUDA autocast `bfloat16`.
  - **`E7/spatial_only/s42` is `float16`-exact only** → CUDA autocast `float16`.
  - 4 CLIP linear probes (`*.joblib`) store sklearn float64 logits; matching precision
    is the CLIP ViT-L-14 encoder autocast: `bfloat16` default, with `float16`
    CLIP-encoder embeddings tested/reported if a CLIP-dependent model fails.
- Every passing model reuses its matching precision on **every set (A, B, D, S, J, C)**.
- Recorded in `results/v3/precision_policy.md`, `results/v3/log.txt`, and kernel log.
- Gate threshold stays `mean abs prob diff < 0.01` (unchanged).

## Next step (after phone verification)

1. Verify the phone number for `suhasraghavendra014` at https://www.kaggle.com/settings.
2. Ensure the staged kernel metadata has explicit `machine_shape`:
   `C:\Users\Suhas Raghavendra\AppData\Local\Temp\opencode\kaggle_stage\kernel\kernel-metadata.json`
   has `"enable_gpu": true`, `"machine_shape": "NvidiaTeslaT4"`, `"enable_tpu": false`,
   `"enable_internet": true`, `"dataset_sources": ["suhasraghavendra014/anndl-v5-gate-artifacts"]`.
3. From repo root with `.env` loaded silently into environment:
   ```
   .venv\Scripts\python.exe -m kaggle kernels push -p "C:\Users\Suhas Raghavendra\AppData\Local\Temp\opencode\kaggle_stage\kernel" --accelerator NvidiaTeslaT4 -t 43200
   ```
4. Stream logs and confirm the preflight shows a GPU (`torch` with CUDA, `Device: Tesla T4`,
   `CUDA bfloat16 autocast support ...`, vendor dependency check OK, local CLIP weights loaded).
5. When `COMPLETE`, download outputs to a local results folder and report:
   - old vs new mean abs diffs for all 4 old Quick failures;
   - 36-model Full pass/fail, excluded failures + diagnostics;
   - matched precision per passing model.
6. Update `HANDOFF.md`, `results/v3/log.txt`, precision/write-up notes with actual results;
   copy results into repo as appropriate; commit/push **only on `Features`**; verify `main`
   stays at `8570eda`.
7. **STOP before Step 5 and wait for the user to review gate results.**

## Finished work

- Earlier v5 Quick Steps 1–4: inventory, local environment, Quick data sample, Set A,
  CPU float32 gate (15 Quick CNNs: 11 pass, 4 fail), committed on `Features` at `1b927cb`;
  precision-policy batch gate commit `d8f36ae`; `main` unchanged at `8570eda`.
- Backup: `C:\Users\Suhas Raghavendra\Desktop\anndl-pbl-backup-v5-20261228` (623 files).
- Local Full Set A preprocessing complete and verified; offline artifact dataset rebuilt
  and uploaded (status `ready`), contents verified via paginated API.
- Kernel script made fully offline (prebuilt PNGs/metadata, local CLIP weights, vendored
  packages, no pip), alignment bug fixed, syntax/alignment tested locally.
- Kaggle runs v1/v2/v3 attempted; all blocked by CPU-only container (see above).
  Diagnostic probes created: `suhasraghavendra014/anndl-gpu-probe` and
  `suhasraghavendra014/anndl-gpu-probe-nb` (both CPU-only; deleted or safe to delete).

## User instructions to preserve

- **Do not start Step 5 yet.**
- **Do not change the gate threshold** (`< 0.01` mean abs prob diff).
- Gate fix: rerun Set A on Kaggle T4 with autocast `bfloat16` / `float16` matching saved
  logits; report old/new mean abs diffs for all four old failures; if any still fails,
  compare rebuilt images and library versions; passing models use matching precision on
  every set (`A, B, D, S, J, C`), replacing earlier fp32 instruction.
- Scope is **Full**: 1,500 source_ids, all available seeds/models incl. CLIP and hybrids;
  exclude/report failures; explain why Quick was used earlier (prior step chose Quick
  750 source_ids CNN-only seed 42 despite Full requirement; now corrected).
- Record precision change in log and write-up.
- Submit as Kaggle batch run saving outputs to `/kaggle/working`.
- All commits only on `Features`; `main` must remain unchanged.
- Never print/commit `.env` secrets (`KAGGLE_API_TOKEN`, `HF_TOKEN`).

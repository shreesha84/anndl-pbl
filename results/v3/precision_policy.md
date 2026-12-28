# Reproduction Gate Precision Policy (v5 revision)

Date: 2026-12-28

The earlier instruction to run all Set A reproduction checks in float32 on CPU
is superseded by matching autocast precision from the saved prediction logits:

- Inspect each model's original saved `preds/*.npz` `logits`.
- If the saved logits are exactly representable in `bfloat16`, rerun with
  CUDA autocast `dtype=torch.bfloat16`.
- If the saved logits are `float16`-exact but not `bfloat16`-exact, rerun with
  CUDA autocast `dtype=torch.float16`.
- Saved-logit audit result across all 36 available checkpoints:
  - All 32 non-CLIP checkpoints (CNNs + E9 hybrids) are `float16`-exact.
  - 31 of those 32 are also `bfloat16`-exact (`bfloat16` autocast).
  - Only `E7/spatial_only/s42` is `float16`-exact but not `bfloat16`-exact
    (`float16` autocast).
  - The 4 frozen CLIP linear probes (`*.joblib`) store sklearn float64 logits;
    they are not AMP-quantized stored logits. Their precision is governed by the
    CLIP ViT-L/14 encoder autocast: `bfloat16` by default (dominant original
    pipeline evidence), with `float16` tested as a reported fallback if a
    CLIP-dependent model fails the gate.
- The gate threshold is unchanged: mean absolute probability difference
  `< 0.01` against the original saved test predictions.
- Every model that passes its gate keeps this matching precision on every set
  (`A, B, D, S, J, C`) for Step 5 onward; the previous fp32 instruction no
  longer applies.

Run log: `results/v3/log.txt` and Kaggle `/kaggle/working/results_v3_full/log.txt`.

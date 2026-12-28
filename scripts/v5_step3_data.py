"""Implementation Plan v5 - Step 3 data preparation for Quick scope.

Repoints a COPY of outputs/deepfake_project/metadata.csv at the local raw and PNG
folders using rel_path / rel_png_path, verifies extracted raw files, and samples
750 test source_ids with seed 42 keeping all four images per source_id.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
V3_DIR = REPO_ROOT / "results" / "v3"
LOG_PATH = V3_DIR / "log.txt"
RAW_ROOT = Path("C:/content/dff_raw")
PNG_ROOT = Path("C:/content/dff_png")
SCOPE_TEST_SOURCE_IDS = 750
SEED = 42


def log(msg: str) -> None:
    V3_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    t0 = time.perf_counter()
    log("STEP 3 data: START")

    meta_src = REPO_ROOT / "outputs" / "deepfake_project" / "metadata.csv"
    df = pd.read_csv(meta_src)
    if len(df) != 120000:
        raise ValueError(f"Unexpected metadata row count: {len(df)}")
    for col in ("path", "raw_path", "rel_path", "rel_png_path"):
        if col not in df.columns:
            raise ValueError(f"metadata missing column: {col}")

    # Rebuild paths in a copy; never edit the original metadata.csv.
    df["raw_path"] = df["rel_path"].astype(str).map(lambda r: str(RAW_ROOT / r))
    df["path"] = df["rel_png_path"].astype(str).map(lambda r: str(PNG_ROOT / r))
    local_meta = Path("C:/content/metadata_local.csv")
    df.to_csv(local_meta, index=False)

    # Verify raw inventory exactly matches metadata rel_paths.
    raw_files = {
        str(p.relative_to(RAW_ROOT)).replace("\\", "/")
        for p in RAW_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    }
    meta_rel = set(df["rel_path"].astype(str))
    missing_raw = sorted(meta_rel - raw_files)
    extra_raw = sorted(raw_files - meta_rel)
    per_gen = df.groupby("generator").size().to_dict()

    # Sample test source_ids (seed 42), keeping all four images per source_id.
    test_ids = sorted(df.loc[df["split"] == "test", "source_id"].astype(str).unique())
    rng = np.random.default_rng(SEED)
    if len(test_ids) < SCOPE_TEST_SOURCE_IDS:
        raise ValueError(f"Only {len(test_ids)} test source_ids available")
    chosen = np.sort(rng.choice(test_ids, size=SCOPE_TEST_SOURCE_IDS, replace=False))
    chosen_set = set(map(str, chosen))
    sample_df = df[df["source_id"].astype(str).isin(chosen_set)].copy()
    # Preserve original metadata row order within the sample.
    sample_df = sample_df.sort_index().reset_index(drop=True)
    per_id_rows = sample_df.groupby("source_id").size()
    if not (per_id_rows == 4).all():
        raise ValueError("Sampled source_ids do not all have 4 images")
    if sample_df["source_id"].nunique() != SCOPE_TEST_SOURCE_IDS:
        raise ValueError("Sample source_id count mismatch")

    sample_out = V3_DIR / "sample_source_ids.csv"
    pd.DataFrame({"source_id": [str(s) for s in chosen]}).to_csv(sample_out, index=False)
    sample_meta_out = Path("C:/content/sample_test_metadata.csv")
    sample_df.to_csv(sample_meta_out, index=False)

    summary = {
        "scope": "Quick",
        "seed": SEED,
        "metadata_rows": int(len(df)),
        "metadata_local_copy": str(local_meta),
        "raw_files_found": int(len(raw_files)),
        "metadata_raw_expected": int(len(meta_rel)),
        "missing_raw_count": int(len(missing_raw)),
        "missing_raw_examples": missing_raw[:10],
        "extra_raw_count": int(len(extra_raw)),
        "per_generator_rows": {str(k): int(v) for k, v in per_gen.items()},
        "test_source_ids_available": int(len(test_ids)),
        "sampled_test_source_ids": int(sample_df["source_id"].nunique()),
        "sampled_rows": int(len(sample_df)),
        "sample_label_counts": {str(k): int(v) for k, v in sample_df["label"].value_counts().to_dict().items()},
        "sample_generator_counts": {
            str(k): int(v) for k, v in sample_df["generator"].value_counts().to_dict().items()
        },
        "sample_source_ids_csv": str(sample_out.relative_to(REPO_ROOT)).replace("\\", "/"),
        "sample_metadata_local_csv": str(sample_meta_out),
    }
    (V3_DIR / "step3_data_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    elapsed = time.perf_counter() - t0
    if missing_raw:
        log(
            f"STEP 3 data: FAILED duration_s={elapsed:.2f} missing_raw={len(missing_raw)} "
            f"example={missing_raw[0]}"
        )
        raise SystemExit(1)
    log(
        f"STEP 3 data: DONE duration_s={elapsed:.2f} raw_files={len(raw_files)} "
        f"missing_raw=0 extra_raw={len(extra_raw)} sampled_source_ids={len(chosen)} "
        f"sampled_rows={len(sample_df)} saved={sample_out.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()

"""Implementation Plan v5 - Step 2 speed benchmark on 64 Set A images.

Quick scope skips every CLIP step, so only EfficientNet-B0 is benchmarked.
The CLIP ViT-L/14 benchmark is explicitly skipped and recorded as a Quick
scope limitation. Writes results/v3/step2_benchmark.json and appends the
projected total time to results/v3/log.txt.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_e5_e7 import build_stratified_50k_subset  # noqa: E402
from src.data.datasets import DeepfakeImageDataset  # noqa: E402
from src.train.engine import build_model_and_mode  # noqa: E402

V3_DIR = REPO_ROOT / "results" / "v3"
LOG_PATH = V3_DIR / "log.txt"
SET_A_META = Path("C:/content/setA_metadata.csv")
MASTER_META = REPO_ROOT / "outputs" / "deepfake_project" / "metadata.csv"
CKPT = REPO_ROOT / "outputs" / "deepfake_project" / "checkpoints" / "E1_efficientnet_b0_42.pt"


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    t0 = time.perf_counter()
    log("STEP 2 benchmark: START (Quick scope: EfficientNet-B0 only; CLIP skipped)")
    df = pd.read_csv(SET_A_META).head(64).reset_index(drop=True)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    model, mode = build_model_and_mode(
        arch=ckpt["arch"], pretrained=False, image_size=224,
        use_aux=bool(ckpt.get("use_aux", True)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    device = torch.device("cpu")

    ds = DeepfakeImageDataset(df, mode=mode)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    # one warm-up batch (first 8 images)
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            _ = model(batch["rgb"])
            if i == 0:
                break
    t1 = time.perf_counter()
    n_images = 0
    with torch.inference_mode():
        for batch in loader:
            _ = model(batch["rgb"])
            n_images += int(batch["rgb"].shape[0])
    dt = time.perf_counter() - t1
    ips = n_images / max(dt, 1e-9)

    # Quick scope forward passes on the six evaluation sets (A, B, D, S, J, C):
    # 5 full-test CNN models x 3000 rows + 4 E7 CNNs x sampled 50k-test overlap rows
    # + 6 LOGO CNNs x 1500 held-out-generator+real rows (one fold pair per model).
    master = pd.read_csv(MASTER_META)
    master["source_id"] = master["source_id"].astype(str)
    sample = pd.read_csv(SET_A_META)
    sample["source_id"] = sample["source_id"].astype(str)
    e7_test = build_stratified_50k_subset(master, seed=42)
    e7_test = e7_test[e7_test["split"] == "test"]
    e7_overlap_rows = int(sample["source_id"].isin(set(e7_test["source_id"])).sum())
    per_set_forward_passes = 5 * len(sample) + 4 * e7_overlap_rows + 6 * 1500
    projected_forward_passes = 6 * per_set_forward_passes
    projected_seconds = projected_forward_passes / max(ips, 1e-9)
    res = {
        "scope": "Quick",
        "benchmark_model": "EfficientNet-B0",
        "benchmark_checkpoint": str(CKPT.relative_to(REPO_ROOT)).replace("\\", "/"),
        "n_images": n_images,
        "elapsed_seconds": round(dt, 3),
        "images_per_second_cpu": round(ips, 3),
        "e7_test_overlap_rows_quick_sample": e7_overlap_rows,
        "per_set_forward_passes_quick": per_set_forward_passes,
        "projected_forward_passes_quick_inference": projected_forward_passes,
        "sets_included": ["A", "B", "D", "S", "J", "C"],
        "projected_quick_inference_seconds_cpu_from_effnet_rate": round(projected_seconds, 1),
        "projected_quick_inference_hours_cpu_from_effnet_rate": round(projected_seconds / 3600.0, 2),
        "note": "Projection uses EfficientNet-B0 CPU throughput for all models/sets; rough context only.",
        "clip_benchmark": "SKIPPED (Quick scope skips every CLIP step)",
    }
    (V3_DIR / "step2_benchmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log(
        f"STEP 2 benchmark: DONE duration_s={time.perf_counter()-t0:.2f} "
        f"model=EfficientNet-B0 images={n_images} elapsed_s={dt:.2f} ips={ips:.2f} "
        f"projected_quick_total_forward_passes={projected_forward_passes} "
        f"projected_quick_inference_hours_cpu={res['projected_quick_inference_hours_cpu_from_effnet_rate']} "
        f"clip_benchmark=SKIPPED_QUICK_SCOPE"
    )


if __name__ == "__main__":
    main()

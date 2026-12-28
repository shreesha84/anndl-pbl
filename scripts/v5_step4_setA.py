"""Implementation Plan v5 - Step 4 Set A construction (Quick scope).

Runs the project's original YuNet + 224px lossless PNG preprocessing
(src/data/preprocess.py) on the Step 3 sample metadata copy.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, load_secrets  # noqa: E402
from src.data.preprocess import preprocess_dff_to_png  # noqa: E402

V3_DIR = REPO_ROOT / "results" / "v3"
LOG_PATH = V3_DIR / "log.txt"
SAMPLE_META = Path("C:/content/sample_test_metadata.csv")
OUT_META = Path("C:/content/setA_metadata.csv")


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    t0 = time.perf_counter()
    log("STEP 4 Set A build: START")
    load_secrets(local_env_path=REPO_ROOT / ".env")
    cfg = load_config("configs/local.yaml", repo_root=REPO_ROOT)
    df = pd.read_csv(SAMPLE_META)
    print("Set A rows:", len(df), "png_root:", cfg["paths"]["dff_png_dir"], "raw_root:", cfg["paths"]["dff_raw_dir"], flush=True)

    final_df, summary = preprocess_dff_to_png(
        df, cfg, overwrite=False, num_workers=8
    )
    final_df.to_csv(OUT_META, index=False)

    png_missing = [p for p in final_df["path"].astype(str) if not Path(p).is_file()]
    summary["png_files_expected"] = int(len(final_df))
    summary["png_files_present"] = int(len(final_df) - len(png_missing))
    summary["png_missing_count"] = int(len(png_missing))
    summary["elapsed_wall_seconds"] = round(time.perf_counter() - t0, 2)
    (V3_DIR / "step4_setA_preprocess.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    per_class = summary.get("per_class_fallback", {})
    fb_str = ", ".join(
        f"{k}: {v['fallback_centered_square']}/{v['total']} ({v['fallback_rate']})"
        for k, v in per_class.items()
    )
    log(
        f"STEP 4 Set A build: DONE duration_s={elapsed:.2f} rows={len(final_df)} "
        f"png_present={summary['png_files_present']} png_missing={summary['png_missing_count']} "
        f"overall_fallback_rate={summary.get('overall_fallback_rate')} per_class_fallback=[{fb_str}]"
    )
    if summary["png_missing_count"]:
        raise SystemExit("Set A preprocessing incomplete: missing PNGs")


if __name__ == "__main__":
    main()

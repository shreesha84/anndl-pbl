"""Implementation Plan v5 - Step 1 inventory for the Quick audit scope.

Discovers all project-owned .pt/.joblib/.npz/metadata.csv artifacts, ensures
they live under outputs/deepfake_project/, test-loads each one, and writes
results/v3/inventory.csv plus the Quick audited-model list and missing-seed list.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.spectrum_gated_hybrid import SpectrumGatedCLIPDCTHybrid  # noqa: E402
from src.train.engine import build_model_and_mode  # noqa: E402

OUT_ROOT = REPO_ROOT / "outputs" / "deepfake_project"
V3_DIR = REPO_ROOT / "results" / "v3"
LOG_PATH = V3_DIR / "log.txt"


def log(msg: str) -> None:
    V3_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def parse_name(path: Path) -> tuple[str, str, str]:
    stem = path.stem
    if path.name == "metadata.csv":
        return "metadata", "metadata", ""
    if stem == "clip_vit_l14_dff_embeddings":
        return "E1", "clip_vit_l14_dff_embeddings_cache", ""
    m = re.match(r"^(E3_LOGO_(?:inpainting|insight|text2img))_(.+)_(\d+)$", stem)
    if m:
        return m.group(1), m.group(2), m.group(3)
    m = re.match(r"^(E\d+)_(.+)_(\d+)$", stem)
    if m:
        return m.group(1), m.group(2), m.group(3)
    return "unknown", stem, ""


def test_load_pt(path: Path) -> tuple[bool, str]:
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
            return False, "missing model_state_dict"
        if "variant" in ckpt:
            model = SpectrumGatedCLIPDCTHybrid(variant=str(ckpt["variant"]))
        else:
            arch = str(ckpt["arch"])
            use_aux = bool(ckpt.get("use_aux", True))
            model, _ = build_model_and_mode(
                arch=arch, pretrained=False, image_size=224, use_aux=use_aux
            )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        return True, ""
    except Exception as exc:  # pragma: no cover - recorded in inventory
        return False, f"{type(exc).__name__}: {exc}"


def test_load_joblib(path: Path) -> tuple[bool, str]:
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obj = joblib.load(path)
        # Touch the estimator's public prediction API to be certain it unpickled.
        if not hasattr(obj, "predict") and not (
            isinstance(obj, dict)
            and ("clf" in obj and hasattr(obj["clf"], "predict"))
        ):
            return False, "missing predict API"
        warn = [str(w.message) for w in caught if "InconsistentVersionWarning" in str(w.message)]
        return True, ("; ".join(warn) if warn else "")
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def test_load_npz(path: Path) -> tuple[bool, str]:
    try:
        with np.load(path, allow_pickle=True) as z:
            if not z.files:
                return False, "empty npz"
            for k in z.files:
                _ = z[k]
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def test_load_metadata(path: Path) -> tuple[bool, str]:
    try:
        df = pd.read_csv(path)
        required = {"path", "label", "generator", "source_id", "split", "rel_path", "raw_path"}
        missing = sorted(required - set(df.columns))
        if missing:
            return False, f"missing columns: {missing}"
        return True, f"{len(df)} rows"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def main() -> None:
    t0 = time.perf_counter()
    V3_DIR.mkdir(parents=True, exist_ok=True)
    log("STEP 1 inventory: START")

    exclude_parts = {".git", ".venv", "venv", "__pycache__", ".pytest_cache"}
    patterns = ("*.pt", "*.joblib", "*.npz", "metadata.csv")
    found: list[Path] = []
    for pat in patterns:
        for p in REPO_ROOT.rglob(pat):
            if any(part in exclude_parts for part in p.parts):
                continue
            if "node_modules" in p.parts:
                continue
            found.append(p)
    found = sorted(set(found), key=lambda p: str(p).lower())

    rows = []
    for src in found:
        if src.parent.name == "checkpoints" and "outputs" in src.parts:
            dst = OUT_ROOT / "checkpoints" / src.name
        elif src.parent.name == "preds" and "outputs" in src.parts:
            dst = OUT_ROOT / "preds" / src.name
        elif src.name == "metadata.csv" and src.parent == OUT_ROOT:
            dst = OUT_ROOT / "metadata.csv"
        elif src.suffix == ".pt" or src.suffix == ".joblib":
            dst = OUT_ROOT / "checkpoints" / src.name
        elif src.suffix == ".npz":
            dst = OUT_ROOT / "preds" / src.name
        else:
            dst = OUT_ROOT / "metadata.csv"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve() and not dst.exists():
            shutil.copy2(src, dst)
        target = dst if dst.exists() else src

        exp, model, seed = parse_name(target)
        if target.suffix == ".pt":
            ok, note = test_load_pt(target)
        elif target.suffix == ".joblib":
            ok, note = test_load_joblib(target)
        elif target.suffix == ".npz":
            ok, note = test_load_npz(target)
        else:
            ok, note = test_load_metadata(target)

        rows.append(
            {
                "file": str(target.relative_to(REPO_ROOT)).replace("\\", "/"),
                "experiment": exp,
                "model": model,
                "seed": seed,
                "loads": "yes" if ok else "no",
                "_note": note,
            }
        )

    inv = pd.DataFrame(rows)
    notes = inv.pop("_note")
    inv.to_csv(V3_DIR / "inventory.csv", index=False)
    notes.to_csv(V3_DIR / "inventory_notes.csv", index=False)

    # Expected seeds from the project config; absent files are listed (not fatal).
    expected_seeds = [42, 43, 44]
    ckpt_pt = {
        (r["experiment"], r["model"], int(r["seed"]))
        for r in rows
        if r["file"].endswith(".pt") and r["seed"] != ""
    }
    families = sorted({(e, m) for (e, m, _s) in ckpt_pt})
    missing_rows = []
    for e, m in families:
        present = sorted(s for (ee, mm, s) in ckpt_pt if ee == e and mm == m)
        absent = [s for s in expected_seeds if s not in present]
        if absent:
            missing_rows.append(
                {
                    "experiment": e,
                    "model": m,
                    "present_seeds": "/".join(map(str, present)),
                    "absent_seeds": "/".join(map(str, absent)),
                }
            )
    pd.DataFrame(missing_rows, columns=["experiment", "model", "present_seeds", "absent_seeds"]).to_csv(
        V3_DIR / "missing_models.csv", index=False
    )

    # Quick scope: CNN-only, seed 42, excluding CLIP linear probes and E9 hybrids.
    quick_rows = []
    for r in rows:
        if r["seed"] != "42" or not r["file"].endswith(".pt"):
            continue
        model_l = str(r["model"]).lower()
        if r["experiment"].startswith("E9") or "e9" in model_l or "clip" in model_l:
            continue
        exp = r["experiment"]
        if exp.startswith("E3_LOGO_"):
            gen = exp.replace("E3_LOGO_", "")
            quick_rows.append(
                {
                    "file": r["file"],
                    "experiment": exp,
                    "model": r["model"],
                    "seed": 42,
                    "test_subset": f"held_out_{gen}_plus_reals",
                }
            )
        else:
            quick_rows.append(
                {
                    "file": r["file"],
                    "experiment": exp,
                    "model": r["model"],
                    "seed": 42,
                    "test_subset": "all_test",
                }
            )
    pd.DataFrame(quick_rows).to_csv(V3_DIR / "audited_models_quick.csv", index=False)

    elapsed = time.perf_counter() - t0
    n_pt = sum(1 for r in rows if r["file"].endswith(".pt"))
    n_job = sum(1 for r in rows if r["file"].endswith(".joblib"))
    n_npz = sum(1 for r in rows if r["file"].endswith(".npz"))
    n_meta = sum(1 for r in rows if r["file"].endswith("metadata.csv"))
    n_no = sum(1 for r in rows if r["loads"] == "no")
    log(
        f"STEP 1 inventory: DONE duration_s={elapsed:.2f} files={len(rows)} "
        f"pt={n_pt} joblib={n_job} npz={n_npz} metadata={n_meta} load_failures={n_no} "
        f"quick_audited_models={len(quick_rows)}"
    )


if __name__ == "__main__":
    main()

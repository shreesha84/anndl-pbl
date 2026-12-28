"""Implementation Plan v5 - Step 4 reproduction gate on Set A (Quick scope).

Runs every audited Quick CNN model (seed 42) on its applicable Set A rows using
the original preprocessing outputs and src/ data/model code, aligns each saved
.npz prediction file against metadata test rows in original order, verifies
labels/generators row-for-row, and checks the mean absolute probability
difference gate (< 0.01). Saves Set A predictions and results/v3/gate.csv.

Progress is persisted after every image batch under results/v3/setA_preds/_partial
so an interrupted run resumes from the last completed batch (plan rule 4).
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_e5_e7 import build_stratified_50k_subset  # noqa: E402
from src.data.datasets import DeepfakeImageDataset  # noqa: E402
from src.data.logo import build_logo_fold_splits  # noqa: E402
from src.train.engine import (  # noqa: E402
    _forward_batch,
    build_model_and_mode,
    get_amp_config,
)

V3_DIR = REPO_ROOT / "results" / "v3"
LOG_PATH = V3_DIR / "log.txt"
PRED_DIR = V3_DIR / "setA_preds"
PARTIAL_DIR = PRED_DIR / "_partial"
MASTER_META = REPO_ROOT / "outputs" / "deepfake_project" / "metadata.csv"
SAMPLE_META = Path("C:/content/setA_metadata.csv")
AUDITED = V3_DIR / "audited_models_quick.csv"
GATE_THRESHOLD = 0.01
BATCH_SIZE = 64
# PNG decode (~64 img/s single thread) exceeds model throughput; num_workers=0
# avoids Windows spawn startup overhead for each of the 15 model loaders.
NUM_WORKERS = 0


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def model_prediction_relpath(exp: str, model: str, seed: int = 42) -> str:
    return f"{exp}_{model}_{seed}.npz"


def _save_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def infer_with_resume(
    model: torch.nn.Module,
    mode: str,
    eval_df: pd.DataFrame,
    out_npz: Path,
    ckpt_rel: str,
    label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Run inference, saving cumulative results after each batch and resuming."""
    device = torch.device("cpu")
    n_total = len(eval_df)
    partial_path = PARTIAL_DIR / f"{out_npz.stem}.partial.npz"

    prev_logits: list[np.ndarray] = []
    prev_labels: list[np.ndarray] = []
    prev_gens: list[str] = []
    if partial_path.is_file():
        with np.load(partial_path, allow_pickle=True) as pz:
            ok = (
                int(pz["n_total"]) == n_total
                and str(pz["checkpoint"].item() if pz["checkpoint"].ndim == 0 else pz["checkpoint"]) == ckpt_rel
            )
            if ok:
                prev_logits = [np.asarray(x, dtype=np.float32) for x in pz["logits"]]
                prev_labels = [np.asarray(x, dtype=np.int64) for x in pz["labels"]]
                prev_gens = [str(x) for x in pz["generators"]]
            else:
                partial_path.unlink(missing_ok=True)
    start_row = sum(len(a) for a in prev_logits)
    if start_row > 0:
        prev_labels_cat = np.concatenate(prev_labels, axis=0)
        if (
            not np.array_equal(prev_labels_cat, eval_df["label"].iloc[:start_row].to_numpy(dtype=np.int64))
            or prev_gens != eval_df["generator"].astype(str).iloc[:start_row].tolist()
        ):
            log(f"WARN {label}: partial rows mismatch eval_df; discarding partial and restarting")
            prev_logits, prev_labels, prev_gens = [], [], []
            start_row = 0
            partial_path.unlink(missing_ok=True)
        else:
            print(f"[{label}] resuming from row {start_row}/{n_total}", flush=True)

    if start_row < n_total:
        sub_df = eval_df.iloc[start_row:].reset_index(drop=True)
        ds = DeepfakeImageDataset(sub_df, mode=mode)
        loader = DataLoader(
            ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=False,
        )
        model.eval()
        amp_enabled, amp_dtype, _ = get_amp_config(device)
        for batch in tqdm(
            loader,
            total=(len(sub_df) + BATCH_SIZE - 1) // BATCH_SIZE,
            desc=label,
            leave=False,
        ):
            with torch.inference_mode():
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ):
                    out = _forward_batch(model, batch, mode, device)
                    logits_b = out["main"].squeeze(-1)
                logits_np = logits_b.float().cpu().numpy()
            prev_logits.append(logits_np)
            prev_labels.append(batch["label"].numpy().astype(np.int64))
            prev_gens.extend(str(g) for g in batch["generator"])
            logits_cat = np.concatenate(prev_logits, axis=0)
            labels_cat = np.concatenate(prev_labels, axis=0)
            gens_arr = np.asarray(prev_gens, dtype=str)
            _save_npz_atomic(
                partial_path,
                logits=[logits_cat],
                labels=[labels_cat],
                generators=gens_arr,
                n_total=np.int64(n_total),
                checkpoint=np.asarray(ckpt_rel),
                rows_done=np.int64(len(logits_cat)),
            )

    logits_np = np.concatenate(prev_logits, axis=0)
    labels_np = np.concatenate(prev_labels, axis=0)
    gens_np = np.asarray(prev_gens, dtype=str)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -60.0, 60.0)))
    return logits_np, probs_np, labels_np, gens_np, False


def main() -> None:
    t0 = time.perf_counter()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    log("STEP 4 gate: START")

    master = pd.read_csv(MASTER_META)
    master["source_id"] = master["source_id"].astype(str)
    master_test = master[master["split"] == "test"].reset_index(drop=True)
    sample = pd.read_csv(SAMPLE_META)
    sample["source_id"] = sample["source_id"].astype(str)
    audited = pd.read_csv(AUDITED)

    # Build reference test DataFrames once (preserving metadata row order).
    logo_refs = {}
    for gen in ("inpainting", "insight", "text2img"):
        _tr, _va, te = build_logo_fold_splits(master, gen)
        te = te.reset_index(drop=True)
        te["source_id"] = te["source_id"].astype(str)
        logo_refs[gen] = te
    e7_ref = build_stratified_50k_subset(master, seed=42)
    e7_ref_test = e7_ref[e7_ref["split"] == "test"].reset_index(drop=True)
    e7_ref_test["source_id"] = e7_ref_test["source_id"].astype(str)

    gate_rows = []
    failed = []
    t_inf_total = 0.0
    for idx, arow in audited.iterrows():
        exp = str(arow["experiment"])
        model_name = str(arow["model"])
        seed = int(arow["seed"])
        ckpt_path = REPO_ROOT / str(arow["file"])
        ckpt_rel = str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/")
        preds_path = (
            REPO_ROOT
            / "outputs"
            / "deepfake_project"
            / "preds"
            / model_prediction_relpath(exp, model_name, seed)
        )
        if not preds_path.is_file():
            raise FileNotFoundError(f"Missing saved npz for gate: {preds_path}")

        if exp.startswith("E3_LOGO_"):
            gen = exp.replace("E3_LOGO_", "")
            ref = logo_refs[gen]
            eval_df = sample[sample["generator"].isin(["wiki", gen])].copy()
            ref_sub = ref[ref["source_id"].isin(set(eval_df["source_id"]))]
            subset_name = f"held_out_{gen}_plus_reals"
        elif exp == "E7":
            ref = e7_ref_test
            e7_ids = set(ref["source_id"])
            eval_df = sample[sample["source_id"].isin(e7_ids)].copy()
            ref_sub = ref[ref["source_id"].isin(set(eval_df["source_id"]))]
            subset_name = "e7_50k_test_overlap"
        else:
            ref = master_test
            eval_df = sample.copy()
            ref_sub = ref[ref["source_id"].isin(set(eval_df["source_id"]))]
            subset_name = "all_test"

        # Verify alignment in original metadata order using unique (source_id, generator).
        ref_keys = list(zip(ref_sub["source_id"], ref_sub["generator"].astype(str)))
        eval_keys = list(zip(eval_df["source_id"], eval_df["generator"].astype(str)))
        if ref_keys != eval_keys:
            key_to_pos = {
                (str(r.source_id), str(r.generator)): i
                for i, r in eval_df.reset_index(drop=True).iterrows()
            }
            if set(key_to_pos) != set(ref_keys):
                raise ValueError(
                    f"Alignment key set mismatch for {exp}/{model_name}: "
                    f"ref={len(ref_keys)} eval={len(eval_keys)}"
                )
            order = [key_to_pos[k] for k in ref_keys]
            eval_df = eval_df.reset_index(drop=True).iloc[order].reset_index(drop=True)
        else:
            eval_df = eval_df.reset_index(drop=True)

        z = np.load(preds_path, allow_pickle=True)
        saved_probs_all = np.asarray(z["probs"], dtype=np.float64)
        saved_labels_all = np.asarray(z["labels"], dtype=np.int64)
        saved_gens_all = np.asarray(z["generators"]).astype(str)
        if len(z["labels"]) != len(ref):
            raise ValueError(
                f"Saved npz length {len(z['labels'])} != reference {len(ref)} for {preds_path}"
            )
        if not np.array_equal(saved_labels_all, ref["label"].to_numpy(dtype=np.int64)):
            raise ValueError(f"Saved npz labels mismatch metadata rows: {preds_path}")
        if not np.array_equal(saved_gens_all, ref["generator"].astype(str).to_numpy()):
            raise ValueError(f"Saved npz generators mismatch metadata rows: {preds_path}")

        full_key_to_pos = {
            (str(s), str(g)): i
            for i, (s, g) in enumerate(zip(ref["source_id"], ref["generator"].astype(str)))
        }
        ref_positions = np.array(
            [
                full_key_to_pos[(str(r.source_id), str(r.generator))]
                for r in eval_df.itertuples(index=False)
            ],
            dtype=np.int64,
        )
        expected_labels = saved_labels_all[ref_positions]
        expected_gens = saved_gens_all[ref_positions]
        if not np.array_equal(expected_labels, eval_df["label"].to_numpy(dtype=np.int64)):
            raise ValueError(f"Aligned labels mismatch for {exp}/{model_name}")
        if not np.array_equal(expected_gens, eval_df["generator"].astype(str).to_numpy()):
            raise ValueError(f"Aligned generators mismatch for {exp}/{model_name}")

        out_npz = PRED_DIR / f"{exp}_{model_name}_{seed}_setA.npz"
        row_keys = np.asarray(
            [f"{s}|{g}" for s, g in zip(eval_df["source_id"], eval_df["generator"])],
            dtype=str,
        )
        reused = False
        if out_npz.is_file():
            with np.load(out_npz, allow_pickle=True) as oz:
                same = (
                    "probs" in oz.files
                    and "logits" in oz.files
                    and "labels" in oz.files
                    and "generators" in oz.files
                    and "row_keys" in oz.files
                    and np.array_equal(oz["row_keys"].astype(str), row_keys)
                    and np.array_equal(oz["labels"].astype(np.int64), eval_df["label"].to_numpy(dtype=np.int64))
                    and np.array_equal(oz["generators"].astype(str), eval_df["generator"].astype(str).to_numpy())
                )
                if same:
                    logits = np.asarray(oz["logits"], dtype=np.float32)
                    probs = np.asarray(oz["probs"], dtype=np.float64)
                    labels = np.asarray(oz["labels"], dtype=np.int64)
                    gens = np.asarray(oz["generators"]).astype(str)
                    reused = True
        if not reused:
            ti0 = time.perf_counter()
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model, mode = build_model_and_mode(
                arch=str(ckpt["arch"]),
                pretrained=False,
                image_size=224,
                use_aux=bool(ckpt.get("use_aux", True)),
            )
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()
            logits, probs, labels, gens, _ = infer_with_resume(
                model=model,
                mode=mode,
                eval_df=eval_df,
                out_npz=out_npz,
                ckpt_rel=ckpt_rel,
                label=f"{exp}/{model_name}/s{seed}",
            )
            inf_dt = time.perf_counter() - ti0
            t_inf_total += inf_dt
            if not np.array_equal(labels, eval_df["label"].to_numpy(dtype=np.int64)):
                raise ValueError(f"New inference labels mismatch for {exp}/{model_name}")
            if not np.array_equal(gens.astype(str), eval_df["generator"].astype(str).to_numpy()):
                raise ValueError(f"New inference generators mismatch for {exp}/{model_name}")
            _save_npz_atomic(
                out_npz,
                probs=np.asarray(probs, dtype=np.float64),
                logits=np.asarray(logits, dtype=np.float64),
                labels=np.asarray(labels, dtype=np.int64),
                generators=np.asarray(gens, dtype=str),
                row_keys=row_keys,
                source_id=eval_df["source_id"].astype(str).to_numpy(),
                checkpoint=np.asarray(ckpt_rel),
                experiment=np.asarray(exp),
                model=np.asarray(model_name),
                seed=np.int64(seed),
            )
            partial_path = PARTIAL_DIR / f"{out_npz.stem}.partial.npz"
            partial_path.unlink(missing_ok=True)
        else:
            inf_dt = 0.0
            print(f"[{exp}/{model_name}/s{seed}] reusing completed Set A predictions", flush=True)

        orig_probs = saved_probs_all[ref_positions]
        diff = np.abs(probs - orig_probs)
        mean_abs_diff = float(diff.mean())
        max_abs_diff = float(diff.max())
        gate_pass = mean_abs_diff < GATE_THRESHOLD

        orig_auc = float(roc_auc_score(labels, orig_probs)) if len(np.unique(labels)) > 1 else float("nan")
        new_auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else float("nan")

        row = {
            "experiment": exp,
            "model": model_name,
            "seed": seed,
            "checkpoint": ckpt_rel,
            "saved_npz": str(preds_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "subset": subset_name,
            "n_rows": int(len(eval_df)),
            "n_source_ids": int(eval_df["source_id"].nunique()),
            "mean_abs_prob_diff": mean_abs_diff,
            "max_abs_prob_diff": max_abs_diff,
            "gate_threshold": GATE_THRESHOLD,
            "gate_pass": bool(gate_pass),
            "original_auc": orig_auc,
            "new_auc": new_auc,
            "auc_abs_diff": abs(new_auc - orig_auc),
            "inference_seconds": round(inf_dt, 2),
            "reused_completed_seta_preds": bool(reused),
            "new_preds_file": str(out_npz.relative_to(REPO_ROOT)).replace("\\", "/"),
        }
        gate_rows.append(row)
        status = "PASS" if gate_pass else "FAIL"
        if not gate_pass:
            failed.append(row)
        log(
            f"STEP 4 gate [{idx+1}/{len(audited)}] {exp}/{model_name}/s{seed} {status} "
            f"rows={len(eval_df)} subset={subset_name} mean_abs_diff={mean_abs_diff:.6g} "
            f"max_abs_diff={max_abs_diff:.6g} orig_auc={orig_auc:.6f} new_auc={new_auc:.6f} "
            f"inference_s={inf_dt:.2f}"
        )

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(V3_DIR / "gate.csv", index=False)

    summary = {
        "scope": "Quick",
        "gate_threshold_mean_abs_prob_diff": GATE_THRESHOLD,
        "models_evaluated": int(len(gate_df)),
        "models_passed": int(gate_df["gate_pass"].sum()),
        "models_failed": int((~gate_df["gate_pass"]).sum()),
        "max_mean_abs_prob_diff": float(gate_df["mean_abs_prob_diff"].max()),
        "inference_seconds_total": round(t_inf_total, 2),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "failed_models": [
            f"{r['experiment']}/{r['model']}/s{r['seed']}" for r in failed
        ],
    }
    (V3_DIR / "gate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(
        f"STEP 4 gate: DONE duration_s={time.perf_counter()-t0:.2f} "
        f"evaluated={len(gate_df)} passed={summary['models_passed']} failed={summary['models_failed']} "
        f"max_mean_abs_diff={summary['max_mean_abs_prob_diff']:.6g} "
        f"inference_seconds={summary['inference_seconds_total']:.2f}"
    )
    if failed:
        log("STEP 4 gate: STOP - gate failure; models excluded/reported per plan rule 7")
        raise SystemExit(2)


if __name__ == "__main__":
    main()

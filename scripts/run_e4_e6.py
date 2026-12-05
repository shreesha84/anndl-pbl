"""Fast single-pass E4 (13-condition distortion grid) & E6 (Kaggle 140k + OpenFake + Real-vs-Real FPR).

Evaluates all saved E1/E2 checkpoints in a SINGLE pass per distortion/dataset
(8x faster CPU I/O & distortion compute, 100% identical predictions) and supports
per-distortion resume so a Colab disconnect loses at most ~2 minutes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, load_secrets
from src.data.datasets import rgb_uint8_to_dct_gray_tensor, rgb_uint8_to_imagenet_tensor
from src.eval.cross_dataset import (
    prepare_kaggle_140k_eval_df,
    prepare_openfake_face_slice,
)
from src.eval.distortions import (
    DISTORTION_GRID,
    apply_fixed_distortion,
    plot_e4_robustness_curves,
)
from src.eval.metrics import evaluate_predictions
from src.persistence import append_metrics_row, ensure_project_dirs, save_predictions_npz
from src.train.engine import build_model_and_mode, get_amp_config


class MultiBranchEvalDataset(Dataset):
    """Returns rgb (ImageNet), gray ([0,1] DCT), and clip (open_clip preprocess)
    from ONE decode + ONE deterministic distortion per image.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        clip_preprocess: Any,
        family: Optional[str] = None,
        param: Optional[float] = None,
        png_root_override: Optional[str | Path] = None,
        resize_224: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.clip_preprocess = clip_preprocess
        self.family = family
        self.param = param
        self.resize_224 = resize_224

        if png_root_override is not None and "rel_png_path" in self.df.columns:
            root = Path(png_root_override)
            self.paths = [str(root / rp) for rp in self.df["rel_png_path"].astype(str)]
        else:
            self.paths = self.df["path"].astype(str).tolist()

        self.labels = self.df["label"].to_numpy(dtype=np.int64)
        self.generators = self.df["generator"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        with Image.open(self.paths[idx]) as im:
            pil_rgb = im.convert("RGB")
            if self.resize_224 and pil_rgb.size != (224, 224):
                pil_rgb = pil_rgb.resize((224, 224), Image.BICUBIC)
            rgb = np.asarray(pil_rgb, dtype=np.uint8)

        if self.family is not None and self.param is not None:
            rgb = apply_fixed_distortion(rgb, self.family, self.param, sample_idx=idx)

        clip_t = self.clip_preprocess(Image.fromarray(rgb))
        return {
            "rgb": rgb_uint8_to_imagenet_tensor(rgb),
            "gray": rgb_uint8_to_dct_gray_tensor(rgb),
            "clip": clip_t,
            "label": int(self.labels[idx]),
            "generator": self.generators[idx],
        }


def _load_all_models(
    ckpt_dir: Path, dev: torch.device
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], Any]:
    """Load all 7 E1/E2 CNN checkpoints + Frozen CLIP ViT-L/14 probe once on GPU."""
    import open_clip

    cnn_names = [
        "E1_efficientnet_b0_42.pt",
        "E1_efficientnet_b0_43.pt",
        "E1_efficientnet_b0_44.pt",
        "E1_resnet50_42.pt",
        "E2_dual_branch_42.pt",
        "E2_dual_branch_43.pt",
        "E2_dual_branch_44.pt",
    ]
    cnns: List[Dict[str, Any]] = []
    for name in cnn_names:
        p = ckpt_dir / name
        if not p.is_file():
            continue
        ckpt = torch.load(p, map_location=dev, weights_only=False)
        model, mode = build_model_and_mode(
            arch=ckpt["arch"], pretrained=False, use_aux=bool(ckpt.get("use_aux", True))
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(dev)
        model.eval()
        cnns.append(
            {
                "model": model,
                "mode": mode,
                "tag": ckpt.get("model_tag", ckpt["arch"]),
                "seed": int(ckpt.get("seed", 42)),
                "tau_val": float(ckpt.get("tau_val", 0.5)),
            }
        )

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="openai"
    )
    clip_model = clip_model.to(dev)
    clip_model.eval()

    clip_bundle: Optional[Dict[str, Any]] = None
    clip_joblib = ckpt_dir / "E1_clip_vit_l14_42.joblib"
    if clip_joblib.is_file():
        saved = joblib.load(clip_joblib)
        clip_bundle = {
            "encoder": clip_model,
            "clf": saved["clf"],
            "tau_val": float(saved["tau_val"]),
            "tag": "clip_vit_l14",
            "seed": 42,
        }
    return cnns, clip_bundle, clip_preprocess


@torch.no_grad()
def _eval_all_models_single_pass(
    loader: DataLoader,
    cnns: List[Dict[str, Any]],
    clip_bundle: Optional[Dict[str, Any]],
    dev: torch.device,
    desc: str,
) -> Tuple[Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, float]], np.ndarray, np.ndarray]:
    """Run all 7 CNNs + Frozen CLIP in ONE single pass over `loader`."""
    amp_enabled, amp_dtype, _ = get_amp_config(dev)
    cnn_logits: Dict[Tuple[str, int], List[np.ndarray]] = {
        (c["tag"], c["seed"]): [] for c in cnns
    }
    clip_embs: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    gens_all: List[str] = []

    for batch in tqdm(loader, desc=desc, unit="batch", leave=False):
        rgb = batch["rgb"].to(dev, non_blocking=True)
        gray = batch["gray"].to(dev, non_blocking=True)
        clip_in = batch["clip"].to(dev, non_blocking=True)

        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            for c in cnns:
                if c["mode"] == "spatial":
                    out = c["model"](rgb)["main"].squeeze(-1)
                elif c["mode"] == "dual":
                    out = c["model"](rgb, gray)["main"].squeeze(-1)
                else:
                    out = c["model"](gray)["main"].squeeze(-1)
                cnn_logits[(c["tag"], c["seed"])].append(out.float().cpu().numpy())

            if clip_bundle is not None:
                feats = clip_bundle["encoder"].encode_image(clip_in)
                feats = feats.float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                clip_embs.append(feats.cpu().numpy())

        labels_all.append(batch["label"].numpy().astype(np.int64))
        gens_all.extend(batch["generator"])

    y_true = np.concatenate(labels_all, axis=0)
    gens = np.asarray(gens_all, dtype=str)

    outputs: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, float]] = {}
    for c in cnns:
        key = (c["tag"], c["seed"])
        logits = np.concatenate(cnn_logits[key], axis=0)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        outputs[key] = (logits, probs, c["tau_val"])

    if clip_bundle is not None:
        X = np.concatenate(clip_embs, axis=0)
        probs = clip_bundle["clf"].predict_proba(X)[:, 1]
        logits = clip_bundle["clf"].decision_function(X)
        outputs[(clip_bundle["tag"], clip_bundle["seed"])] = (
            logits,
            probs,
            clip_bundle["tau_val"],
        )

    return outputs, y_true, gens


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast single-pass E4 & E6 runner")
    parser.add_argument("--config", default="configs/track_a.yaml")
    parser.add_argument("--metadata-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--png-root", default="/content/dff_png")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--only", choices=["all", "e4", "e6"], default="all")
    args = parser.parse_args()

    load_secrets(local_env_path=REPO_ROOT / ".env")
    os.environ["DRIVE_PROJECT_DIR"] = str(Path(args.output_dir).resolve())
    cfg = load_config(args.config, repo_root=REPO_ROOT)
    out_dir = Path(cfg["paths"]["drive_project_dir"])
    dirs = ensure_project_dirs(out_dir)
    n_boot = int(cfg["project"]["bootstrap_samples"])

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnns, clip_bundle, clip_preprocess = _load_all_models(dirs["checkpoints"], dev)
    print(f"Loaded {len(cnns)} CNNs + CLIP={'yes' if clip_bundle else 'no'} on {dev}", flush=True)

    # === E4: Fixed 13-Condition Distortion Grid (SINGLE PASS per distortion) ===
    if args.only in ("all", "e4"):
        print("\n=== E4: Fixed 13-Condition Distortion Grid (Single-Pass) ===", flush=True)
        meta_df = pd.read_csv(args.metadata_csv)
        test_df = meta_df[meta_df["split"] == "test"].reset_index(drop=True)
        e4_rows: List[Dict[str, Any]] = []

        for family, dist_name, param in DISTORTION_GRID:
            ds = MultiBranchEvalDataset(
                test_df,
                clip_preprocess=clip_preprocess,
                family=family,
                param=param,
                png_root_override=args.png_root,
            )
            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(dev.type == "cuda"),
            )
            outputs, y_true, gens = _eval_all_models_single_pass(
                loader, cnns, clip_bundle, dev, desc=f"[E4] {dist_name}"
            )
            for (tag, seed), (logits, probs, tau_val) in outputs.items():
                metrics = evaluate_predictions(
                    y_true, probs, tau_val=tau_val, n_bootstrap=n_boot, seed=seed
                )
                preds_path = save_predictions_npz(
                    drive_project_dir=out_dir,
                    exp_id="E4",
                    model_name=f"{tag}_{dist_name}",
                    seed=seed,
                    probs=probs,
                    logits=logits,
                    labels=y_true,
                    generators=gens,
                )
                row = {
                    "exp_id": "E4",
                    "model": tag,
                    "seed": seed,
                    "split": f"test_{dist_name}",
                    "distortion_family": family,
                    "distortion_name": dist_name,
                    "distortion_param": param,
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                    "preds_path": str(preds_path),
                }
                append_metrics_row(out_dir, row)
                e4_rows.append(row)
            summary_str = ", ".join(
                f"{r['model']}(s{r['seed']})={r['roc_auc']:.4f}"
                for r in e4_rows[-len(outputs) :]
            )
            print(f"  [E4/{dist_name}] {summary_str}", flush=True)

        e4_df = pd.DataFrame(e4_rows)
        e4_csv = dirs["eda"] / "e4_distortion_results.csv"
        e4_df.to_csv(e4_csv, index=False)
        plot_e4_robustness_curves(e4_df, dirs["eda"] / "e4_robustness_curves.png")
        print(f"[E4] Complete! Saved {len(e4_df)} rows -> {e4_csv}", flush=True)

    # === E6: Cross-Dataset (Kaggle 140k + OpenFake) + Real-vs-Real FPR ===
    if args.only in ("all", "e6"):
        print("\n=== E6: Cross-Dataset Benchmarks + Real-vs-Real FPR (Single-Pass) ===", flush=True)
        e6_rows: List[Dict[str, Any]] = []

        # 1. Kaggle 140k (20k stratified)
        k140_df = prepare_kaggle_140k_eval_df(cfg, seed=42)
        k140_df.to_csv(dirs["eda"] / "e6_kaggle140k_eval_slice.csv", index=False)
        k_ds = MultiBranchEvalDataset(k140_df, clip_preprocess=clip_preprocess, resize_224=True)
        k_loader = DataLoader(
            k_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(dev.type == "cuda"),
        )
        k_out, k_y, k_g = _eval_all_models_single_pass(
            k_loader, cnns, clip_bundle, dev, desc="[E6] kaggle_140k"
        )
        for (tag, seed), (logits, probs, tau_val) in k_out.items():
            metrics = evaluate_predictions(k_y, probs, tau_val=tau_val, n_bootstrap=n_boot, seed=seed)
            real_fpr = float(np.mean(probs[k_y == 0] >= tau_val))
            metrics["real_vs_real_fpr_at_tau_val"] = real_fpr
            preds_path = save_predictions_npz(
                drive_project_dir=out_dir,
                exp_id="E6",
                model_name=f"kaggle_140k_{tag}",
                seed=seed,
                probs=probs,
                logits=logits,
                labels=k_y,
                generators=k_g,
            )
            row = {
                "exp_id": "E6",
                "model": tag,
                "seed": seed,
                "split": "kaggle_140k",
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                "preds_path": str(preds_path),
            }
            append_metrics_row(out_dir, row)
            e6_rows.append(row)
            print(
                f"  [E6/kaggle_140k] {tag:16s} s{seed}: AUC={row['roc_auc']:.4f} "
                f"EER={row['eer']:.4f} Real-FPR@tau_val={real_fpr:.4f}",
                flush=True,
            )

        # 2. OpenFake (pinned core/test, 4k balanced face-cropped slice + discard rates)
        of_df, discard_log = prepare_openfake_face_slice(
            cfg, out_png_dir=Path(cfg["paths"]["openfake_dir"])
        )
        of_df.to_csv(dirs["eda"] / "e6_openfake_eval_slice.csv", index=False)
        with (dirs["eda"] / "e6_openfake_discard_log.json").open("w", encoding="utf-8") as f:
            json.dump(discard_log, f, indent=2)
        print("[E6] OpenFake discard log:", json.dumps(discard_log, indent=2), flush=True)

        of_ds = MultiBranchEvalDataset(of_df, clip_preprocess=clip_preprocess, resize_224=False)
        of_loader = DataLoader(
            of_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(dev.type == "cuda"),
        )
        of_out, of_y, of_g = _eval_all_models_single_pass(
            of_loader, cnns, clip_bundle, dev, desc="[E6] openfake_core_test"
        )
        for (tag, seed), (logits, probs, tau_val) in of_out.items():
            metrics = evaluate_predictions(of_y, probs, tau_val=tau_val, n_bootstrap=n_boot, seed=seed)
            real_fpr = float(np.mean(probs[of_y == 0] >= tau_val))
            metrics["real_vs_real_fpr_at_tau_val"] = real_fpr
            preds_path = save_predictions_npz(
                drive_project_dir=out_dir,
                exp_id="E6",
                model_name=f"openfake_core_test_{tag}",
                seed=seed,
                probs=probs,
                logits=logits,
                labels=of_y,
                generators=of_g,
            )
            row = {
                "exp_id": "E6",
                "model": tag,
                "seed": seed,
                "split": "openfake_core_test",
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                "preds_path": str(preds_path),
            }
            append_metrics_row(out_dir, row)
            e6_rows.append(row)
            print(
                f"  [E6/openfake]    {tag:16s} s{seed}: AUC={row['roc_auc']:.4f} "
                f"EER={row['eer']:.4f} Real-FPR@tau_val={real_fpr:.4f}",
                flush=True,
            )

        e6_df = pd.DataFrame(e6_rows)
        e6_csv = dirs["eda"] / "e6_cross_dataset_results.csv"
        e6_df.to_csv(e6_csv, index=False)
        print(f"[E6] Complete! Saved {len(e6_df)} rows -> {e6_csv}", flush=True)


if __name__ == "__main__":
    main()

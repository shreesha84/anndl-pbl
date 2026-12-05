"""E4: Exact Fixed Distortion Grid (Section 6) & Robustness Evaluation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data.datasets import rgb_uint8_to_dct_gray_tensor, rgb_uint8_to_imagenet_tensor
from src.eval.metrics import evaluate_predictions
from src.persistence import append_metrics_row, save_predictions_npz
from src.train.engine import build_model_and_mode, get_amp_config, predict_loader

# Exact 13-condition fixed distortion grid from Section 6 of the plan
DISTORTION_GRID: List[Tuple[str, str, float]] = [
    ("jpeg", "jpeg_q90", 90),
    ("jpeg", "jpeg_q70", 70),
    ("jpeg", "jpeg_q50", 50),
    ("jpeg", "jpeg_q30", 30),
    ("blur", "blur_s0.5", 0.5),
    ("blur", "blur_s1.0", 1.0),
    ("blur", "blur_s2.0", 2.0),
    ("noise", "noise_s0.01", 0.01),
    ("noise", "noise_s0.03", 0.03),
    ("noise", "noise_s0.05", 0.05),
    ("resize", "resize_0.75", 0.75),
    ("resize", "resize_0.50", 0.50),
    ("resize", "resize_0.25", 0.25),
]


def apply_fixed_distortion(
    rgb_uint8: np.ndarray,
    family: str,
    param: float,
    sample_idx: int,
    base_seed: int = 2026,
) -> np.ndarray:
    """Apply a single deterministic distortion from the exact Section 6 grid.

    * `jpeg`: JPEG compress at quality `int(param)` and decode back to RGB uint8.
    * `blur`: Gaussian blur with `sigma = param`.
    * `noise`: Additive Gaussian noise with `sigma = param` on `[0, 1]` scale,
      seeded deterministically per `sample_idx` so EVERY model sees the exact
      same noisy image.
    * `resize`: Bilinear downscale by `param`, bicubic upscale back to original
      `(H, W)` (224x224).
    """
    h, w = rgb_uint8.shape[:2]

    if family == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(rgb_uint8).save(buf, format="JPEG", quality=int(param))
        buf.seek(0)
        with Image.open(buf) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    if family == "blur":
        return cv2.GaussianBlur(rgb_uint8, (0, 0), sigmaX=float(param), sigmaY=float(param))

    if family == "noise":
        rng = np.random.default_rng(base_seed + int(sample_idx) * 1009 + int(round(param * 1000)))
        arr = rgb_uint8.astype(np.float32) / 255.0
        noisy = arr + rng.normal(0.0, float(param), size=arr.shape).astype(np.float32)
        return np.clip(np.round(noisy * 255.0), 0, 255).astype(np.uint8)

    if family == "resize":
        new_w = max(8, int(round(w * float(param))))
        new_h = max(8, int(round(h * float(param))))
        down = cv2.resize(rgb_uint8, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        up = cv2.resize(down, (w, h), interpolation=cv2.INTER_CUBIC)
        return up

    raise ValueError(f"Unknown distortion family: {family}")


class DistortedTestDataset(Dataset):
    """Deterministic on-the-fly distorted test dataset for CNNs and CLIP."""

    def __init__(
        self,
        df: pd.DataFrame,
        mode: str,
        family: str,
        param: float,
        png_root_override: Optional[str | Path] = None,
        clip_preprocess: Optional[Callable[[Image.Image], torch.Tensor]] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.family = family
        self.param = param
        self.clip_preprocess = clip_preprocess

        if png_root_override is not None and "rel_png_path" in self.df.columns:
            root = Path(png_root_override)
            self.paths = [str(root / rp) for rp in self.df["rel_png_path"].astype(str)]
        else:
            self.paths = self.df["path"].astype(str).tolist()

        self.labels = self.df["label"].to_numpy(dtype=np.float32)
        self.generators = self.df["generator"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        with Image.open(self.paths[idx]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        distorted = apply_fixed_distortion(rgb, self.family, self.param, sample_idx=idx)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        gen = self.generators[idx]

        if self.mode == "clip":
            assert self.clip_preprocess is not None
            return {
                "clip": self.clip_preprocess(Image.fromarray(distorted)),
                "label": label,
                "generator": gen,
            }

        item: Dict[str, Any] = {"label": label, "generator": gen}
        if self.mode in ("spatial", "dual"):
            item["rgb"] = rgb_uint8_to_imagenet_tensor(distorted)
        if self.mode in ("freq", "dual"):
            item["gray"] = rgb_uint8_to_dct_gray_tensor(distorted)
        return item


@torch.no_grad()
def eval_cnn_on_distortion_grid(
    ckpt_path: str | Path,
    test_df: pd.DataFrame,
    drive_project_dir: str | Path,
    png_root_override: Optional[str | Path] = None,
    batch_size: int = 256,
    num_workers: int = 4,
    n_bootstrap: int = 1000,
    exp_id: str = "E4",
    device: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Evaluate a saved CNN checkpoint across all 13 fixed distortion levels."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    arch = ckpt["arch"]
    use_aux = bool(ckpt.get("use_aux", True))
    model_tag = ckpt.get("model_tag", arch)
    seed = int(ckpt.get("seed", 42))
    tau_val = float(ckpt.get("tau_val", 0.5))

    model, mode = build_model_and_mode(arch=arch, pretrained=False, use_aux=use_aux)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(dev)
    model.eval()

    rows: List[Dict[str, Any]] = []
    for family, dist_name, param in tqdm(
        DISTORTION_GRID, desc=f"[{exp_id}/{model_tag}/s{seed}] Grid", unit="dist"
    ):
        ds = DistortedTestDataset(
            test_df, mode=mode, family=family, param=param, png_root_override=png_root_override
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(dev.type == "cuda"),
        )
        logits, probs, labels, gens = predict_loader(model, loader, mode, dev)
        metrics = evaluate_predictions(
            labels, probs, tau_val=tau_val, n_bootstrap=n_bootstrap, seed=seed
        )
        preds_path = save_predictions_npz(
            drive_project_dir=drive_project_dir,
            exp_id=exp_id,
            model_name=f"{model_tag}_{dist_name}",
            seed=seed,
            probs=probs,
            logits=logits,
            labels=labels,
            generators=gens,
        )
        row = {
            "exp_id": exp_id,
            "model": model_tag,
            "seed": seed,
            "split": f"test_{dist_name}",
            "distortion_family": family,
            "distortion_name": dist_name,
            "distortion_param": param,
            **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            "preds_path": str(preds_path),
        }
        append_metrics_row(drive_project_dir, row)
        rows.append(row)
    return rows


@torch.no_grad()
def eval_clip_on_distortion_grid(
    clip_joblib_path: str | Path,
    test_df: pd.DataFrame,
    drive_project_dir: str | Path,
    png_root_override: Optional[str | Path] = None,
    batch_size: int = 256,
    num_workers: int = 4,
    n_bootstrap: int = 1000,
    exp_id: str = "E4",
    device: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Evaluate saved Frozen CLIP ViT-L/14 probe on all 13 live-distorted test sets."""
    import joblib
    import open_clip

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    saved = joblib.load(clip_joblib_path)
    clf = saved["clf"]
    tau_val = float(saved["tau_val"])

    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    model = model.to(dev)
    model.eval()
    amp_enabled, amp_dtype, _ = get_amp_config(dev)

    rows: List[Dict[str, Any]] = []
    for family, dist_name, param in tqdm(
        DISTORTION_GRID, desc=f"[{exp_id}/clip_vit_l14/s42] Grid", unit="dist"
    ):
        ds = DistortedTestDataset(
            test_df,
            mode="clip",
            family=family,
            param=param,
            png_root_override=png_root_override,
            clip_preprocess=preprocess,
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(dev.type == "cuda"),
        )
        embs_list, labels_list, gens_list = [], [], []
        for batch in loader:
            imgs = batch["clip"].to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                feats = model.encode_image(imgs)
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            embs_list.append(feats.cpu().numpy())
            labels_list.append(batch["label"].numpy().astype(np.int64))
            gens_list.extend(batch["generator"])

        X_dist = np.concatenate(embs_list, axis=0)
        y_true = np.concatenate(labels_list, axis=0)
        gens = np.asarray(gens_list, dtype=str)

        probs = clf.predict_proba(X_dist)[:, 1]
        logits = clf.decision_function(X_dist)
        metrics = evaluate_predictions(
            y_true, probs, tau_val=tau_val, n_bootstrap=n_bootstrap, seed=42
        )
        preds_path = save_predictions_npz(
            drive_project_dir=drive_project_dir,
            exp_id=exp_id,
            model_name=f"clip_vit_l14_{dist_name}",
            seed=42,
            probs=probs,
            logits=logits,
            labels=y_true,
            generators=gens,
        )
        row = {
            "exp_id": exp_id,
            "model": "clip_vit_l14",
            "seed": 42,
            "split": f"test_{dist_name}",
            "distortion_family": family,
            "distortion_name": dist_name,
            "distortion_param": param,
            **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            "preds_path": str(preds_path),
        }
        append_metrics_row(drive_project_dir, row)
        rows.append(row)
    return rows


def plot_e4_robustness_curves(e4_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot 2x2 robustness curves (ROC-AUC vs severity) for JPEG, Blur, Noise, Resize."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    specs = [
        ("jpeg", "JPEG Compression Quality", "Quality (higher = cleaner)", True),
        ("blur", "Gaussian Blur", "Sigma (higher = blurrier)", False),
        ("noise", "Additive Gaussian Noise", "Sigma on [0, 1] scale", False),
        ("resize", "Down-Up Resize", "Downscale Factor (higher = cleaner)", True),
    ]
    for ax, (fam, title, xlabel, invert_x) in zip(axes.flat, specs):
        sub = e4_df[e4_df["distortion_family"] == fam]
        for model_name, mdf in sub.groupby("model"):
            agg = mdf.groupby("distortion_param")["roc_auc"].agg(["mean", "std"]).reset_index()
            agg = agg.sort_values("distortion_param", ascending=not invert_x)
            x = agg["distortion_param"].to_numpy()
            y = agg["mean"].to_numpy()
            yerr = agg["std"].fillna(0.0).to_numpy()
            ax.plot(x, y, marker="o", linewidth=2, label=str(model_name))
            if np.any(yerr > 0):
                ax.fill_between(x, y - yerr, y + yerr, alpha=0.18)
        if invert_x:
            ax.invert_xaxis()
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test ROC-AUC")
        ax.set_ylim(0.45, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left")

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

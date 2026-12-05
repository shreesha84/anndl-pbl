"""E6: Cross-Dataset Evaluation (Kaggle 140k + OpenFake) & Real-vs-Real FPR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.datasets import DeepfakeImageDataset
from src.data.download import IMAGE_EXTENSIONS, download_kaggle_140k
from src.data.preprocess import compute_square_crop_box, ensure_yunet_model
from src.eval.metrics import evaluate_predictions, metrics_at_threshold
from src.persistence import append_metrics_row, save_predictions_npz
from src.train.engine import build_model_and_mode, get_amp_config, predict_loader


def prepare_kaggle_140k_eval_df(
    cfg: Dict[str, Any],
    seed: int = 42,
) -> pd.DataFrame:
    """Download Kaggle 140k and build a fixed stratified 20k evaluation table.

    Uses the official `test` split (10k real FFHQ + 10k StyleGAN fake) first,
    topping up from `valid`/`train` if needed. Images are resized to 224x224
    on-the-fly during evaluation (already face-cropped 256x256 JPEGs).
    """
    k_root = download_kaggle_140k(cfg)
    target_total = int(cfg["datasets"]["kaggle_140k"]["eval_subsample_size"])
    target_per_class = target_total // 2

    # Locate the real_vs_fake directory inside kagglehub download
    candidates = [
        k_root / "real_vs_fake" / "real-vs-fake",
        k_root / "real-vs-fake",
        k_root,
    ]
    base_dir = next((c for c in candidates if (c / "test").is_dir()), k_root)

    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for cls_name, label, gen in [("real", 0, "kaggle_ffhq_real"), ("fake", 1, "kaggle_stylegan_fake")]:
        collected: List[Path] = []
        for sp in ("test", "valid", "train"):
            d = base_dir / sp / cls_name
            if not d.is_dir():
                continue
            imgs = sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            collected.extend(imgs)
            if len(collected) >= target_per_class:
                break
        if len(collected) < target_per_class:
            raise RuntimeError(
                f"Kaggle 140k: found only {len(collected)} images for '{cls_name}', expected >= {target_per_class}"
            )
        chosen_idx = rng.choice(len(collected), size=target_per_class, replace=False)
        for idx in sorted(chosen_idx):
            p = collected[int(idx)]
            rows.append(
                {
                    "path": str(p),
                    "label": label,
                    "generator": gen,
                    "source_id": p.stem,
                    "split": "kaggle_140k_eval",
                }
            )
    return pd.DataFrame(rows)


def _detect_and_crop_face_yunet(
    detector: Any,
    rgb_uint8: np.ndarray,
    img_size: int = 224,
    margin: float = 1.3,
) -> Optional[np.ndarray]:
    """Return a 224x224 RGB face crop if YuNet detects a face, else None (discard)."""
    img_h, img_w = rgb_uint8.shape[:2]
    if img_h < 32 or img_w < 32:
        return None
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    scale = 1.0
    max_det_side = 640
    if max(img_w, img_h) > max_det_side:
        scale = max_det_side / float(max(img_w, img_h))
        det_w = max(16, int(round(img_w * scale)))
        det_h = max(16, int(round(img_h * scale)))
        det_bgr = cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        det_w, det_h = img_w, img_h
        det_bgr = bgr

    detector.setInputSize((det_w, det_h))
    _, faces = detector.detect(det_bgr)
    if faces is None or len(faces) == 0:
        return None

    best_idx = int(np.argmax(faces[:, 14]))
    fx, fy, fw, fh = faces[best_idx, :4]
    if fw <= 8 or fh <= 8:
        return None

    bbox = (float(fx / scale), float(fy / scale), float(fw / scale), float(fh / scale))
    x1, y1, x2, y2 = compute_square_crop_box(img_w, img_h, bbox, margin=margin)
    crop = rgb_uint8[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if min(crop.shape[0], crop.shape[1]) >= img_size else cv2.INTER_CUBIC
    return cv2.resize(crop, (img_size, img_size), interpolation=interp)


def _parse_openfake_label(row: Dict[str, Any]) -> Optional[int]:
    """Parse OpenFake real (0) vs fake (1) label across string or int encodings."""
    val = row.get("label")
    if isinstance(val, (int, np.integer)):
        return int(val) if int(val) in (0, 1) else None
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("real", "0", "authentic", "human"):
            return 0
        if low in ("fake", "1", "synthetic", "ai", "generated"):
            return 1
    return None


def prepare_openfake_face_slice(
    cfg: Dict[str, Any],
    out_png_dir: str | Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stream pinned OpenFake (`core`/`test`), YuNet face-crop balanced 4k slice,
    and log face-detection discard rates SEPARATELY for real and fake images
    (mandatory Section 2.3 & Section 8 requirement).
    """
    from datasets import load_dataset

    of_cfg = cfg["datasets"]["openfake"]
    target_total = int(of_cfg["target_balanced_faces"])
    target_per_class = target_total // 2
    img_size = int(cfg["preprocessing"]["image_size"])
    margin = float(cfg["preprocessing"]["bbox_margin"])

    out_dir = Path(out_png_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = ensure_yunet_model(Path(cfg["paths"]["local_staging_dir"]) / "models")
    detector = cv2.FaceDetectorYN.create(
        model=str(model_path),
        config="",
        input_size=(320, 320),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
    )

    ds = load_dataset(
        of_cfg["repo_id"],
        of_cfg["config_name"],
        split=of_cfg["split_name"],
        revision=of_cfg["revision"],
        streaming=True,
    )

    seen = {0: 0, 1: 0}
    kept = {0: 0, 1: 0}
    discarded = {0: 0, 1: 0}
    rows: List[Dict[str, Any]] = []

    pbar = tqdm(total=target_total, desc="Streaming OpenFake -> YuNet face slice", unit="face")
    for idx, sample in enumerate(ds):
        lbl = _parse_openfake_label(sample)
        if lbl is None:
            continue
        if kept[lbl] >= target_per_class:
            if kept[0] >= target_per_class and kept[1] >= target_per_class:
                break
            continue

        seen[lbl] += 1
        img_obj = sample.get("image")
        if img_obj is None:
            discarded[lbl] += 1
            continue
        try:
            rgb = np.asarray(img_obj.convert("RGB"), dtype=np.uint8)
        except Exception:
            discarded[lbl] += 1
            continue

        crop = _detect_and_crop_face_yunet(detector, rgb, img_size=img_size, margin=margin)
        if crop is None:
            discarded[lbl] += 1
            continue

        cls_str = "real" if lbl == 0 else "fake"
        model_gen = str(sample.get("model") or sample.get("generator") or cls_str)
        fname = f"{cls_str}_{kept[lbl]:05d}.png"
        save_p = out_dir / cls_str / fname
        save_p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop).save(save_p, format="PNG")

        rows.append(
            {
                "path": str(save_p),
                "rel_png_path": f"{cls_str}/{fname}",
                "label": lbl,
                "generator": f"openfake_{model_gen}",
                "source_id": f"openfake_{idx}",
                "split": "openfake_core_test",
            }
        )
        kept[lbl] += 1
        pbar.update(1)
        if (kept[0] + kept[1]) % 250 == 0:
            import gc
            gc.collect()
        if kept[0] >= target_per_class and kept[1] >= target_per_class:
            break
    pbar.close()

    discard_log = {
        "repo_id": of_cfg["repo_id"],
        "revision": of_cfg["revision"],
        "config_name": of_cfg["config_name"],
        "split_name": of_cfg["split_name"],
        "real_0": {
            "seen": seen[0],
            "kept_faces": kept[0],
            "discarded_no_face": discarded[0],
            "discard_rate": round(discarded[0] / max(1, seen[0]), 6),
        },
        "fake_1": {
            "seen": seen[1],
            "kept_faces": kept[1],
            "discarded_no_face": discarded[1],
            "discard_rate": round(discarded[1] / max(1, seen[1]), 6),
        },
    }
    return pd.DataFrame(rows), discard_log


class Resize224Dataset(DeepfakeImageDataset):
    """DeepfakeImageDataset that resizes inputs (e.g. 256x256 Kaggle 140k) to 224x224."""

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        path = self.paths[idx]
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        generator = self.generators[idx]

        with Image.open(path) as im:
            pil_rgb = im.convert("RGB")
            if self.mode == "clip":
                assert self.clip_preprocess is not None
                return {"clip": self.clip_preprocess(pil_rgb), "label": label, "generator": generator}
            if pil_rgb.size != (224, 224):
                pil_rgb = pil_rgb.resize((224, 224), Image.BICUBIC)
            rgb_uint8 = np.asarray(pil_rgb, dtype=np.uint8)

        from src.data.datasets import rgb_uint8_to_dct_gray_tensor, rgb_uint8_to_imagenet_tensor

        item: Dict[str, Any] = {"label": label, "generator": generator}
        if self.mode in ("spatial", "dual"):
            item["rgb"] = rgb_uint8_to_imagenet_tensor(rgb_uint8)
        if self.mode in ("freq", "dual"):
            item["gray"] = rgb_uint8_to_dct_gray_tensor(rgb_uint8)
        return item


@torch.no_grad()
def eval_cnn_on_cross_dataset(
    ckpt_path: str | Path,
    eval_df: pd.DataFrame,
    dataset_tag: str,
    drive_project_dir: str | Path,
    batch_size: int = 256,
    num_workers: int = 4,
    n_bootstrap: int = 1000,
    exp_id: str = "E6",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Zero-shot evaluate a saved CNN on Kaggle 140k or OpenFake + Real-vs-Real FPR."""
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

    ds = Resize224Dataset(eval_df, mode=mode)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev.type == "cuda")
    )
    logits, probs, labels, gens = predict_loader(model, loader, mode, dev)
    metrics = evaluate_predictions(labels, probs, tau_val=tau_val, n_bootstrap=n_bootstrap, seed=seed)

    # Mandatory Real-vs-Real FPR sanity check at DFF tau_val
    real_mask = labels == 0
    real_fpr_at_tau_val = float(np.mean(probs[real_mask] >= tau_val)) if real_mask.any() else float("nan")
    metrics["real_vs_real_fpr_at_tau_val"] = real_fpr_at_tau_val

    preds_path = save_predictions_npz(
        drive_project_dir=drive_project_dir,
        exp_id=exp_id,
        model_name=f"{dataset_tag}_{model_tag}",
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
        "split": dataset_tag,
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
        "preds_path": str(preds_path),
    }
    append_metrics_row(drive_project_dir, row)
    return row


@torch.no_grad()
def eval_clip_on_cross_dataset(
    clip_joblib_path: str | Path,
    eval_df: pd.DataFrame,
    dataset_tag: str,
    drive_project_dir: str | Path,
    batch_size: int = 256,
    num_workers: int = 4,
    n_bootstrap: int = 1000,
    exp_id: str = "E6",
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Zero-shot evaluate Frozen CLIP ViT-L/14 probe on Kaggle 140k or OpenFake + Real-vs-Real FPR."""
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

    ds = Resize224Dataset(eval_df, mode="clip", clip_preprocess=preprocess)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev.type == "cuda")
    )

    embs_list, labels_list, gens_list = [], [], []
    for batch in tqdm(loader, desc=f"[{exp_id}/{dataset_tag}/clip]", unit="batch"):
        imgs = batch["clip"].to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
            feats = model.encode_image(imgs)
        feats = feats.float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        embs_list.append(feats.cpu().numpy())
        labels_list.append(batch["label"].numpy().astype(np.int64))
        gens_list.extend(batch["generator"])

    X = np.concatenate(embs_list, axis=0)
    y_true = np.concatenate(labels_list, axis=0)
    gens = np.asarray(gens_list, dtype=str)

    probs = clf.predict_proba(X)[:, 1]
    logits = clf.decision_function(X)
    metrics = evaluate_predictions(y_true, probs, tau_val=tau_val, n_bootstrap=n_bootstrap, seed=42)
    real_mask = y_true == 0
    metrics["real_vs_real_fpr_at_tau_val"] = (
        float(np.mean(probs[real_mask] >= tau_val)) if real_mask.any() else float("nan")
    )

    preds_path = save_predictions_npz(
        drive_project_dir=drive_project_dir,
        exp_id=exp_id,
        model_name=f"{dataset_tag}_clip_vit_l14",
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
        "split": dataset_tag,
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
        "preds_path": str(preds_path),
    }
    append_metrics_row(drive_project_dir, row)
    return row

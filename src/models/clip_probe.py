"""Section 5.1 Frozen CLIP ViT-L/14 Linear Probe (UnivFD, Ojha et al., CVPR 2023)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from src.eval.metrics import evaluate_predictions, find_optimal_threshold
from src.persistence import append_metrics_row, save_predictions_npz


def extract_and_cache_clip_embeddings(
    metadata_df: pd.DataFrame,
    cache_path: str | Path,
    model_name: str = "ViT-L-14",
    pretrained: str = "openai",
    batch_size: int = 256,
    num_workers: int = 4,
    device: Optional[str] = None,
    png_root_override: Optional[str | Path] = None,
) -> Path:
    """Extract and cache 768-dim L2-normalized CLIP image embeddings once.

    Strictly uses `open_clip`'s native `preprocess` transform, `model.eval()`,
    and `torch.no_grad()`, and L2-normalizes every embedding consistently.
    """
    out_path = Path(cache_path)
    if out_path.is_file():
        print(f"[CLIP] Using cached embeddings at {out_path}")
        return out_path

    import open_clip
    import torch
    from torch.utils.data import DataLoader
    from src.data.datasets import DeepfakeImageDataset

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(dev)
    model.eval()

    ds = DeepfakeImageDataset(
        metadata_df,
        mode="clip",
        transform=None,
        clip_preprocess=preprocess,
        png_root_override=png_root_override,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
    )

    all_embs = []
    amp_dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8)
        else torch.float16
    )

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting {model_name} embeddings", unit="batch"):
            imgs = batch["clip"].to(dev, non_blocking=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                feats = model.encode_image(imgs)
            # Mandatory consistent L2 normalization in float32
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            all_embs.append(feats.cpu().numpy().astype(np.float32))

    embeddings = np.concatenate(all_embs, axis=0)
    assert embeddings.shape == (len(metadata_df), 768), f"Unexpected CLIP shape: {embeddings.shape}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embeddings=embeddings,
        labels=metadata_df["label"].to_numpy(dtype=np.int64),
        generators=np.asarray(metadata_df["generator"].astype(str).tolist(), dtype=str),
        splits=np.asarray(metadata_df["split"].astype(str).tolist(), dtype=str),
        source_ids=np.asarray(metadata_df["source_id"].astype(str).tolist(), dtype=str),
    )
    print(f"[CLIP] Saved {embeddings.shape} L2-normalized embeddings -> {out_path}")
    return out_path


def fit_and_eval_clip_probe(
    embeddings: np.ndarray,
    labels: np.ndarray,
    generators: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    drive_project_dir: str | Path,
    exp_id: str = "E1",
    model_tag: str = "clip_vit_l14",
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> Tuple[LogisticRegression, Dict[str, Any]]:
    """Train regularized LogisticRegression(class_weight='balanced') on L2-norm CLIP features."""
    X_tr, y_tr = embeddings[train_mask], labels[train_mask]
    X_va, y_va = embeddings[val_mask], labels[val_mask]
    X_te, y_te = embeddings[test_mask], labels[test_mask]
    gen_te = generators[test_mask]

    # Verify L2 normalization invariant
    norms = np.linalg.norm(X_tr[: min(100, len(X_tr))], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), "CLIP embeddings must be L2-normalized!"

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        C=1.0,
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)

    val_probs = clf.predict_proba(X_va)[:, 1]
    tau_val = find_optimal_threshold(y_va, val_probs)

    test_probs = clf.predict_proba(X_te)[:, 1]
    test_logits = clf.decision_function(X_te)
    metrics = evaluate_predictions(
        y_te, test_probs, tau_val=tau_val, n_bootstrap=n_bootstrap, seed=seed
    )

    ckpt_dir = Path(drive_project_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{exp_id}_{model_tag}_{seed}.joblib"
    joblib.dump({"clf": clf, "tau_val": tau_val}, ckpt_path)

    preds_path = save_predictions_npz(
        drive_project_dir=drive_project_dir,
        exp_id=exp_id,
        model_name=model_tag,
        seed=seed,
        probs=test_probs,
        logits=test_logits,
        labels=y_te,
        generators=gen_te,
    )
    append_metrics_row(
        drive_project_dir=drive_project_dir,
        row={
            "exp_id": exp_id,
            "model": model_tag,
            "seed": seed,
            "split": "test",
            **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            "checkpoint_path": str(ckpt_path),
            "preds_path": str(preds_path),
        },
    )
    return clf, metrics

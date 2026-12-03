"""Google Drive mounting and artifact persistence utilities (Section 3 rules)."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.config import is_colab


def mount_drive_if_colab(mount_point: str = "/content/drive") -> bool:
    """Mount Google Drive when running on Colab. Returns True if mounted."""
    if not is_colab():
        return False
    mp = Path(mount_point)
    if (mp / "MyDrive").exists():
        return True
    from google.colab import drive  # type: ignore

    drive.mount(mount_point, force_remount=False)
    return (mp / "MyDrive").exists()


def ensure_project_dirs(drive_project_dir: str | Path) -> Dict[str, Path]:
    """Create standard persistent artifact directories (Section 3.2)."""
    root = Path(drive_project_dir)
    subdirs = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "preds": root / "preds",
        "configs": root / "configs",
        "eda": root / "eda",
    }
    for p in subdirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return subdirs


def sync_file_to_drive(
    src_path: str | Path,
    drive_project_dir: str | Path,
    subdir: str = "",
    dest_name: Optional[str] = None,
) -> Path:
    """Copy a single artifact file into the persistent project directory."""
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Cannot sync missing file: {src}")
    dest_dir = Path(drive_project_dir) / subdir if subdir else Path(drive_project_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / (dest_name or src.name)
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    return dest


def save_predictions_npz(
    drive_project_dir: str | Path,
    exp_id: str,
    model_name: str,
    seed: int,
    probs: np.ndarray,
    labels: np.ndarray,
    generators: np.ndarray,
    logits: Optional[np.ndarray] = None,
    extra: Optional[Dict[str, np.ndarray]] = None,
) -> Path:
    """Persist raw test predictions to `{drive}/preds/{exp_id}_{model}_{seed}.npz`."""
    preds_dir = Path(drive_project_dir) / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    out_path = preds_dir / f"{exp_id}_{model_name}_{seed}.npz"
    payload: Dict[str, Any] = {
        "probs": np.asarray(probs, dtype=np.float64),
        "labels": np.asarray(labels, dtype=np.int64),
        "generators": np.asarray(generators, dtype=str),
    }
    if logits is not None:
        payload["logits"] = np.asarray(logits, dtype=np.float64)
    if extra:
        payload.update(extra)
    np.savez_compressed(out_path, **payload)
    return out_path


def append_metrics_row(
    drive_project_dir: str | Path,
    row: Dict[str, Any],
) -> Path:
    """Append a structured experiment metrics row to `{drive}/metrics.csv`."""
    root = Path(drive_project_dir)
    root.mkdir(parents=True, exist_ok=True)
    metrics_path = root / "metrics.csv"

    enriched = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **row,
    }
    new_df = pd.DataFrame([enriched])
    if metrics_path.is_file():
        existing = pd.read_csv(metrics_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(metrics_path, index=False)
    return metrics_path

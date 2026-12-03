"""Step 3: Fast OpenCV YuNet Face Cropping & Lossless 224x224 PNG Preprocessing."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URLS = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
)

# Per-worker cached OpenCV YuNet detector (initialized once per worker process)
_WORKER_DETECTOR: Any = None
_WORKER_IMG_SIZE: int = 224
_WORKER_MARGIN: float = 1.3


def ensure_yunet_model(cache_dir: str | Path) -> Path:
    """Download and cache the official OpenCV Zoo YuNet ONNX model (~230 KB)."""
    model_dir = Path(cache_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / YUNET_FILENAME
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path

    last_err: Optional[Exception] = None
    for url in YUNET_URLS:
        try:
            urllib.request.urlretrieve(url, str(model_path))
            if model_path.is_file() and model_path.stat().st_size > 100_000:
                return model_path
        except Exception as exc:
            last_err = exc
            model_path.unlink(missing_ok=True)

    raise RuntimeError(
        f"Failed to download {YUNET_FILENAME} from OpenCV Zoo/HF: {last_err}"
    )


def compute_square_crop_box(
    img_w: int,
    img_h: int,
    bbox: Optional[Tuple[float, float, float, float]],
    margin: float = 1.3,
) -> Tuple[int, int, int, int]:
    """Compute a clean `[x1, y1, x2, y2]` square crop box without black padding.

    * If `bbox=(x, y, bw, bh)` is provided, expand `max(bw, bh)` by `margin`
      around the face center, shift inside `[0, img_w] x [0, img_h]` when
      possible, and clamp to image bounds.
    * If `bbox` is None, fall back to the largest centered square crop.
    """
    if bbox is None:
        side = min(img_w, img_h)
        x1 = (img_w - side) // 2
        y1 = (img_h - side) // 2
        return x1, y1, x1 + side, y1 + side

    x, y, bw, bh = bbox
    cx = x + bw / 2.0
    cy = y + bh / 2.0
    side = min(max(bw, bh) * margin, float(min(img_w, img_h)))
    side = max(side, 1.0)

    x1 = cx - side / 2.0
    y1 = cy - side / 2.0
    x2 = x1 + side
    y2 = y1 + side

    # Shift back inside bounds while preserving the square size
    if x1 < 0:
        x2 -= x1
        x1 = 0.0
    if y1 < 0:
        y2 -= y1
        y1 = 0.0
    if x2 > img_w:
        x1 -= x2 - img_w
        x2 = float(img_w)
    if y2 > img_h:
        y1 -= y2 - img_h
        y2 = float(img_h)

    ix1 = max(0, int(round(x1)))
    iy1 = max(0, int(round(y1)))
    ix2 = min(img_w, int(round(x2)))
    iy2 = min(img_h, int(round(y2)))

    if ix2 <= ix1 or iy2 <= iy1:
        return compute_square_crop_box(img_w, img_h, None, margin=margin)
    return ix1, iy1, ix2, iy2


def _init_worker(model_path: str, img_size: int, margin: float) -> None:
    global _WORKER_DETECTOR, _WORKER_IMG_SIZE, _WORKER_MARGIN
    cv2.setNumThreads(1)
    _WORKER_IMG_SIZE = img_size
    _WORKER_MARGIN = margin
    _WORKER_DETECTOR = cv2.FaceDetectorYN.create(
        model=model_path,
        config="",
        input_size=(320, 320),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
    )


def _load_rgb_uint8(path: str) -> np.ndarray:
    """Load any image format (JPEG/PNG/GIF/MPO, L/RGBA/P/LA/RGB) as uint8 RGB."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _process_one_image(args: Tuple[int, str, str, bool]) -> Tuple[int, bool, bool]:
    """Crop a single image with YuNet (or centered-square fallback) and save lossless PNG.

    Returns `(row_idx, face_detected, skipped_existing)`.
    """
    row_idx, raw_path, png_path, overwrite = args
    out_p = Path(png_path)
    if not overwrite and out_p.is_file() and out_p.stat().st_size > 0:
        return row_idx, True, True

    rgb = _load_rgb_uint8(raw_path)
    img_h, img_w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # YuNet requires setting input size to match each image (wiki has variable sizes)
    det_w, det_h = img_w, img_h
    scale = 1.0
    # Downscale very large images for detection only to keep YuNet fast & bounded
    max_det_side = 640
    if max(img_w, img_h) > max_det_side:
        scale = max_det_side / float(max(img_w, img_h))
        det_w = max(16, int(round(img_w * scale)))
        det_h = max(16, int(round(img_h * scale)))
        det_bgr = cv2.resize(bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
    else:
        det_bgr = bgr

    _WORKER_DETECTOR.setInputSize((det_w, det_h))
    _, faces = _WORKER_DETECTOR.detect(det_bgr)

    best_bbox: Optional[Tuple[float, float, float, float]] = None
    if faces is not None and len(faces) > 0:
        # Select highest-confidence face (column 14 is confidence score)
        best_idx = int(np.argmax(faces[:, 14]))
        fx, fy, fw, fh = faces[best_idx, :4]
        if fw > 4 and fh > 4:
            best_bbox = (
                float(fx / scale),
                float(fy / scale),
                float(fw / scale),
                float(fh / scale),
            )

    face_detected = best_bbox is not None
    x1, y1, x2, y2 = compute_square_crop_box(
        img_w, img_h, best_bbox, margin=_WORKER_MARGIN
    )
    crop = bgr[y1:y2, x1:x2]

    interp = (
        cv2.INTER_AREA
        if min(crop.shape[0], crop.shape[1]) >= _WORKER_IMG_SIZE
        else cv2.INTER_CUBIC
    )
    resized = cv2.resize(crop, (_WORKER_IMG_SIZE, _WORKER_IMG_SIZE), interpolation=interp)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_p), resized, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError(f"Failed to write lossless PNG: {out_p}")

    return row_idx, face_detected, False


def preprocess_dff_to_png(
    metadata_df: pd.DataFrame,
    cfg: Dict[str, Any],
    overwrite: bool = False,
    num_workers: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run parallel YuNet face cropping across all rows of `metadata_df`.

    Logs per-class face detection and centered-square fallback rates as required
    by Step 3 of the implementation plan.
    """
    prep_cfg = cfg["preprocessing"]
    img_size = int(prep_cfg["image_size"])
    margin = float(prep_cfg["bbox_margin"])
    model_cache = Path(cfg["paths"]["local_staging_dir"]) / "models"
    model_path = ensure_yunet_model(model_cache)

    df = metadata_df.copy().reset_index(drop=True)
    tasks = [
        (i, str(row["raw_path"]), str(row["path"]), bool(overwrite))
        for i, row in df.iterrows()
    ]

    workers = num_workers or max(1, min(os.cpu_count() or 2, 8))
    face_detected_flags = np.zeros(len(df), dtype=bool)
    skipped_count = 0

    t0 = time.perf_counter()
    if workers == 1:
        _init_worker(str(model_path), img_size, margin)
        for task in tqdm(tasks, desc="YuNet face crop -> 224 PNG", unit="img"):
            idx, detected, skipped = _process_one_image(task)
            face_detected_flags[idx] = detected
            skipped_count += int(skipped)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(model_path), img_size, margin),
        ) as ex:
            for idx, detected, skipped in tqdm(
                ex.map(_process_one_image, tasks, chunksize=64),
                total=len(tasks),
                desc=f"YuNet face crop ({workers} workers) -> 224 PNG",
                unit="img",
            ):
                face_detected_flags[idx] = detected
                skipped_count += int(skipped)
    elapsed = time.perf_counter() - t0

    df["face_detected"] = face_detected_flags
    df["crop_fallback"] = ~face_detected_flags

    # Per-class fallback rate logging (mandatory Step 3 requirement)
    per_class_fallback: Dict[str, Any] = {}
    for gen, gdf in df.groupby("generator"):
        n_total = int(len(gdf))
        n_fb = int(gdf["crop_fallback"].sum())
        per_class_fallback[str(gen)] = {
            "total": n_total,
            "face_detected": n_total - n_fb,
            "fallback_centered_square": n_fb,
            "fallback_rate": round(n_fb / max(1, n_total), 6),
        }

    # Quick PNG decode throughput benchmark (Section 3.4)
    sample_paths = df["path"].iloc[: min(1000, len(df))].tolist()
    bt0 = time.perf_counter()
    for sp in sample_paths:
        with Image.open(sp) as im:
            _ = np.asarray(im)
    bt1 = time.perf_counter()
    decode_ips = len(sample_paths) / max(1e-6, bt1 - bt0)

    summary = {
        "image_size": img_size,
        "bbox_margin": margin,
        "detector": "opencv_yunet_2023mar",
        "num_workers": workers,
        "total_images": int(len(df)),
        "skipped_existing": int(skipped_count),
        "elapsed_seconds": round(elapsed, 2),
        "images_per_second": round(len(df) / max(1e-6, elapsed), 2),
        "png_decode_benchmark_ips_single_thread": round(decode_ips, 2),
        "overall_fallback_rate": round(float(df["crop_fallback"].mean()), 6),
        "per_class_fallback": per_class_fallback,
    }
    return df, summary

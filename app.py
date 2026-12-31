"""Deepfake Forensic Inspector — FastAPI Studio Workbench & Verified Inference Engine.

Serves the 4-tab Forensic Studio UI (`web/index.html`):
  1. Inspect: Single-image analysis, one-click built-in sample faces, interactive split-curtain
     viewer (Face <-> Grad-CAM / Y-Cb-Cr 2D DCT), live Grad-CAM opacity scrubber, 1-click
     4-level distortion stress-test curve, cross-model comparison, & session history.
  2. Benchmarks: Interactive E3 LOGO grouped bar chart, color-coded distortion heatmap matrix,
     and all 8 verified CSV result tables from `results/tables/`.
  3. Figures: Publication figures gallery from `results/figures/` with full-res lightbox.
  4. Methodology: Architecture overview, honest hypothesis scorecard, & limitations.

Preserves `predict_image(pil_img, model_choice)` for automated verification scripts.
"""

import base64
import csv
import io
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import compute_square_crop_box, ensure_yunet_model
from src.eval.distortions import apply_fixed_distortion

CKPT_DIR = REPO_ROOT / "outputs" / "deepfake_project" / "checkpoints"
WEB_DIR = REPO_ROOT / "web"
SAMPLES_DIR = WEB_DIR / "samples"
RESULTS_DIR = REPO_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

DISTORTION_PRESETS: Dict[str, Tuple[Optional[str], Optional[float], str]] = {
    "none": (None, None, "Clean (No Distortion)"),
    "jpeg_q70": ("jpeg", 70.0, "JPEG Quality 70"),
    "jpeg_q30": ("jpeg", 30.0, "JPEG Quality 30 (Severe)"),
    "blur_s1.0": ("blur", 1.0, "Gaussian Blur σ=1.0"),
    "blur_s2.0": ("blur", 2.0, "Gaussian Blur σ=2.0 (Severe)"),
    "noise_s0.03": ("noise", 0.03, "Gaussian Noise σ=0.03"),
    "noise_s0.05": ("noise", 0.05, "Gaussian Noise σ=0.05 (Severe)"),
    "resize_0.50": ("resize", 0.50, "Down-Up Resize 0.50×"),
    "resize_0.25": ("resize", 0.25, "Down-Up Resize 0.25× (Severe)"),
}

BUILT_IN_SAMPLES: List[Dict[str, str]] = [
    {"id": "real_wiki", "label": "Real (Wiki)", "ground_truth": "Authentic", "filename": "sample_real_wiki.png"},
    {"id": "fake_inpainting", "label": "Fake (Inpainting)", "ground_truth": "Synthetic", "filename": "sample_fake_inpainting.png"},
    {"id": "fake_insight", "label": "Fake (Face-Swap)", "ground_truth": "Synthetic", "filename": "sample_fake_insight.png"},
    {"id": "fake_text2img", "label": "Fake (Diffusion)", "ground_truth": "Synthetic", "filename": "sample_fake_text2img.png"},
]

MODEL_CHOICES: Dict[str, Dict[str, Any]] = {
    "E9-full (Spectrum-Gated CLIP + YCbCr DCT + Debiasing)": {
        "kind": "e9",
        "variant": "e9_full",
        "ckpt": CKPT_DIR / "E9_e9_full_42.pt",
        "short_name": "Spectrum-Gated Hybrid — Robust (CLIP + YCbCr DCT)",
        "summary": "1.2M trainable params on frozen CLIP ViT-L/14 + 3-channel YCbCr 2D DCT trained with grayscale & distortion augmentation.",
        "clean_auc": "0.9945 ± 0.0002",
        "noise_auc": "0.9756",
        "kaggle_auc": "0.6500",
        "note": "Best hybrid variant under severe JPEG/blur/noise/resize (>=0.970 AUC across all 13 distortions). Open-world modern generators (OpenFake) remain near chance (0.547 AUC) without retraining.",
    },
    "E9-b (Spectrum-Gated CLIP + YCbCr DCT)": {
        "kind": "e9",
        "variant": "e9_b",
        "ckpt": CKPT_DIR / "E9_e9_b_42.pt",
        "short_name": "Spectrum-Gated Hybrid — Clean (CLIP + YCbCr DCT)",
        "summary": "1.2M trainable params on frozen CLIP ViT-L/14 + 3-channel YCbCr 2D DCT. #1 on clean DFF, all 3 unseen-generator LOGO folds, and Kaggle 140k.",
        "clean_auc": "0.9980 ± 0.0001",
        "noise_auc": "0.8907",
        "kaggle_auc": "0.7880",
        "note": "Strongest in-domain (EER 2.12%), unseen LOGO (0.979–0.999), and Kaggle 140k transfer (1.71% real-vs-real FPR). Sensitive to unseen heavy JPEG/noise compared to the distortion-augmented variant.",
    },
    "E5 Dual-Branch (Distortion-Augmented CNN + DCT)": {
        "kind": "cnn",
        "ckpt": CKPT_DIR / "E5_dual_branch_distaug_42.pt",
        "short_name": "Dual-Branch CNN — Robust (EffNet-B0 + 2D DCT)",
        "summary": "EfficientNet-B0 + position-preserving grayscale 2D DCT trained with on-the-fly distortions. Supports live Grad-CAM and runs fully offline.",
        "clean_auc": "0.9950",
        "noise_auc": "0.9879",
        "kaggle_auc": "—",
        "note": "Best pure-CNN robustness under JPEG, blur, noise, and resize; runs fully offline without CLIP weights and outputs live spatial Grad-CAM.",
    },
    "E2 Dual-Branch (Clean CNN + DCT)": {
        "kind": "cnn",
        "ckpt": CKPT_DIR / "E2_dual_branch_42.pt",
        "short_name": "Dual-Branch CNN — Clean (EffNet-B0 + 2D DCT)",
        "summary": "Baseline EfficientNet-B0 + grayscale 2D DCT trained on clean DFF images. Supports live Grad-CAM and runs fully offline.",
        "clean_auc": "0.9969 ± 0.0001",
        "noise_auc": "0.5049",
        "kaggle_auc": "0.3942",
        "note": "High clean in-domain accuracy (EER 2.54%), but degrades sharply under severe Gaussian noise (0.505 AUC) and out-of-domain generators.",
    },
}

_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def _checkpoint_path(spec: Dict[str, Any]) -> Path:
    """Resolve supported checkpoints in the training output or local folder."""
    expected = Path(spec["ckpt"])
    for directory in (expected.parent, REPO_ROOT / "checkpoints"):
        candidate = directory / expected.name
        if candidate.is_file():
            return candidate
    return expected
_CLIP_CACHE: Dict[str, Any] = {}
_YUNET_DETECTOR: Any = None


def _get_yunet_detector() -> Any:
    global _YUNET_DETECTOR
    if _YUNET_DETECTOR is not None:
        return _YUNET_DETECTOR
    try:
        model_path = ensure_yunet_model(REPO_ROOT / "outputs" / "deepfake_project" / "models_cache")
        _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold=0.6, nms_threshold=0.3, top_k=5000
        )
    except Exception:
        _YUNET_DETECTOR = False
    return _YUNET_DETECTOR


def crop_face_224(pil_img: Image.Image) -> Tuple[np.ndarray, str]:
    """Detect primary face with YuNet (1.3x margin) or fall back to centered square crop -> 224x224 RGB."""
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    det = _get_yunet_detector()
    bbox = None
    status = "Center square crop (fallback)"

    if det is not False:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        det.setInputSize((w, h))
        _, faces = det.detect(bgr)
        if faces is not None and len(faces) > 0:
            best = faces[int(np.argmax(faces[:, -1]))]
            bbox = (float(best[0]), float(best[1]), float(best[2]), float(best[3]))
            status = f"YuNet face crop (conf {best[-1]:.2f})"

    x1, y1, x2, y2 = compute_square_crop_box(w, h, bbox, margin=1.3)
    crop = rgb[y1:y2, x1:x2]
    crop_224 = np.asarray(Image.fromarray(crop).resize((224, 224), Image.BICUBIC), dtype=np.uint8)
    return crop_224, status


def _channel_to_dct_img(ch01: np.ndarray) -> Image.Image:
    dct = cv2.dct(ch01.astype(np.float32))
    log_mag = np.log(np.abs(dct) + 1e-6)
    lo, hi = np.percentile(log_mag, [2, 99])
    norm = np.clip((log_mag - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    vis_u8 = (norm * 255.0).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(vis_u8, cv2.COLORMAP_INFERNO)
    return Image.fromarray(cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB))


def compute_ycbcr_dct_previews(rgb_224: np.ndarray) -> Dict[str, Image.Image]:
    """Compute visual 2D log-magnitude DCT heatmaps for Y, Cb, and Cr channels (ITU-R BT.601)."""
    r = rgb_224[:, :, 0].astype(np.float32) / 255.0
    g = rgb_224[:, :, 1].astype(np.float32) / 255.0
    b = rgb_224[:, :, 2].astype(np.float32) / 255.0
    y = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0.0, 1.0)
    cb = np.clip(-0.168736 * r - 0.331264 * g + 0.5 * b + 0.5, 0.0, 1.0)
    cr = np.clip(0.5 * r - 0.418688 * g - 0.081312 * b + 0.5, 0.0, 1.0)
    return {
        "y": _channel_to_dct_img(y),
        "cb": _channel_to_dct_img(cb),
        "cr": _channel_to_dct_img(cr),
    }


def compute_log_dct_preview(rgb_224: np.ndarray) -> Image.Image:
    """Backward-compatible luminance (Y) 2D log-magnitude DCT preview."""
    return compute_ycbcr_dct_previews(rgb_224)["y"]


def _compute_live_gradcam(
    model: Any, rgb_224: np.ndarray, rgb_t: Any, gray_t: Any, mode: str
) -> Tuple[Image.Image, Image.Image]:
    """Return `(blended_overlay_pil, raw_heatmap_pil)` from the `(B, 1280, 7, 7)` conv layer."""
    import torch.nn.functional as F

    activations: List[Any] = []
    gradients: List[Any] = []
    target_layer = model.get_gradcam_target_layer()

    h1 = target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out.detach()))
    h2 = target_layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0].detach()))
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        out = model(rgb_t, gray_t) if mode == "dual" else model(rgb_t)
        logit = out["main"].squeeze()
        logit.backward()

        act = activations[0]
        grad = gradients[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / max(float(cam_np.max() - cam_np.min()), 1e-8)
    finally:
        h1.remove()
        h2.remove()

    heat_bgr = cv2.applyColorMap((np.clip(cam_np, 0.0, 1.0) * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = np.clip(0.55 * rgb_224.astype(np.float32) + 0.45 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    return Image.fromarray(blended), Image.fromarray(heat_rgb)


def _pil_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _load_clip_encoder(dev: Any) -> Tuple[Any, Any]:
    if "encoder" not in _CLIP_CACHE:
        import open_clip

        enc, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
        enc = enc.to(dev)
        enc.eval()
        for p in enc.parameters():
            p.requires_grad = False
        _CLIP_CACHE["encoder"] = enc
        _CLIP_CACHE["preprocess"] = preprocess
    return _CLIP_CACHE["encoder"], _CLIP_CACHE["preprocess"]


def _load_model_bundle(choice: str) -> Dict[str, Any]:
    import torch

    if choice in _MODEL_CACHE:
        return _MODEL_CACHE[choice]

    if choice not in MODEL_CHOICES:
        raise ValueError(f"Unknown model choice: {choice}")
    spec = MODEL_CHOICES[choice]
    ckpt_path = _checkpoint_path(spec)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)

    if spec["kind"] == "e9":
        from src.models.spectrum_gated_hybrid import SpectrumGatedCLIPDCTHybrid

        model = SpectrumGatedCLIPDCTHybrid(variant=spec["variant"], image_size=224).to(dev)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        bundle = {
            "kind": "e9",
            "model": model,
            "tau_val": float(ckpt.get("tau_val", 0.5)),
            "dev": dev,
        }
    else:
        from src.train.engine import build_model_and_mode

        model, mode = build_model_and_mode(
            arch=ckpt["arch"], pretrained=False, use_aux=bool(ckpt.get("use_aux", True))
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(dev)
        model.eval()
        bundle = {
            "kind": "cnn",
            "mode": mode,
            "model": model,
            "tau_val": float(ckpt.get("tau_val", 0.5)),
            "dev": dev,
        }

    _MODEL_CACHE[choice] = bundle
    return bundle


def analyze_pil_image(
    pil_img: Image.Image,
    model_choice: str,
    distortion_key: str = "none",
    include_gradcam: bool = True,
    include_visuals: bool = True,
) -> Dict[str, Any]:
    """Structured inference returning probabilities, calibrated verdict, gate alpha, Grad-CAM, and Y/Cb/Cr DCT."""
    import torch
    from src.data.datasets import rgb_uint8_to_dct_gray_tensor, rgb_uint8_to_imagenet_tensor

    t0 = time.perf_counter()
    crop_224, crop_status = crop_face_224(pil_img)

    dist_family, dist_param, dist_label = DISTORTION_PRESETS.get(
        distortion_key, (None, None, "Clean (No Distortion)")
    )
    if dist_family is not None and dist_param is not None:
        crop_224 = apply_fixed_distortion(crop_224, dist_family, dist_param, sample_idx=42)

    dct_maps = compute_ycbcr_dct_previews(crop_224) if include_visuals else {}
    bundle = _load_model_bundle(model_choice)
    dev = bundle["dev"]
    tau_val = bundle["tau_val"]

    alpha_val: Optional[float] = None
    gradcam_img: Optional[Image.Image] = None
    gradcam_heat: Optional[Image.Image] = None

    with torch.no_grad():
        if bundle["kind"] == "e9":
            clip_enc, clip_prep = _load_clip_encoder(dev)
            clip_in = clip_prep(Image.fromarray(crop_224)).unsqueeze(0).to(dev)
            clip_feat = clip_enc.encode_image(clip_in).float()
            clip_feat = clip_feat / clip_feat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            rgb01 = torch.from_numpy(np.transpose(crop_224.astype(np.float32) / 255.0, (2, 0, 1))).unsqueeze(0).to(dev)
            out = bundle["model"](clip_feat, rgb01)
            logit = float(out["main"].squeeze().item())
            alpha_val = float(out["alpha"].squeeze().item())
        else:
            rgb_t = rgb_uint8_to_imagenet_tensor(crop_224).unsqueeze(0).to(dev)
            gray_t = rgb_uint8_to_dct_gray_tensor(crop_224).unsqueeze(0).to(dev)
            if bundle["mode"] == "dual":
                out = bundle["model"](rgb_t, gray_t)
            elif bundle["mode"] == "spatial":
                out = bundle["model"](rgb_t)
            else:
                out = bundle["model"](gray_t)
            logit = float(out["main"].squeeze().item())

    if bundle["kind"] == "cnn" and include_gradcam and include_visuals and bundle["mode"] in ("dual", "spatial"):
        rgb_t_gc = rgb_uint8_to_imagenet_tensor(crop_224).unsqueeze(0).to(dev)
        gray_t_gc = rgb_uint8_to_dct_gray_tensor(crop_224).unsqueeze(0).to(dev)
        gradcam_img, gradcam_heat = _compute_live_gradcam(bundle["model"], crop_224, rgb_t_gc, gray_t_gc, bundle["mode"])

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    prob_fake = float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))
    is_fake = prob_fake >= tau_val

    return {
        "is_fake": is_fake,
        "verdict": "FAKE (AI-Generated)" if is_fake else "REAL (Authentic Photo)",
        "prob_fake": prob_fake,
        "prob_real": 1.0 - prob_fake,
        "tau_val": tau_val,
        "alpha": alpha_val,
        "crop_status": crop_status,
        "distortion_label": dist_label,
        "device": dev.type,
        "elapsed_ms": elapsed_ms,
        "model_choice": model_choice,
        "crop_img": Image.fromarray(crop_224) if include_visuals else None,
        "dct_img": dct_maps.get("y"),
        "dct_maps": dct_maps,
        "gradcam_img": gradcam_img,
        "gradcam_heat": gradcam_heat,
    }


def predict_image(
    pil_img: Optional[Image.Image], model_choice: str
) -> Tuple[Dict[str, float], str, Optional[Image.Image], Optional[Image.Image]]:
    """Backward-compatible helper used by automated E8 verification scripts."""
    if pil_img is None:
        return {}, "Please upload a face image.", None, None

    res = analyze_pil_image(pil_img, model_choice, distortion_key="none", include_gradcam=False)
    details = [
        f"### Verdict: **{res['verdict']}**",
        f"- **P(Fake):** `{res['prob_fake']:.4f}` | **Calibrated Threshold (`tau_val`):** `{res['tau_val']:.4f}`",
        f"- **Model:** `{model_choice}`",
        f"- **Preprocessing:** {res['crop_status']} -> `224x224` RGB",
    ]
    if res["alpha"] is not None:
        a = res["alpha"]
        details.append(
            f"- **Learned Spectrum Gate `alpha(x)`:** `{a:.3f}` "
            f"(`{a*100:.1f}%` YCbCr DCT / `{(1.0-a)*100:.1f}%` Frozen CLIP)"
        )
    scores = {"FAKE (AI-Generated)": res["prob_fake"], "REAL (Authentic Photo)": res["prob_real"]}
    return scores, "\n".join(details), res["crop_img"], res["dct_img"]


def _read_csv_table(csv_path: Path) -> Dict[str, Any]:
    if not csv_path.is_file():
        return {"columns": [], "rows": []}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return {"columns": [], "rows": []}
    return {"columns": rows[0], "rows": rows[1:]}


def create_fastapi_app() -> Any:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    api = FastAPI(title="Deepfake Forensic Inspector")
    api.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    if FIGURES_DIR.is_dir():
        api.mount("/results-figures", StaticFiles(directory=str(FIGURES_DIR)), name="results-figures")

    @api.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @api.get("/api/models")
    async def list_models() -> JSONResponse:
        items: List[Dict[str, Any]] = []
        for key, spec in MODEL_CHOICES.items():
            if _checkpoint_path(spec).is_file():
                items.append(
                    {
                        "key": key,
                        "short_name": spec["short_name"],
                        "kind": spec["kind"],
                        "summary": spec["summary"],
                        "clean_auc": spec["clean_auc"],
                        "noise_auc": spec["noise_auc"],
                        "kaggle_auc": spec["kaggle_auc"],
                        "note": spec["note"],
                    }
                )
        distortions = [{"key": k, "label": v[2]} for k, v in DISTORTION_PRESETS.items()]
        samples = [
            {**s, "url": f"/static/samples/{s['filename']}"}
            for s in BUILT_IN_SAMPLES
            if (SAMPLES_DIR / s["filename"]).is_file()
        ]
        return JSONResponse({"models": items, "distortions": distortions, "samples": samples})

    @api.get("/api/benchmarks")
    async def get_benchmarks() -> JSONResponse:
        table_specs = [
            ("in_domain", "In-Domain Clean Test (E1 / E2 / E5 / E9)", "18,000 DFF test images; 3-seed mean ± std where applicable.", "table2_in_domain_summary.csv"),
            ("e3_logo", "E3 Strict 3-Fold LOGO (Unseen Generators)", "Per-fold reporting (never averaged) with seen-only validation thresholds.", "table6_e3_logo_per_fold.csv"),
            ("distortions", "E4 / E5 / E9 Distortion Matrix (ROC-AUC)", "13 fixed distortion conditions across JPEG, resize, blur, and Gaussian noise.", "table3_e4_e5_e9_distortions.csv"),
            ("cross_dataset", "E6 Cross-Dataset & Real-vs-Real FPR", "Zero-shot transfer to Kaggle 140k (20k) and OpenFake core/test (2k).", "table4_e6_cross_dataset.csv"),
            ("ablations", "E7 Architectural Ablations (50k Subset)", "Contribution of frequency branch, spatial branch, and auxiliary heads.", "table5_e7_ablations.csv"),
            ("e0_shortcuts", "E0 Forensic Metadata Shortcuts", "Raw image dimensions, file size, and format alone leak DFF labels.", "table1_e0_shortcuts.csv"),
            ("sig_e9", "Paired Significance Tests — Clean / E4 / E6", "1,000-sample paired bootstrap ΔAUC and exact McNemar p-values.", "table7_e9_significance_tests.csv"),
            ("sig_e3", "Paired Significance Tests — E3 3-Fold LOGO", "Per-fold statistical significance of Hybrid Clean and Robust vs all baselines.", "table8_e3_significance_tests.csv"),
        ]
        tables = []
        for tid, title, subtitle, filename in table_specs:
            data = _read_csv_table(TABLES_DIR / filename)
            tables.append({"id": tid, "title": title, "subtitle": subtitle, **data})

        figures = [
            {
                "id": "combined_robustness",
                "title": "Combined Distortion Robustness Curves (E4 / E5 / E9)",
                "caption": "Clean CNNs collapse to 0.50 AUC under Gaussian noise σ=0.05 while Frozen CLIP holds at 0.925 and Robust Hybrid / Robust Dual-Branch stay ≥0.970 across all 13 distortions.",
                "url": "/results-figures/combined_e4_e5_e9_robustness.png",
            },
            {
                "id": "e8_dct_spectra",
                "title": "Mean 2D Log-Magnitude YCbCr DCT Spectra (2,000 Test Images)",
                "caption": "Luminance (Y) reveals opposite generator traces (smoothing in insight vs high-frequency excess in text2img), while Cb/Cr chroma channels expose a shared +1.0 log-magnitude energy surge across all 3 fake generators.",
                "url": "/results-figures/e8_mean_dct_spectra_ycbcr.png",
            },
            {
                "id": "e9_gate_alpha",
                "title": "Spectrum Gate α(x) & ROC-AUC Across Distortions",
                "caption": "Gate α(x) remains non-collapsed across all 13 distortions; Robust Hybrid stabilizes around α ≈ 0.24–0.25 (~75% CLIP / ~25% YCbCr DCT).",
                "url": "/results-figures/e9_gate_alpha_vs_distortion.png",
            },
            {
                "id": "e8_gradcam",
                "title": "Grad-CAM Visual Explanations on (B, 1280, 7, 7) Spatial Features",
                "caption": "Comparison of EfficientNet-B0 vs Dual-Branch spatial attention across real wiki and inpainting, insight, and text2img fakes.",
                "url": "/results-figures/e8_gradcam_overlays.png",
            },
            {
                "id": "e0_forensics",
                "title": "Forensic Metadata Shortcut Distributions (E0)",
                "caption": "All 90,000 DFF fakes are fixed 512×512 RGB JPEGs while wiki reals vary widely in size and include 2,840 grayscale photos (9.5%) vs 0% of fakes.",
                "url": "/results-figures/e0_forensic_distributions.png",
            },
            {
                "id": "e4_baselines",
                "title": "Clean-Trained Baseline Robustness Curves (E4)",
                "caption": "Baseline frequency-vs-semantic crossover motivating our Spectrum-Gated Hybrid design.",
                "url": "/results-figures/e4_robustness_curves.png",
            },
        ]
        figures = [f for f in figures if (FIGURES_DIR / Path(f["url"]).name).is_file()]
        return JSONResponse({"tables": tables, "figures": figures})

    @api.post("/api/analyze")
    async def analyze(request: Request) -> JSONResponse:
        form = await request.form()
        file = form.get("file")
        model_choice = str(form.get("model_choice", ""))
        distortion_key = str(form.get("distortion", "none"))
        if model_choice not in MODEL_CHOICES:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model_choice}")
        if file is None or not hasattr(file, "read"):
            raise HTTPException(status_code=400, detail="Missing image file.")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}")

        try:
            res = analyze_pil_image(pil_img, model_choice, distortion_key=distortion_key, include_gradcam=True)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

        dct_y_uri = _pil_to_data_uri(res["dct_maps"]["y"])
        return JSONResponse(
            {
                "is_fake": res["is_fake"],
                "verdict": res["verdict"],
                "prob_fake": res["prob_fake"],
                "prob_real": res["prob_real"],
                "tau_val": res["tau_val"],
                "alpha": res["alpha"],
                "crop_status": res["crop_status"],
                "distortion_label": res["distortion_label"],
                "device": res["device"],
                "elapsed_ms": res["elapsed_ms"],
                "model_choice": res["model_choice"],
                "short_name": MODEL_CHOICES[model_choice]["short_name"],
                "crop_png_b64": _pil_to_data_uri(res["crop_img"]),
                "dct_png_b64": dct_y_uri,
                "dct_y_png_b64": dct_y_uri,
                "dct_cb_png_b64": _pil_to_data_uri(res["dct_maps"]["cb"]),
                "dct_cr_png_b64": _pil_to_data_uri(res["dct_maps"]["cr"]),
                "gradcam_png_b64": _pil_to_data_uri(res["gradcam_img"]) if res["gradcam_img"] is not None else None,
                "gradcam_heat_png_b64": _pil_to_data_uri(res["gradcam_heat"]) if res["gradcam_heat"] is not None else None,
            }
        )

    @api.post("/api/compare")
    async def compare(request: Request) -> JSONResponse:
        form = await request.form()
        file = form.get("file")
        distortion_key = str(form.get("distortion", "none"))
        scope = str(form.get("scope", "all"))
        if file is None or not hasattr(file, "read"):
            raise HTTPException(status_code=400, detail="Missing image file.")
        raw = await file.read()
        try:
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}")

        keys = [
            k for k, spec in MODEL_CHOICES.items()
            if _checkpoint_path(spec).is_file() and (scope == "all" or spec["kind"] == "cnn")
        ]
        results = []
        for k in keys:
            res = analyze_pil_image(pil_img, k, distortion_key=distortion_key, include_gradcam=False, include_visuals=False)
            results.append(
                {
                    "model_choice": k,
                    "short_name": MODEL_CHOICES[k]["short_name"],
                    "is_fake": res["is_fake"],
                    "prob_fake": res["prob_fake"],
                    "tau_val": res["tau_val"],
                    "alpha": res["alpha"],
                    "elapsed_ms": res["elapsed_ms"],
                }
            )
        return JSONResponse({"distortion_label": DISTORTION_PRESETS.get(distortion_key, (None, None, "Clean"))[2], "results": results})

    @api.post("/api/stress-test")
    async def stress_test(request: Request) -> JSONResponse:
        form = await request.form()
        file = form.get("file")
        model_choice = str(form.get("model_choice", ""))
        if model_choice not in MODEL_CHOICES:
            raise HTTPException(status_code=400, detail=f"Unknown model: {model_choice}")
        if file is None or not hasattr(file, "read"):
            raise HTTPException(status_code=400, detail="Missing image file.")
        raw = await file.read()
        try:
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}")

        stages = [
            ("none", "Clean"),
            ("jpeg_q30", "JPEG q30"),
            ("blur_s2.0", "Blur σ=2.0"),
            ("noise_s0.05", "Noise σ=0.05"),
        ]
        points = []
        for key, short_label in stages:
            res = analyze_pil_image(pil_img, model_choice, distortion_key=key, include_gradcam=False, include_visuals=False)
            points.append(
                {
                    "key": key,
                    "label": short_label,
                    "prob_fake": res["prob_fake"],
                    "is_fake": res["is_fake"],
                    "tau_val": res["tau_val"],
                    "alpha": res["alpha"],
                    "elapsed_ms": res["elapsed_ms"],
                }
            )
        return JSONResponse({"short_name": MODEL_CHOICES[model_choice]["short_name"], "points": points})

    return api


if __name__ == "__main__":
    import uvicorn

    fastapi_app = create_fastapi_app()
    print("Deepfake Forensic Inspector running at http://127.0.0.1:7860", flush=True)
    uvicorn.run(fastapi_app, host="127.0.0.1", port=7860, log_level="warning")

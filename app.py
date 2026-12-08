"""Forensic Deepfake Image Inspector — FastAPI Workbench & Verified Inference Engine.

Serves a clean, single-page forensic inspection UI (`web/index.html`) backed by our
Track A trained checkpoints in `outputs/deepfake_project/checkpoints/`:
  * E9-full (Spectrum-Gated Frozen CLIP ViT-L/14 + YCbCr 2D DCT + Forensic Debiasing)
  * E9-b    (Spectrum-Gated Frozen CLIP ViT-L/14 + YCbCr 2D DCT)
  * E5 Dual-Branch (Distortion-Augmented EfficientNet-B0 + 2D DCT)
  * E2 Dual-Branch (Clean EfficientNet-B0 + 2D DCT)

Enforces exact preprocessing parity:
  * OpenCV YuNet face detection (1.3x square margin) with centered-square fallback -> 224x224 RGB
  * Strictly isolated normalizations (ImageNet RGB, un-normalized [0,1] DCT, open_clip preprocess + L2)
  * Calibrated validation threshold `tau_val` loaded directly from each checkpoint
  * `model.eval()` + `torch.no_grad()` on all inference calls

Also preserves `predict_image(pil_img, model_choice)` for automated verification scripts.
"""

import base64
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

CKPT_DIR = REPO_ROOT / "outputs" / "deepfake_project" / "checkpoints"
WEB_DIR = REPO_ROOT / "web"

MODEL_CHOICES: Dict[str, Dict[str, Any]] = {
    "E9-full (Spectrum-Gated CLIP + YCbCr DCT + Debiasing)": {
        "kind": "e9",
        "variant": "e9_full",
        "ckpt": CKPT_DIR / "E9_e9_full_42.pt",
        "short_name": "E9-full (CLIP + YCbCr DCT + Debiasing)",
        "summary": "1.2M trainable params on frozen CLIP ViT-L/14 + 3-channel YCbCr 2D DCT trained with grayscale & distortion augmentation.",
        "clean_auc": "0.9945 ± 0.0002",
        "noise_auc": "0.9756",
        "kaggle_auc": "0.6500",
        "note": "Best E9 variant under severe JPEG/blur/noise/resize (>=0.970 AUC across all 13 distortions). Open-world modern generators (OpenFake) remain near chance (0.547 AUC) without retraining.",
    },
    "E9-b (Spectrum-Gated CLIP + YCbCr DCT)": {
        "kind": "e9",
        "variant": "e9_b",
        "ckpt": CKPT_DIR / "E9_e9_b_42.pt",
        "short_name": "E9-b (CLIP + YCbCr DCT + Gate)",
        "summary": "1.2M trainable params on frozen CLIP ViT-L/14 + 3-channel YCbCr 2D DCT. #1 on clean DFF, all 3 E3 LOGO folds, and Kaggle 140k.",
        "clean_auc": "0.9980 ± 0.0001",
        "noise_auc": "0.8907",
        "kaggle_auc": "0.7880",
        "note": "Strongest in-domain (EER 2.12%), unseen LOGO (0.979–0.999), and Kaggle 140k transfer (1.71% real-vs-real FPR). Sensitive to unseen heavy JPEG/noise compared to E9-full.",
    },
    "E5 Dual-Branch (Distortion-Augmented CNN + DCT)": {
        "kind": "cnn",
        "ckpt": CKPT_DIR / "E5_dual_branch_distaug_42.pt",
        "short_name": "E5 Dual-Branch (Distortion-Aug CNN)",
        "summary": "EfficientNet-B0 + position-preserving grayscale 2D DCT trained with on-the-fly distortions. Fast local CPU inference (no CLIP download).",
        "clean_auc": "0.9950",
        "noise_auc": "0.9879",
        "kaggle_auc": "—",
        "note": "Best pure-CNN robustness under JPEG, blur, noise, and resize; runs fully offline without CLIP weights.",
    },
    "E2 Dual-Branch (Clean CNN + DCT)": {
        "kind": "cnn",
        "ckpt": CKPT_DIR / "E2_dual_branch_42.pt",
        "short_name": "E2 Dual-Branch (Clean CNN + DCT)",
        "summary": "Baseline EfficientNet-B0 + grayscale 2D DCT trained on clean DFF images. Fast local CPU inference (no CLIP download).",
        "clean_auc": "0.9969 ± 0.0001",
        "noise_auc": "0.5049",
        "kaggle_auc": "0.3942",
        "note": "High clean in-domain accuracy (EER 2.54%), but degrades sharply under severe Gaussian noise and out-of-domain GAN/modern generators.",
    },
}

_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}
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


def compute_log_dct_preview(rgb_224: np.ndarray) -> Image.Image:
    """Compute a clean visual heatmap of the 2D log-magnitude DCT spectrum (luminance Y)."""
    gray = (
        0.299 * rgb_224[:, :, 0].astype(np.float32)
        + 0.587 * rgb_224[:, :, 1].astype(np.float32)
        + 0.114 * rgb_224[:, :, 2].astype(np.float32)
    ) / 255.0
    dct = cv2.dct(gray)
    log_mag = np.log(np.abs(dct) + 1e-6)
    lo, hi = np.percentile(log_mag, [2, 99])
    norm = np.clip((log_mag - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    vis_u8 = (norm * 255.0).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(vis_u8, cv2.COLORMAP_INFERNO)
    return Image.fromarray(cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB))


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
    ckpt_path = Path(spec["ckpt"])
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


def analyze_pil_image(pil_img: Image.Image, model_choice: str) -> Dict[str, Any]:
    """Structured inference returning probabilities, calibrated verdict, gate alpha, and evidence PNGs."""
    import torch
    from src.data.datasets import rgb_uint8_to_dct_gray_tensor, rgb_uint8_to_imagenet_tensor

    t0 = time.perf_counter()
    crop_224, crop_status = crop_face_224(pil_img)
    dct_vis = compute_log_dct_preview(crop_224)
    bundle = _load_model_bundle(model_choice)
    dev = bundle["dev"]
    tau_val = bundle["tau_val"]

    alpha_val: Optional[float] = None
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
        "device": dev.type,
        "elapsed_ms": elapsed_ms,
        "model_choice": model_choice,
        "crop_img": Image.fromarray(crop_224),
        "dct_img": dct_vis,
    }


def predict_image(
    pil_img: Optional[Image.Image], model_choice: str
) -> Tuple[Dict[str, float], str, Optional[Image.Image], Optional[Image.Image]]:
    """Backward-compatible helper used by automated E8 verification scripts."""
    if pil_img is None:
        return {}, "Please upload a face image.", None, None

    res = analyze_pil_image(pil_img, model_choice)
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


def create_fastapi_app() -> Any:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    api = FastAPI(title="Deepfake Forensic Inspector")
    api.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @api.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @api.get("/api/models")
    async def list_models() -> JSONResponse:
        items: List[Dict[str, Any]] = []
        for key, spec in MODEL_CHOICES.items():
            if Path(spec["ckpt"]).is_file():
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
        return JSONResponse({"models": items})

    @api.post("/api/analyze")
    async def analyze(request: Request) -> JSONResponse:
        form = await request.form()
        file = form.get("file")
        model_choice = str(form.get("model_choice", ""))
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
            res = analyze_pil_image(pil_img, model_choice)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

        return JSONResponse(
            {
                "is_fake": res["is_fake"],
                "verdict": res["verdict"],
                "prob_fake": res["prob_fake"],
                "prob_real": res["prob_real"],
                "tau_val": res["tau_val"],
                "alpha": res["alpha"],
                "crop_status": res["crop_status"],
                "device": res["device"],
                "elapsed_ms": res["elapsed_ms"],
                "model_choice": res["model_choice"],
                "crop_png_b64": _pil_to_data_uri(res["crop_img"]),
                "dct_png_b64": _pil_to_data_uri(res["dct_img"]),
            }
        )

    return api


if __name__ == "__main__":
    import uvicorn

    fastapi_app = create_fastapi_app()
    print("Deepfake Forensic Inspector running at http://127.0.0.1:7860", flush=True)
    uvicorn.run(fastapi_app, host="127.0.0.1", port=7860, log_level="warning")

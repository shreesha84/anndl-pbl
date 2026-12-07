"""Standalone Gradio Single-Image Deepfake Detection Demo (Section 7 / E8).

Supports our Track A trained checkpoints in `outputs/deepfake_project/checkpoints/`:
  * E9-full (Spectrum-Gated Frozen CLIP ViT-L/14 + YCbCr 2D DCT + Forensic Debiasing)
  * E9-b    (Spectrum-Gated Frozen CLIP ViT-L/14 + YCbCr 2D DCT)
  * E5 Dual-Branch (Distortion-Augmented EfficientNet-B0 + 2D DCT)
  * E2 Dual-Branch (Clean EfficientNet-B0 + 2D DCT)

Enforces exact preprocessing parity:
  * OpenCV YuNet face detection (1.3x square margin) with centered-square fallback -> 224x224 RGB
  * Strictly isolated normalizations (ImageNet RGB, un-normalized [0,1] DCT, open_clip preprocess + L2)
  * Calibrated validation threshold `tau_val` loaded directly from each checkpoint
  * `model.eval()` + `torch.no_grad()` on all inference calls
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.preprocess import compute_square_crop_box, ensure_yunet_model

CKPT_DIR = REPO_ROOT / "outputs" / "deepfake_project" / "checkpoints"
MODEL_CHOICES: Dict[str, Dict[str, Any]] = {
    "E9-full (Spectrum-Gated CLIP + YCbCr DCT + Debiasing)": {
        "kind": "e9",
        "variant": "e9_full",
        "ckpt": CKPT_DIR / "E9_e9_full_42.pt",
    },
    "E9-b (Spectrum-Gated CLIP + YCbCr DCT)": {
        "kind": "e9",
        "variant": "e9_b",
        "ckpt": CKPT_DIR / "E9_e9_b_42.pt",
    },
    "E5 Dual-Branch (Distortion-Augmented CNN + DCT)": {
        "kind": "cnn",
        "ckpt": CKPT_DIR / "E5_dual_branch_distaug_42.pt",
    },
    "E2 Dual-Branch (Clean CNN + DCT)": {
        "kind": "cnn",
        "ckpt": CKPT_DIR / "E2_dual_branch_42.pt",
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
            # Pick highest-confidence face
            best = faces[int(np.argmax(faces[:, -1]))]
            bbox = (float(best[0]), float(best[1]), float(best[2]), float(best[3]))
            status = f"YuNet face detected (conf={best[-1]:.2f})"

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


def predict_image(
    pil_img: Optional[Image.Image], model_choice: str
) -> Tuple[Dict[str, float], str, Optional[Image.Image], Optional[Image.Image]]:
    """Run calibrated end-to-end Real/Fake inference on a single uploaded image."""
    if pil_img is None:
        return {}, "Please upload a face image.", None, None

    import torch
    from src.data.datasets import rgb_uint8_to_dct_gray_tensor, rgb_uint8_to_imagenet_tensor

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

    prob_fake = float(1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0))))
    verdict = "FAKE (AI-Generated)" if prob_fake >= tau_val else "REAL (Authentic Photo)"

    details = [
        f"### Verdict: **{verdict}**",
        f"- **P(Fake):** `{prob_fake:.4f}` | **Calibrated Threshold (`tau_val`):** `{tau_val:.4f}`",
        f"- **Model:** `{model_choice}`",
        f"- **Preprocessing:** {crop_status} → `224×224` RGB",
    ]
    if alpha_val is not None:
        details.append(
            f"- **Learned Spectrum Gate `alpha(x)`:** `{alpha_val:.3f}` "
            f"(`{alpha_val*100:.1f}%` YCbCr DCT / `{(1.0-alpha_val)*100:.1f}%` Frozen CLIP)"
        )

    scores = {"FAKE (AI-Generated)": prob_fake, "REAL (Authentic Photo)": 1.0 - prob_fake}
    return scores, "\n".join(details), Image.fromarray(crop_224), dct_vis


def build_demo() -> Any:
    import gradio as gr

    with gr.Blocks(title="Deepfake Image Detection — Spectrum-Gated CLIP + YCbCr DCT") as demo:
        gr.Markdown(
            "# Deepfake Image Detection Demo\n"
            "Upload any face image to inspect calibrated **Real vs. Fake** predictions, "
            "the 2D log-magnitude DCT spectrum, and the learned **Spectrum Reliability Gate `alpha(x)`**."
        )
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(type="pil", label="Upload Face Image")
                model_dd = gr.Dropdown(
                    choices=list(MODEL_CHOICES.keys()),
                    value=list(MODEL_CHOICES.keys())[0],
                    label="Trained Model Checkpoint",
                )
                run_btn = gr.Button("Analyze Image", variant="primary")
            with gr.Column(scale=1):
                label_out = gr.Label(num_top_classes=2, label="Calibrated Probabilities")
                info_out = gr.Markdown()
                with gr.Row():
                    crop_out = gr.Image(type="pil", label="YuNet 224x224 Face Crop")
                    dct_out = gr.Image(type="pil", label="2D Log-Magnitude DCT Spectrum (Y)")

        run_btn.click(
            fn=predict_image,
            inputs=[img_in, model_dd],
            outputs=[label_out, info_out, crop_out, dct_out],
        )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)

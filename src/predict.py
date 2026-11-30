"""Run inference on one or more images using a trained FakeImageDetector checkpoint.

Example usage:
    python -m src.predict --checkpoint checkpoints/best_model.pt --input path/to/image.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.dataset import get_transforms, rgb_loader
from src.download_subset import IMAGE_EXTENSIONS
from src.model import build_model


def load_checkpoint(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(
        backbone=ckpt["backbone"],
        pretrained=False,
        dropout=ckpt.get("dropout", 0.3),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_paths(
    checkpoint_path: Path,
    input_path: Path,
) -> list[dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(checkpoint_path, device)
    _, eval_tf = get_transforms(image_size=ckpt.get("image_size", 224))
    idx_to_class = {int(k): v for k, v in ckpt["idx_to_class"].items()}

    if input_path.is_dir():
        image_paths = sorted(
            p for p in input_path.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        image_paths = [input_path]

    results: list[dict[str, object]] = []
    for path in image_paths:
        img = rgb_loader(str(path))
        tensor = eval_tf(img).unsqueeze(0).to(device)
        logit = model(tensor)
        prob_pos = float(torch.sigmoid(logit).item())

        pred_idx = 1 if prob_pos >= 0.5 else 0
        pred_label = idx_to_class[pred_idx]
        confidence = prob_pos if pred_idx == 1 else (1.0 - prob_pos)

        results.append(
            {
                "path": str(path),
                "prediction": pred_label,
                "confidence": round(confidence, 4),
                f"prob_{idx_to_class[1]}": round(prob_pos, 4),
            }
        )
        print(f"{path} -> {pred_label} (confidence={confidence:.2%})")

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict whether image(s) are fake (AI-generated) or real."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/best_model.pt"),
        help="Path to the trained model checkpoint.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to a single image file or a directory of images.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_paths(args.checkpoint, args.input)

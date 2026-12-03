"""Dataset download, revision verification, and safe DFF extraction (Step 1)."""

from __future__ import annotations

import json
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from huggingface_hub import HfApi, snapshot_download
from tqdm import tqdm

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _count_images_in_dir(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(
        1
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and "__MACOSX" not in p.parts
    )


def download_dff(cfg: Dict[str, Any], force: bool = False) -> Path:
    """Download OpenRL/DeepFakeFace archives onto local SSD using pinned SHA."""
    dff_cfg = cfg["datasets"]["dff"]
    local_dir = Path(cfg["paths"]["dff_raw_dir"])
    local_dir.mkdir(parents=True, exist_ok=True)

    # Check if all 4 class directories are already extracted or zips already present
    expected_zips = [c["zip_name"] for c in dff_cfg["classes"].values()]
    all_zips_present = all((local_dir / z).is_file() for z in expected_zips)
    all_dirs_populated = all(
        _count_images_in_dir(local_dir / cls_name) > 0
        for cls_name in dff_cfg["classes"]
    )
    if not force and (all_zips_present or all_dirs_populated):
        print(f"[DFF] Already present at {local_dir}; skipping download.")
        return local_dir

    print(
        f"[DFF] Downloading {dff_cfg['repo_id']} (revision={dff_cfg['revision'][:12]}, "
        f"license={dff_cfg['license']}) -> {local_dir}"
    )
    snapshot_download(
        repo_id=dff_cfg["repo_id"],
        repo_type="dataset",
        revision=dff_cfg["revision"],
        local_dir=str(local_dir),
        allow_patterns=["*.zip", "README.md"],
        token=os.environ.get("HF_TOKEN") or None,
    )
    return local_dir


def _extract_single_zip(zip_path: Path, target_class_dir: Path, class_name: str) -> int:
    """Safely extract a DFF zip so images land directly under `target_class_dir`
    without creating duplicate nested `{class_name}/{class_name}` folders.
    """
    target_class_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            m for m in zf.infolist()
            if not m.is_dir()
            and "__MACOSX" not in Path(m.filename).parts
            and not Path(m.filename).name.startswith("._")
        ]
        for member in tqdm(members, desc=f"Extracting {zip_path.name}", unit="file", leave=False):
            parts = list(Path(member.filename).parts)
            # Strip leading folder if it matches the class name (avoids wiki/wiki/...)
            while parts and parts[0].lower() == class_name.lower():
                parts.pop(0)
            if not parts:
                continue
            dest = target_class_dir.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src_f, dest.open("wb") as dst_f:
                dst_f.write(src_f.read())
            extracted += 1
    return extracted


def extract_dff_zips(cfg: Dict[str, Any], remove_zips: bool = False) -> Dict[str, int]:
    """Unzip all 4 DFF archives into `{dff_raw_dir}/{wiki,inpainting,insight,text2img}`."""
    dff_cfg = cfg["datasets"]["dff"]
    local_dir = Path(cfg["paths"]["dff_raw_dir"])
    counts: Dict[str, int] = {}

    for class_name, class_meta in dff_cfg["classes"].items():
        class_dir = local_dir / class_name
        existing = _count_images_in_dir(class_dir)
        if existing > 0:
            print(f"[DFF] {class_name}: already extracted ({existing:,} images).")
            counts[class_name] = existing
            continue

        zip_path = local_dir / class_meta["zip_name"]
        if not zip_path.is_file():
            raise FileNotFoundError(
                f"Expected archive not found: {zip_path}. Run download_dff(cfg) first."
            )
        _extract_single_zip(zip_path, class_dir, class_name)
        n_imgs = _count_images_in_dir(class_dir)
        counts[class_name] = n_imgs
        print(f"[DFF] {class_name}: extracted {n_imgs:,} images -> {class_dir}")

        if remove_zips:
            zip_path.unlink(missing_ok=True)
            print(f"[DFF] Removed archive {zip_path.name} to reclaim local SSD space.")

    return counts


def verify_hf_datasets(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verify Day-1 pinned revisions and licenses for DFF and OpenFake on Hugging Face."""
    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    report: Dict[str, Any] = {}

    for key in ("dff", "openfake"):
        ds_cfg = cfg["datasets"][key]
        info = api.dataset_info(repo_id=ds_cfg["repo_id"], revision=ds_cfg["revision"])
        card_license = (info.card_data.license if info.card_data else None) or "unknown"
        report[key] = {
            "repo_id": ds_cfg["repo_id"],
            "pinned_revision": ds_cfg["revision"],
            "resolved_sha": info.sha,
            "gated": bool(info.gated),
            "license": card_license,
            "config_name": ds_cfg.get("config_name"),
            "split_name": ds_cfg.get("split_name"),
        }
    return report


def verify_kaggle_access(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verify Kaggle API credentials can view xhlulu/140k-real-and-fake-faces."""
    slug = cfg["datasets"]["kaggle_140k"]["slug"]
    url = f"https://www.kaggle.com/api/v1/datasets/view/{slug}"
    req = urllib.request.Request(url)

    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    else:
        user = os.environ.get("KAGGLE_USERNAME", "").strip()
        key = os.environ.get("KAGGLE_KEY", "").strip()
        if user and key:
            import base64

            basic = base64.b64encode(f"{user}:{key}".encode()).decode()
            req.add_header("Authorization", f"Basic {basic}")

    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode())
    return {
        "slug": slug,
        "title": data.get("title", "unknown"),
        "total_bytes": data.get("totalBytes", 0),
        "status": "OK",
    }


def download_kaggle_140k(cfg: Dict[str, Any]) -> Path:
    """Download Kaggle 140k onto local SSD (used in Step 6 / E6)."""
    import kagglehub

    slug = cfg["datasets"]["kaggle_140k"]["slug"]
    path = Path(kagglehub.dataset_download(slug))
    print(f"[Kaggle 140k] Downloaded to {path}")
    return path

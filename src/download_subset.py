"""Download a balanced subset of images from Kaggle without pulling the full dataset.

Uses the Kaggle REST API v1 to paginate the dataset file listing and download
only the sampled individual image files into::

    <output_dir>/
        train/
            fake/
            real/
        val/
            fake/
            real/
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests
from PIL import Image
from tqdm import tqdm

from src.config import (
    DEFAULT_KAGGLE_DATASET,
    DEFAULT_KAGGLE_USERNAME,
    PROJECT_ROOT,
    load_kaggle_credentials,
)

KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _classify_remote_path(remote_path: str) -> tuple[str | None, str | None]:
    """Infer ``(split, label)`` from a remote path inside the Kaggle dataset.

    Returns:
        ``(split, label)`` where ``split`` is ``'train'``, ``'val'``, or ``None``
        (for flat layouts), and ``label`` is ``'fake'``, ``'real'``, or ``None``
        if the file is not a recognized image/class.
    """
    normalized = remote_path.replace("\\", "/")
    parts = [p.lower() for p in normalized.split("/") if p]
    if not parts:
        return None, None

    suffix = Path(parts[-1]).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        return None, None

    dirs = parts[:-1]
    split: str | None = None
    label: str | None = None

    for part in dirs:
        if part in {"train", "training"}:
            split = "train"
        elif part in {"test", "val", "valid", "validation"}:
            split = "val"
        elif part in {"fake", "ai", "ai_generated", "generated", "synthetic"}:
            label = "fake"
        elif part in {"real", "authentic", "human"}:
            label = "real"

    # Fallback: check filename if class wasn't in directory names
    if label is None:
        stem = Path(parts[-1]).stem.lower()
        if "fake" in stem or "ai" in stem:
            label = "fake"
        elif "real" in stem:
            label = "real"

    return split, label


def _make_session(username: str, api_key: str) -> requests.Session:
    session = requests.Session()
    session.auth = (username, api_key)
    session.headers.update({"User-Agent": "anndl-pbl-subset-downloader/1.0"})
    return session


def _request_with_retry(
    session: requests.Session,
    url: str,
    params: dict | None = None,
    timeout: int = 60,
    max_retries: int = 4,
) -> requests.Response:
    """Execute a GET request with exponential backoff for transient errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout, allow_redirects=True)
            if resp.status_code == 200:
                return resp
            if resp.status_code in {429, 500, 502, 503, 504}:
                wait = 2**attempt + random.uniform(0.1, 0.5)
                time.sleep(wait)
                continue
            resp.raise_for_status()
        except requests.RequestException as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(2**attempt)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts.")


def list_dataset_files(
    session: requests.Session,
    dataset_slug: str,
    target_train_per_class: int,
    target_val_per_class: int,
    oversample_factor: int = 3,
    page_size: int = 200,
    cache_path: Path | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Paginate the Kaggle dataset file listing until enough candidates are found.

    Returns:
        Nested dict ``{"train": {"fake": [...], "real": [...]},
        "val": {"fake": [...], "real": [...]}}``.
    """
    if cache_path is not None and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            cached = json.load(f)
        if (
            len(cached.get("train", {}).get("fake", [])) >= target_train_per_class
            and len(cached.get("train", {}).get("real", [])) >= target_train_per_class
            and len(cached.get("val", {}).get("fake", [])) >= target_val_per_class
            and len(cached.get("val", {}).get("real", [])) >= target_val_per_class
        ):
            print(f"Loaded cached file index from {cache_path}")
            return cached

    owner, slug = dataset_slug.split("/", 1)
    list_url = f"{KAGGLE_API_BASE}/datasets/list/{owner}/{slug}"

    buckets: dict[str, dict[str, list[str]]] = {
        "train": {"fake": [], "real": []},
        "val": {"fake": [], "real": []},
    }
    unsplit: dict[str, list[str]] = {"fake": [], "real": []}

    train_cap = target_train_per_class * oversample_factor
    val_cap = target_val_per_class * oversample_factor

    page_token: str | None = None
    pages_fetched = 0

    with tqdm(desc="Indexing Kaggle dataset files", unit="page") as pbar:
        while True:
            params: dict[str, str | int] = {"page_size": page_size}
            if page_token:
                params["page_token"] = page_token

            resp = _request_with_retry(session, list_url, params=params)
            payload = resp.json()

            files = (
                payload.get("datasetFiles")
                or payload.get("dataset_files")
                or payload.get("files")
                or []
            )
            if not files:
                break

            for entry in files:
                name = entry.get("name") or entry.get("ref") or ""
                split, label = _classify_remote_path(name)
                if label is None:
                    continue
                if split is None:
                    unsplit[label].append(name)
                else:
                    buckets[split][label].append(name)

            pages_fetched += 1
            pbar.update(1)
            pbar.set_postfix(
                tr_f=len(buckets["train"]["fake"]),
                tr_r=len(buckets["train"]["real"]),
                va_f=len(buckets["val"]["fake"]),
                va_r=len(buckets["val"]["real"]),
            )

            # Stop early if all 4 buckets have enough candidates to sample from
            if (
                len(buckets["train"]["fake"]) >= train_cap
                and len(buckets["train"]["real"]) >= train_cap
                and len(buckets["val"]["fake"]) >= val_cap
                and len(buckets["val"]["real"]) >= val_cap
            ):
                break

            next_token = (
                payload.get("nextPageToken")
                or payload.get("next_page_token")
                or payload.get("nextPageTokenNullable")
            )
            if not next_token:
                break
            page_token = next_token

    # If the dataset had a flat fake/real structure without train/test folders,
    # allocate files into train and val buckets.
    if (
        not buckets["train"]["fake"]
        and not buckets["train"]["real"]
        and (unsplit["fake"] or unsplit["real"])
    ):
        for label in ("fake", "real"):
            items = unsplit[label]
            val_count = min(target_val_per_class, max(1, len(items) // 5))
            buckets["val"][label] = items[:val_count]
            buckets["train"][label] = items[val_count:]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as f:
            json.dump(buckets, f)

    return buckets


def _download_single_image(
    username: str,
    api_key: str,
    dataset_slug: str,
    remote_path: str,
    dest_path: Path,
) -> bool:
    """Download and verify a single image file from Kaggle."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True

    owner, slug = dataset_slug.split("/", 1)
    encoded_file = quote(remote_path, safe="/")
    download_url = f"{KAGGLE_API_BASE}/datasets/download/{owner}/{slug}/{encoded_file}"

    session = _make_session(username, api_key)
    try:
        resp = _request_with_retry(session, download_url, timeout=60)
        raw_bytes = resp.content

        # Kaggle's single-file endpoint occasionally wraps a file in a zip archive.
        if raw_bytes[:4] == b"PK\x03\x04":
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                names = [n for n in zf.namelist() if not n.endswith("/")]
                if not names:
                    return False
                raw_bytes = zf.read(names[0])

        # Verify image integrity before saving
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(raw_bytes)
        return True
    except Exception:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        return False
    finally:
        session.close()


def download_subset(
    output_dir: Path = PROJECT_ROOT / "data" / "subset",
    dataset_slug: str = DEFAULT_KAGGLE_DATASET,
    kaggle_username: str = DEFAULT_KAGGLE_USERNAME,
    train_per_class: int = 1000,
    val_per_class: int = 250,
    seed: int = 42,
    max_workers: int = 6,
) -> Path:
    """Download a balanced subset of fake and real images into ``output_dir``."""
    creds = load_kaggle_credentials(username=kaggle_username, key_env_var="IMAGE")
    username = creds["username"]
    api_key = creds["key"]

    output_dir = Path(output_dir)
    cache_path = output_dir / "file_index.json"

    with _make_session(username, api_key) as session:
        buckets = list_dataset_files(
            session=session,
            dataset_slug=dataset_slug,
            target_train_per_class=train_per_class,
            target_val_per_class=val_per_class,
            cache_path=cache_path,
        )

    rng = random.Random(seed)
    tasks: list[tuple[str, Path]] = []

    split_targets = {"train": train_per_class, "val": val_per_class}
    for split, target_count in split_targets.items():
        for label in ("fake", "real"):
            candidates = list(buckets[split][label])
            if not candidates:
                raise RuntimeError(
                    f"No files found for {split}/{label} in Kaggle dataset '{dataset_slug}'. "
                    f"Check dataset slug or folder structure."
                )
            rng.shuffle(candidates)
            selected = candidates[: min(target_count, len(candidates))]
            for idx, remote_path in enumerate(selected):
                filename = Path(remote_path).name
                # Prefix with index to avoid filename collisions across subfolders
                dest_path = output_dir / split / label / f"{idx:05d}_{filename}"
                tasks.append((remote_path, dest_path))

    print(
        f"Downloading {len(tasks)} sampled images "
        f"(up to {train_per_class}/class train, {val_per_class}/class val) "
        f"into {output_dir}..."
    )

    succeeded = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                _download_single_image,
                username,
                api_key,
                dataset_slug,
                remote_path,
                dest_path,
            )
            for remote_path, dest_path in tasks
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading images"):
            if fut.result():
                succeeded += 1
            else:
                failed += 1

    print(f"Subset download complete: {succeeded} succeeded, {failed} failed.")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a balanced subset of fake vs. real images from Kaggle."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_KAGGLE_DATASET,
        help="Kaggle dataset slug (owner/dataset-name).",
    )
    parser.add_argument(
        "--username",
        default=DEFAULT_KAGGLE_USERNAME,
        help="Kaggle username.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "subset",
        help="Local directory to save the downloaded image subset.",
    )
    parser.add_argument(
        "--train-per-class",
        type=int,
        default=1000,
        help="Number of training images per class (fake / real).",
    )
    parser.add_argument(
        "--val-per-class",
        type=int,
        default=250,
        help="Number of validation images per class (fake / real).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling.")
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of parallel download threads.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_subset(
        output_dir=args.output_dir,
        dataset_slug=args.dataset,
        kaggle_username=args.username,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        seed=args.seed,
        max_workers=args.workers,
    )

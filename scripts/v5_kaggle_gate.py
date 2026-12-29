"""Implementation Plan v5 - Kaggle T4 batch gate fix (Quick) + Full-scope gate.

Runs as a fully offline Kaggle batch kernel (script) on a T4 GPU, saving all
outputs under /kaggle/working:

  1. Consumes prebuilt Quick Set A (750 test source_ids, seed 42, 3,000 PNGs)
     and Full Set A (1500 test source_ids, seed 42, 6,000 PNGs) PNGs and
     metadata from the attached artifact dataset.  Those PNGs were built
     locally from pinned OpenRL/DeepFakeFace raw files with the project's
     original YuNet preprocessing (src/data/preprocess.py); the Kaggle kernel
     has no internet and therefore does not download raw DFF or pip install.
  2. Reruns all 15 Quick audited models with precision matched to the saved
     logits (bfloat16 when saved logits are bfloat16-exact, float16 otherwise),
     reporting old vs new mean absolute probability differences (the 4 old
     failures are flagged).
  3. Gates all 36 available checkpoints (all seeds, CNNs, CLIP probes, E9
     hybrids) on Full Set A with matching precision.  Gate threshold stays
     mean abs prob diff < 0.01.  Passing models are recorded with the precision
     to reuse on every set (A, B, D, S, J, C); failures are excluded/reported.
     The OpenCLIP ViT-L-14 OpenAI visual weights and open_clip/vendor packages
     are bundled in the artifact dataset for offline use.
  4. Writes failure diagnostics (rebuilt image hash comparison, fallback rates,
     library versions) and per-model precision map.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

WORK = Path("/kaggle/working")
RESULTS = WORK / "results_v3_full"
RESULTS.mkdir(parents=True, exist_ok=True)
LOG_PATH = RESULTS / "log.txt"

DFF_REPO = "OpenRL/DeepFakeFace"
DFF_REVISION = "eb2a54fbf2567790bd3dc61d09fdaade6bb6c31c"
GATE_THRESHOLD = 0.01
SEED = 42
QUICK_SOURCE_IDS = 750
FULL_SOURCE_IDS = 1500
QUICK_FAILED = {
    ("E1", "resnet50", 42),
    ("E3_LOGO_insight", "efficientnet_b0", 42),
    ("E3_LOGO_text2img", "efficientnet_b0", 42),
    ("E7", "freq_only", 42),
}

CLIP_WEIGHTS_FILENAME = "vit_l14_openai_visual_fp32.safetensors"
_LOCAL_CLIP_CACHE: dict = {}

REQUIRED_IN_FULL = {
    "torch": "torch",
    "torchvision": "torchvision",
    "timm": "timm",
    "cv2": "cv2",
    "albumentations": "albumentations",
    "sklearn": "sklearn",
    "joblib": "joblib",
    "huggingface_hub": "huggingface_hub",
    "safetensors": "safetensors",
    "open_clip": "open_clip",
}


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def setup_vendor_and_validate(art: Path) -> None:
    """Use bundled pure-Python/Linux-wheel vendor packages; never pip install."""
    vendor = art / "vendor"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    missing = [mod for mod in REQUIRED_IN_FULL if importlib.util.find_spec(mod) is None]
    if missing:
        raise RuntimeError(
            f"Missing dependencies even after adding artifact vendor dir {vendor}: {missing}. "
            "This kernel is offline and does not run pip install."
        )
    log(f"Dependency check OK (vendor={'loaded from ' + str(vendor) if vendor.is_dir() else 'not needed'})")


def discover_artifacts() -> Path:
    """Locate and unpack the attached artifacts zip (or use unpacked dir)."""
    target = WORK / "artifacts"
    if (target / "metadata.csv").is_file():
        return target
    candidates = sorted(Path("/kaggle/input").glob("*/artifacts.zip"))
    if not candidates:
        candidates = sorted(Path("/kaggle/input").glob("**/artifacts.zip"))
    if candidates:
        zpath = candidates[0]
        log(f"Unpacking artifacts {zpath} -> {target}")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(target)
        # Support zip containing a top-level artifacts/ folder.
        if not (target / "metadata.csv").is_file() and (target / "artifacts" / "metadata.csv").is_file():
            return target / "artifacts"
        if (target / "metadata.csv").is_file():
            return target
    for d in sorted(Path("/kaggle/input").glob("*")):
        if (d / "metadata.csv").is_file():
            return d
    raise FileNotFoundError("Could not locate artifacts.zip / metadata.csv under /kaggle/input")


def parse_ckpt_name(path: Path) -> tuple[str, str, int]:
    stem = path.stem
    m = re.match(r"^(E3_LOGO_(?:inpainting|insight|text2img))_(.+)_(\d+)$", stem)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    m = re.match(r"^(E\d+)_(.+)_(\d+)$", stem)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    raise ValueError(f"Cannot parse checkpoint name: {path.name}")


def classify_logits(saved_logits) -> dict:
    import numpy as np
    import torch

    t32 = torch.from_numpy(np.asarray(saved_logits, dtype=np.float64).astype(np.float32))
    fp16_exact = bool(torch.equal(t32.to(torch.float16).to(torch.float32), t32))
    bf16_exact = bool(torch.equal(t32.to(torch.bfloat16).to(torch.float32), t32))
    return {"fp16_exact": fp16_exact, "bf16_exact": bf16_exact}


def precision_for_model(model: str, kinds: dict) -> str:
    # CLIP linear probes are sklearn classifiers on cached CLIP embeddings; their
    # saved float64 logits are not AMP-quantized. Their matching precision is the
    # CLIP encoder autocast dtype (bfloat16 default; float16 tested on failure).
    if model == "clip_vit_l14":
        return "clip_encoder_bfloat16"
    if kinds["bf16_exact"]:
        return "bfloat16"
    if kinds["fp16_exact"]:
        return "float16"
    return "bfloat16"


def torch_dtype(precision: str):
    import torch

    if precision == "float16" or precision == "clip_encoder_float16":
        return torch.float16
    return torch.bfloat16


def model_prediction_relpath(exp: str, model: str, seed: int = 42) -> str:
    return f"{exp}_{model}_{seed}.npz"


def save_npz_atomic(path: Path, **arrays) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def select_sample_source_ids(master, n_ids: int) -> list[str]:
    import numpy as np

    test_ids = sorted(master.loc[master["split"] == "test", "source_id"].astype(str).unique())
    rng = np.random.default_rng(SEED)
    chosen = np.sort(rng.choice(test_ids, size=n_ids, replace=False))
    return [str(x) for x in chosen]


def load_prebuilt_sample(art: Path, chosen_ids: list[str], meta_filename: str, png_root: Path):
    """Load deterministic prebuilt Set A metadata and map paths into artifact PNGs."""
    import pandas as pd

    meta_path = art / meta_filename
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing prebuilt Set A metadata: {meta_path}")
    sample = pd.read_csv(
        meta_path, dtype={"source_id": str, "rel_png_path": str, "rel_path": str}
    )
    sample["source_id"] = sample["source_id"].astype(str)
    expected = set(map(str, chosen_ids))
    got = set(sample["source_id"].unique())
    if got != expected:
        raise ValueError(
            f"{meta_filename} source_ids mismatch vs deterministic seed-42 selection: "
            f"missing={len(expected - got)} extra={len(got - expected)}"
        )
    per_id = sample.groupby("source_id").size()
    if not (per_id == 4).all():
        raise ValueError(
            f"{meta_filename} source_ids do not all have 4 rows: {per_id.value_counts().to_dict()}"
        )
    sample = sample.sort_index().reset_index(drop=True)
    # Override any stale local absolute path columns with the artifact mount path.
    sample["path"] = sample["rel_png_path"].astype(str).map(lambda r: str(png_root / r))
    sample["raw_path"] = sample["rel_path"].astype(str).map(lambda r: str(WORK / "dff_raw" / r))
    missing_png = [p for p in sample["path"].astype(str) if not Path(p).is_file()]
    if missing_png:
        raise FileNotFoundError(
            f"{meta_filename} missing {len(missing_png)} PNGs under {png_root}, e.g. {missing_png[:3]}"
        )
    return sample


def preprocess_summary_from_df(sample) -> dict:
    import pandas as pd

    def is_true(series) -> "pd.Series":
        return series.astype(str).str.lower().isin(("true", "1"))

    fallback = is_true(sample["crop_fallback"]).to_numpy()
    per_class = {}
    for gen, sub in sample.groupby(sample["generator"].astype(str)):
        m = is_true(sub["crop_fallback"]).to_numpy()
        per_class[str(gen)] = {
            "total": int(len(sub)),
            "face_detected": int((~m).sum()),
            "fallback_centered_square": int(m.sum()),
            "fallback_rate": round(float(m.mean()) if len(m) else 0.0, 6),
        }
    return {
        "total_images": int(len(sample)),
        "overall_fallback_rate": round(float(fallback.mean()) if len(fallback) else 0.0, 6),
        "per_class_fallback": per_class,
        "png_files_expected": int(len(sample)),
        "png_files_present": int(len(sample)),
        "png_missing_count": 0,
    }


def load_local_clip_model(weights_path: Path, device):
    """Create OpenCLIP ViT-L-14 with OpenAI QuickGELU/preprocess + local visual weights."""
    key = (str(weights_path), str(device))
    if key in _LOCAL_CLIP_CACHE:
        return _LOCAL_CLIP_CACHE[key]
    import open_clip
    from safetensors.torch import load_file

    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing bundled OpenCLIP visual weights: {weights_path}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14",
        pretrained=None,
        force_quick_gelu=True,
        pretrained_text=False,
    )
    state = load_file(str(weights_path))
    visual_state = {
        k[len("visual."):]: v for k, v in state.items() if k.startswith("visual.")
    }
    if not visual_state:
        raise RuntimeError(f"No visual.* keys found in local CLIP weights {weights_path}")
    incompatible = model.visual.load_state_dict(visual_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"CLIP visual state dict mismatch: {incompatible}")
    model = model.to(device).eval()
    log(
        f"Loaded local OpenCLIP ViT-L-14 OpenAI visual weights: {weights_path} "
        f"({len(visual_state)} tensors, force_quick_gelu=True, pretrained_text=False)"
    )
    _LOCAL_CLIP_CACHE[key] = (model, preprocess)
    return model, preprocess


def build_alignment(master, quick_sample, full_sample):
    """Build reference test datasets and function aligning each model's rows."""
    import numpy as np

    from scripts.run_e5_e7 import build_stratified_50k_subset
    from src.data.logo import build_logo_fold_splits

    master["source_id"] = master["source_id"].astype(str)
    master_test = master[master["split"] == "test"].reset_index(drop=True)
    logo_refs = {}
    for gen in ("inpainting", "insight", "text2img"):
        _tr, _va, te = build_logo_fold_splits(master, gen)
        te = te.reset_index(drop=True)
        te["source_id"] = te["source_id"].astype(str)
        logo_refs[gen] = te
    e7_ref = build_stratified_50k_subset(master, seed=SEED)
    e7_ref_test = e7_ref[e7_ref["split"] == "test"].reset_index(drop=True)
    e7_ref_test["source_id"] = e7_ref_test["source_id"].astype(str)

    def align(sample, exp: str):
        sample = sample.copy()
        sample["source_id"] = sample["source_id"].astype(str)
        if exp.startswith("E3_LOGO_"):
            gen = exp.replace("E3_LOGO_", "")
            ref = logo_refs[gen]
            eval_df = sample[sample["generator"].isin(["wiki", gen])].copy()
            ref_sub = ref[ref["source_id"].isin(set(eval_df["source_id"]))]
            subset_name = f"held_out_{gen}_plus_reals"
        elif exp == "E7":
            ref = e7_ref_test
            eval_df = sample[sample["source_id"].isin(set(ref["source_id"]))].copy()
            ref_sub = ref[ref["source_id"].isin(set(eval_df["source_id"]))]
            subset_name = "e7_50k_test_overlap"
        else:
            ref = master_test
            eval_df = sample.copy()
            ref_sub = ref[ref["source_id"].isin(set(eval_df["source_id"]))]
            subset_name = "all_test"
        ref_keys = list(zip(ref_sub["source_id"], ref_sub["generator"].astype(str)))
        eval_keys = list(zip(eval_df["source_id"], eval_df["generator"].astype(str)))
        if ref_keys != eval_keys:
            key_to_pos = {
                (str(r.source_id), str(r.generator)): i
                for i, r in eval_df.reset_index(drop=True).iterrows()
            }
            if set(key_to_pos) != set(ref_keys):
                raise ValueError(f"Alignment key set mismatch for {exp}: ref={len(ref_keys)} eval={len(eval_keys)}")
            order = [key_to_pos[k] for k in ref_keys]
            eval_df = eval_df.reset_index(drop=True).iloc[order].reset_index(drop=True)
        else:
            eval_df = eval_df.reset_index(drop=True)
        ref_pos_index = {
            (str(sid), str(gen)): i
            for i, (sid, gen) in enumerate(zip(ref["source_id"], ref["generator"].astype(str)))
        }
        ref_positions = np.array(
            [
                ref_pos_index[(str(r.source_id), str(r.generator))]
                for r in eval_df.itertuples(index=False)
            ],
            dtype=np.int64,
        )
        return eval_df, subset_name, ref_positions

    return align


def load_saved_preds(preds_dir: Path):
    import numpy as np

    cache = {}

    def get(exp: str, model: str, seed: int):
        key = (exp, model, seed)
        if key not in cache:
            path = preds_dir / model_prediction_relpath(exp, model, seed)
            if not path.is_file():
                raise FileNotFoundError(f"Missing saved npz: {path}")
            z = np.load(path, allow_pickle=True)
            cache[key] = {
                "probs": np.asarray(z["probs"], dtype=np.float64),
                "logits": np.asarray(z["logits"], dtype=np.float64),
                "labels": np.asarray(z["labels"], dtype=np.int64),
                "generators": np.asarray(z["generators"]).astype(str),
                "path": str(path),
            }
        return cache[key]

    return get


def get_aligned_saved(exp, model, seed, sample, align_fn, get_saved):
    import numpy as np

    saved = get_saved(exp, model, seed)
    # Reference full rows for this experiment (master_test / logo fold test / e7 test).
    eval_df, subset_name, ref_positions = align_fn(sample, exp)
    # align_fn's ref_positions indexes into the experiment reference rows; map
    # directly using saved npz labels/generators verified against reference.
    saved_labels = saved["labels"]
    saved_gens = saved["generators"]
    # Verify row counts match the reference of this experiment (all saved rows)
    if exp.startswith("E3_LOGO_"):
        expected_n = 9000
    elif exp == "E7":
        expected_n = 7500
    else:
        expected_n = 18000
    if len(saved_labels) != expected_n:
        raise ValueError(f"Saved npz row count {len(saved_labels)} != expected {expected_n} for {exp}/{model}/{seed}")
    idx = ref_positions
    if not np.array_equal(saved_labels[idx], eval_df["label"].to_numpy(dtype=np.int64)):
        raise ValueError(f"Aligned labels mismatch for {exp}/{model}/{seed}")
    if not np.array_equal(saved_gens[idx], eval_df["generator"].astype(str).to_numpy()):
        raise ValueError(f"Aligned generators mismatch for {exp}/{model}/{seed}")
    saved_probs_sub = saved["probs"][idx]
    logits_sub = saved["logits"][idx]
    return eval_df, subset_name, saved_probs_sub, logits_sub


def infer_cnn(ckpt_path: Path, eval_df, precision: str):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from src.data.datasets import DeepfakeImageDataset
    from src.train.engine import _forward_batch, build_model_and_mode

    dev = torch.device("cuda")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, mode = build_model_and_mode(
        arch=str(ckpt["arch"]),
        pretrained=False,
        image_size=224,
        use_aux=bool(ckpt.get("use_aux", True)),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(dev).eval()
    ds = DeepfakeImageDataset(eval_df, mode=mode)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    amp_dtype = torch_dtype(precision)
    all_logits = []
    with torch.inference_mode():
        for batch in tqdm(loader, total=len(loader), desc=f"CNN {ckpt_path.stem} {precision}", leave=False):
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                out = _forward_batch(model, batch, mode, dev)
                logits = out["main"].squeeze(-1)
            all_logits.append(logits.float().cpu().numpy())
    return np.concatenate(all_logits, axis=0)


def extract_clip_embeddings(eval_df, precision: str, cache_path: Path, clip_weights_path: Path):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from src.data.datasets import DeepfakeImageDataset

    if cache_path.is_file():
        z = np.load(cache_path, allow_pickle=True)
        if np.array_equal(z["row_keys"].astype(str), eval_df_keys(eval_df)) and str(z["precision"].item()) == precision:
            log(f"Reusing CLIP embeddings cache {cache_path.name}")
            return np.asarray(z["embeddings"], dtype=np.float32)

    dev = torch.device("cuda")
    model, preprocess = load_local_clip_model(clip_weights_path, dev)
    ds = DeepfakeImageDataset(eval_df, mode="clip", transform=None, clip_preprocess=preprocess)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    amp_dtype = torch_dtype(precision)
    all_embs = []
    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), desc=f"CLIP emb {precision}", leave=False):
            imgs = batch["clip"].to(dev, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                feats = model.encode_image(imgs)
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            all_embs.append(feats.cpu().numpy().astype(np.float32))
    embs = np.concatenate(all_embs, axis=0)
    save_npz_atomic(
        cache_path,
        embeddings=embs,
        row_keys=eval_df_keys(eval_df),
        labels=eval_df["label"].to_numpy(dtype=np.int64),
        generators=eval_df["generator"].astype(str).to_numpy(),
        precision=np.asarray(precision),
    )
    return embs


def eval_df_keys(df):
    import numpy as np

    return np.asarray(
        [f"{s}|{g}" for s, g in zip(df["source_id"].astype(str), df["generator"].astype(str))],
        dtype=str,
    )


def infer_hybrid(ckpt_path: Path, eval_df, embs_for_eval, precision: str):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from scripts.run_e9 import E9Dataset
    from src.models.spectrum_gated_hybrid import SpectrumGatedCLIPDCTHybrid

    dev = torch.device("cuda")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SpectrumGatedCLIPDCTHybrid(variant=str(ckpt["variant"]), image_size=224)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(dev).eval()
    ds = E9Dataset(eval_df, cached_clip_embs=embs_for_eval, clip_preprocess=None, transform=None)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    amp_dtype = torch_dtype(precision)
    all_logits = []
    with torch.inference_mode():
        for batch in tqdm(loader, total=len(loader), desc=f"Hybrid {ckpt_path.stem} {precision}", leave=False):
            rgb01 = batch["rgb01"].to(dev, non_blocking=True)
            clip_emb = batch["clip_emb"].to(dev, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                out = model(clip_emb, rgb01)
                logits = out["main"].squeeze(-1)
            all_logits.append(logits.float().cpu().numpy())
    return np.concatenate(all_logits, axis=0)


def infer_clip_probe(ckpt_path: Path, embs_for_eval: np.ndarray):
    import joblib

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        obj = joblib.load(ckpt_path)
        clf = obj["clf"] if isinstance(obj, dict) else obj
        probs = np.asarray(clf.predict_proba(embs_for_eval)[:, 1], dtype=np.float64)
        logits = np.asarray(clf.decision_function(embs_for_eval), dtype=np.float64)
    warn = [str(w.message) for w in caught if "InconsistentVersionWarning" in str(w.message)]
    return logits, probs, warn


def probs_from_logits(logits):
    import numpy as np

    lg = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(lg, -60.0, 60.0)))


def get_lib_versions() -> dict:
    import cv2
    import numpy
    import PIL
    import sklearn
    import timm
    import torch

    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "timm": timm.__version__,
        "cv2": cv2.__version__,
        "sklearn": sklearn.__version__,
        "numpy": numpy.__version__,
        "PIL": PIL.__version__,
    }
    try:
        import albumentations

        versions["albumentations"] = albumentations.__version__
    except Exception:
        pass
    try:
        import open_clip

        versions["open_clip"] = getattr(open_clip, "__version__", "unknown")
    except Exception:
        pass
    try:
        import torchvision

        versions["torchvision"] = torchvision.__version__
    except Exception:
        pass
    try:
        import safetensors

        versions["safetensors"] = safetensors.__version__
    except Exception:
        pass
    return versions


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.perf_counter()
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import roc_auc_score

    log("KAGGLE GATE RUN: START")
    log(
        "OFFLINE DATA MODE: consumes prebuilt Set A PNGs/metadata and bundled OpenCLIP "
        "weights + vendor packages from the artifact dataset; no DFF raw download, no "
        "pip install. PNGs were rebuilt locally from pinned OpenRL/DeepFakeFace "
        f"rev={DFF_REVISION[:12]} with src/data/preprocess.py."
    )
    log(
        "PRECISION POLICY CHANGE: matching autocast precision replaces the earlier "
        "fp32 instruction: bfloat16 if saved logits are bfloat16-exact, float16 if "
        "saved logits are float16-only; passing models reuse that precision on every "
        "set (A, B, D, S, J, C). Gate threshold stays mean abs prob diff < 0.01."
    )
    log(
        f"Torch/CUDA preflight: torch={torch.__version__} built_cuda={torch.version.cuda} "
        f"cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} "
        f"NVIDIA_VISIBLE_DEVICES={os.environ.get('NVIDIA_VISIBLE_DEVICES')!r}"
    )
    try:
        smi = subprocess.run(
            ["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30
        )
        log(f"nvidia-smi -L rc={smi.returncode} stdout={smi.stdout.strip()!r} stderr={smi.stderr.strip()!r}")
    except Exception as exc:
        log(f"nvidia-smi -L failed: {type(exc).__name__}: {exc}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this Kaggle T4 batch run")
    log(
        f"Device: {torch.cuda.get_device_name(0)} capability={torch.cuda.get_device_capability(0)} "
        f"count={torch.cuda.device_count()}"
    )
    art = discover_artifacts()
    log(f"Artifacts dir: {art}")
    setup_vendor_and_validate(art)
    versions = get_lib_versions()
    log(f"Kaggle library versions: {json.dumps(versions, sort_keys=True)}")
    try:
        bf16_supported = bool(torch.cuda.is_bf16_supported())
    except Exception as exc:
        bf16_supported = f"error:{type(exc).__name__}:{exc}"
    log(f"CUDA bfloat16 autocast support (incl. PyTorch emulation): {bf16_supported}")

    code_root = art / "code" if (art / "code").is_dir() else art
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))

    master_path = art / "metadata.csv"
    ckpt_dir = art / "checkpoints"
    preds_dir = art / "preds"
    old_quick_csv = art / "results_v3" / "gate.csv"
    local_versions_path = art / "local_versions.json"
    quick_hash_manifest = art / "quick_png_sha256.csv"
    local_quick_prep = art / "results_v3" / "step4_setA_preprocess.json"
    local_full_prep = art / "results_v3" / "step4_setA_full_preprocess.json"
    clip_weights_path = art / "clip_weights" / CLIP_WEIGHTS_FILENAME
    if not clip_weights_path.is_file():
        raise FileNotFoundError(f"Missing bundled CLIP weights: {clip_weights_path}")
    log(
        f"Prebuilt Set A assets: png_dir={art / 'pngs'} clip_weights={clip_weights_path} "
        f"bytes={clip_weights_path.stat().st_size}"
    )

    master = pd.read_csv(master_path, dtype={"source_id": str})
    master["source_id"] = master["source_id"].astype(str)
    log(f"Master metadata rows={len(master)} test_source_ids={master.loc[master['split']=='test','source_id'].nunique()}")

    # Enumerate checkpoints/models/seeds.
    model_specs = []
    for ckpt in sorted(ckpt_dir.iterdir()):
        if ckpt.suffix not in (".pt", ".joblib"):
            continue
        exp, model, seed = parse_ckpt_name(ckpt)
        model_specs.append({"exp": exp, "model": model, "seed": seed, "ckpt": ckpt})
    log(f"Available checkpoints={len(model_specs)}")
    get_saved = load_saved_preds(preds_dir)
    for s in model_specs:
        saved = get_saved(s["exp"], s["model"], s["seed"])
        kinds = classify_logits(saved["logits"])
        s.update(kinds)
        s["precision"] = precision_for_model(s["model"], kinds)
        s["is_clip_probe"] = s["model"] == "clip_vit_l14"
    log(
        "Precision map from saved logits: "
        + json.dumps(
            {f"{s['exp']}/{s['model']}/s{s['seed']}": {
                "bf16_exact": s["bf16_exact"], "fp16_exact": s["fp16_exact"], "precision": s["precision"]
            } for s in model_specs},
            sort_keys=True,
        )
    )

    # Prebuilt offline Set A samples (Quick 750 source_ids + Full 1500 source_ids).
    png_root = art / "pngs"
    quick_ids = select_sample_source_ids(master, QUICK_SOURCE_IDS)
    full_ids = select_sample_source_ids(master, FULL_SOURCE_IDS)
    quick_final = load_prebuilt_sample(art, quick_ids, "setA_quick_metadata.csv", png_root)
    full_final = load_prebuilt_sample(art, full_ids, "setA_full_metadata.csv", png_root)
    quick_summary = preprocess_summary_from_df(quick_final)
    full_summary = preprocess_summary_from_df(full_final)
    log(
        f"Samples (prebuilt offline PNGs): Quick ids={len(quick_ids)} rows={len(quick_final)}; "
        f"Full ids={len(full_ids)} rows={len(full_final)}"
    )
    log(f"Quick Set A preprocess summary: {json.dumps(quick_summary, sort_keys=True)}")
    log(f"Full Set A preprocess summary: {json.dumps(full_summary, sort_keys=True)}")

    # Quick rebuilt PNG hash diagnostic vs local rebuilt PNGs.
    png_diag = {"manifest_present": quick_hash_manifest.is_file()}
    if quick_hash_manifest.is_file():
        manifest = pd.read_csv(quick_hash_manifest)
        manifest["sha256"] = manifest["sha256"].astype(str)
        manifest["rel_png_path"] = manifest["rel_png_path"].astype(str)
        local_map = dict(zip(manifest["rel_png_path"], manifest["sha256"]))
        matches = 0
        compared = 0
        for r in quick_final.itertuples(index=False):
            rel_png = str(r.rel_png_path)
            if rel_png in local_map:
                compared += 1
                p = png_root / rel_png
                if p.is_file() and sha256_file(p) == local_map[rel_png]:
                    matches += 1
        png_diag.update({"compared": compared, "byte_identical": matches, "manifest_rows": len(manifest)})
        log(f"Quick PNG hash comparison vs local rebuild: {json.dumps(png_diag, sort_keys=True)}")
    local_versions = {}
    if local_versions_path.is_file():
        local_versions = json.loads(local_versions_path.read_text(encoding="utf-8"))
    version_compare = {
        k: {"local": local_versions.get(k), "kaggle": versions.get(k)}
        for k in sorted(set(local_versions) & set(versions))
        if local_versions.get(k) != versions.get(k)
    }
    version_compare["local_only"] = {
        k: v for k, v in local_versions.items() if k not in versions
    }
    log(f"Library version differences (local vs Kaggle): {json.dumps(version_compare, sort_keys=True)}")
    local_quick_fb = None
    if local_quick_prep.is_file():
        local_quick_fb = json.loads(local_quick_prep.read_text(encoding="utf-8")).get("overall_fallback_rate")
    local_full_fb = None
    if local_full_prep.is_file():
        local_full_prep_data = json.loads(local_full_prep.read_text(encoding="utf-8"))
        local_full_fb = local_full_prep_data.get("overall_fallback_rate")
        log(f"Local prebuilt Full Set A preprocess summary: {json.dumps(local_full_prep_data, sort_keys=True)}")

    align_fn = build_alignment(master, quick_final, full_final)

    # Predictions cache dirs and resume support.
    pred_dirs = {"quick": WORK / "preds_setA_quick", "full": WORK / "preds_setA_full"}
    for d in pred_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    def load_cached(phase: str, exp: str, model: str, seed: int, eval_df, precision: str, ckpt_rel: str):
        p = pred_dirs[phase] / f"{exp}_{model}_{seed}_setA.npz"
        if not p.is_file():
            return None
        try:
            with np.load(p, allow_pickle=True) as z:
                same = (
                    "probs" in z.files
                    and np.array_equal(z["row_keys"].astype(str), eval_df_keys(eval_df))
                    and np.array_equal(z["labels"].astype(np.int64), eval_df["label"].to_numpy(dtype=np.int64))
                    and np.array_equal(z["generators"].astype(str), eval_df["generator"].astype(str).to_numpy())
                    and str(z["precision"].item()) == precision
                    and str(z["checkpoint"].item()) == ckpt_rel
                )
                if same:
                    return {
                        "probs": np.asarray(z["probs"], dtype=np.float64),
                        "logits": np.asarray(z["logits"], dtype=np.float64),
                        "labels": np.asarray(z["labels"], dtype=np.int64),
                        "generators": np.asarray(z["generators"]).astype(str),
                    }
        except Exception:
            return None
        return None

    def save_model_preds(phase: str, exp: str, model: str, seed: int, eval_df, probs, logits, precision: str, ckpt_rel: str):
        p = pred_dirs[phase] / f"{exp}_{model}_{seed}_setA.npz"
        save_npz_atomic(
            p,
            probs=np.asarray(probs, dtype=np.float64),
            logits=np.asarray(logits, dtype=np.float64),
            labels=eval_df["label"].to_numpy(dtype=np.int64),
            generators=eval_df["generator"].astype(str).to_numpy(),
            row_keys=eval_df_keys(eval_df),
            source_id=eval_df["source_id"].astype(str).to_numpy(),
            checkpoint=np.asarray(ckpt_rel),
            experiment=np.asarray(exp),
            model=np.asarray(model),
            seed=np.int64(seed),
            precision=np.asarray(precision),
        )

    # CLIP embeddings caches (computed lazily for Full phase).
    emb_cache = {}
    def get_full_embeddings(enc_precision: str):
        if enc_precision not in emb_cache:
            emb_cache[enc_precision] = extract_clip_embeddings(
                full_final,
                enc_precision,
                WORK / f"clip_embeddings_full_{enc_precision}.npz",
                clip_weights_path,
            )
        full_embs = emb_cache[enc_precision]
        key_to_idx = {
            k: i
            for i, k in enumerate(
                f"{s}|{g}" for s, g in zip(full_final["source_id"].astype(str), full_final["generator"].astype(str))
            )
        }
        def slice_embs(eval_df):
            keys = [f"{s}|{g}" for s, g in zip(eval_df["source_id"].astype(str), eval_df["generator"].astype(str))]
            return full_embs[[key_to_idx[k] for k in keys]]
        return slice_embs

    def run_one(phase: str, spec: dict, sample, use_emb_precision: str | None = None):
        exp, model, seed = spec["exp"], spec["model"], spec["seed"]
        ckpt_rel = str(Path("checkpoints") / spec["ckpt"].name)
        eval_df, subset_name, saved_probs, saved_logits = get_aligned_saved(
            exp, model, seed, sample, align_fn, get_saved
        )
        precision = spec["precision"]
        is_clip_probe = spec["is_clip_probe"]
        is_hybrid = spec["ckpt"].suffix == ".pt" and (spec["ckpt"].stem.split("_")[0] == "E9" or "_e9_" in spec["ckpt"].stem)
        eff_precision = precision
        if is_clip_probe:
            enc_precision = use_emb_precision or "bfloat16"
            eff_precision = f"clip_encoder_{enc_precision}"
        elif is_hybrid:
            enc_precision = use_emb_precision or "bfloat16"
            eff_precision = f"{precision}+clip_encoder_{enc_precision}"

        cached = load_cached(phase, exp, model, seed, eval_df, eff_precision, ckpt_rel)
        ti0 = time.perf_counter()
        if cached is not None:
            probs = cached["probs"]
            logits = cached["logits"]
            reused = True
        else:
            reused = False
            if is_clip_probe:
                if use_emb_precision is None and phase == "full":
                    pass
                if phase == "full":
                    slice_embs = get_full_embeddings(use_emb_precision or "bfloat16")
                    embs_for = slice_embs(eval_df)
                else:
                    raise RuntimeError("Quick phase does not include CLIP probes")
                logits, probs, _warn = infer_clip_probe(spec["ckpt"], embs_for)
            elif is_hybrid:
                if phase != "full":
                    raise RuntimeError("Quick phase does not include hybrid models")
                slice_embs = get_full_embeddings(use_emb_precision or "bfloat16")
                embs_for = slice_embs(eval_df)
                logits = infer_hybrid(spec["ckpt"], eval_df, embs_for, precision)
                probs = probs_from_logits(logits)
            else:
                logits = infer_cnn(spec["ckpt"], eval_df, precision)
                probs = probs_from_logits(logits)
            save_model_preds(phase, exp, model, seed, eval_df, probs, logits, eff_precision, ckpt_rel)
        inf_dt = 0.0 if reused else time.perf_counter() - ti0
        diff = np.abs(probs - saved_probs)
        mean_diff = float(diff.mean())
        max_diff = float(diff.max())
        frac_gt = float((diff > GATE_THRESHOLD).mean())
        labels = eval_df["label"].to_numpy(dtype=np.int64)
        orig_auc = float(roc_auc_score(labels, saved_probs)) if len(np.unique(labels)) > 1 else float("nan")
        new_auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else float("nan")
        return {
            "experiment": exp,
            "model": model,
            "seed": seed,
            "checkpoint": ckpt_rel,
            "subset": subset_name,
            "n_rows": int(len(eval_df)),
            "n_source_ids": int(eval_df["source_id"].astype(str).nunique()),
            "precision": eff_precision,
            "mean_abs_prob_diff": mean_diff,
            "max_abs_prob_diff": max_diff,
            "frac_rows_gt_0.01": frac_gt,
            "gate_threshold": GATE_THRESHOLD,
            "gate_pass": bool(mean_diff < GATE_THRESHOLD),
            "original_auc": orig_auc,
            "new_auc": new_auc,
            "auc_abs_diff": abs(new_auc - orig_auc),
            "inference_seconds": round(inf_dt, 2),
            "reused_completed_preds": reused,
            "new_preds_file": str(pred_dirs[phase] / f"{exp}_{model}_{seed}_setA.npz"),
        }

    # ---------------- Phase 1: Quick gate fix (all 15 audited Quick models) ----------------
    old_quick = pd.read_csv(old_quick_csv)
    old_map = {
        (str(r.experiment), str(r.model), int(r.seed)): {
            "old_mean_abs_prob_diff": float(r.mean_abs_prob_diff),
            "old_max_abs_prob_diff": float(r.max_abs_prob_diff),
            "old_gate_pass": bool(r.gate_pass),
            "old_subset": str(r.subset),
            "old_n_rows": int(r.n_rows),
        }
        for r in old_quick.itertuples()
    }
    quick_audited = pd.read_csv(art / "results_v3" / "audited_models_quick.csv")
    quick_specs = []
    for r in quick_audited.itertuples():
        exp, model, seed = str(r.experiment), str(r.model), int(r.seed)
        spec = next(s for s in model_specs if s["exp"] == exp and s["model"] == model and s["seed"] == seed)
        quick_specs.append(spec)
    log(f"Phase 1 Quick gate fix: running {len(quick_specs)} audited models with matching precision")
    quick_rows = []
    for i, spec in enumerate(quick_specs, 1):
        exp, model, seed = spec["exp"], spec["model"], spec["seed"]
        label = f"{exp}/{model}/s{seed}"
        try:
            row = run_one("quick", spec, quick_final)
        except Exception as exc:
            log(f"QUICK ERROR {label}: {type(exc).__name__}: {exc}")
            raise
        old = old_map.get((exp, model, seed), {})
        row.update(old)
        row["was_old_failed"] = (exp, model, seed) in QUICK_FAILED
        quick_rows.append(row)
        status = "PASS" if row["gate_pass"] else "FAIL"
        flag = " [OLD-FAILED]" if row["was_old_failed"] else ""
        log(
            f"QUICK [{i}/{len(quick_specs)}] {label}{flag} {status} precision={row['precision']} "
            f"rows={row['n_rows']} old_mean_diff={old.get('old_mean_abs_prob_diff')} "
            f"new_mean_diff={row['mean_abs_prob_diff']:.8g} max_diff={row['max_abs_prob_diff']:.8g} "
            f"inf_s={row['inference_seconds']}"
        )
    quick_df = pd.DataFrame(quick_rows)
    quick_csv_out = RESULTS / "gate_quick_matching_precision.csv"
    quick_df.to_csv(quick_csv_out, index=False)
    log(f"Saved Quick matching-precision gate: {quick_csv_out.name}")

    # ---------------- Phase 2: Full gate (all 36 checkpoints) ----------------
    log(f"Phase 2 Full gate: {len(model_specs)} checkpoints on Full Set A ({FULL_SOURCE_IDS} source_ids, seed {SEED})")
    full_rows = {"bfloat16_encoder": []}
    for i, spec in enumerate(model_specs, 1):
        exp, model, seed = spec["exp"], spec["model"], spec["seed"]
        label = f"{exp}/{model}/s{seed}"
        is_clip_dep = spec["is_clip_probe"] or (
            spec["ckpt"].suffix == ".pt" and (spec["ckpt"].stem.split("_")[0] == "E9" or "_e9_" in spec["ckpt"].stem)
        )
        enc = "bfloat16" if is_clip_dep else None
        try:
            row = run_one("full", spec, full_final, use_emb_precision=enc)
        except Exception as exc:
            log(f"FULL ERROR {label}: {type(exc).__name__}: {exc}")
            raise
        full_rows["bfloat16_encoder"].append(row)
        status = "PASS" if row["gate_pass"] else "FAIL"
        log(
            f"FULL [{i}/{len(model_specs)}] {label} {status} precision={row['precision']} "
            f"subset={row['subset']} rows={row['n_rows']} mean_diff={row['mean_abs_prob_diff']:.8g} "
            f"max_diff={row['max_abs_prob_diff']:.8g} orig_auc={row['original_auc']:.6f} "
            f"new_auc={row['new_auc']:.6f} inf_s={row['inference_seconds']}"
        )

    # If any CLIP-dependent model failed with bfloat16 embeddings, test float16
    # CLIP encoder embeddings as fallback and record both attempts.
    fallback_rows = []
    failed_bf16 = [
        r for r in full_rows["bfloat16_encoder"]
        if (not r["gate_pass"]) and (spec_precision_is_clip(r, model_specs))
    ]
    if failed_bf16:
        log(f"CLIP-dependent failures under bfloat16 embeddings={len(failed_bf16)}; testing float16 encoder")
        for r in failed_bf16:
            spec = next(s for s in model_specs if s["exp"] == r["experiment"] and s["model"] == r["model"] and s["seed"] == r["seed"])
            row = run_one("full", spec, full_final, use_emb_precision="float16")
            row["fallback_from_precision"] = r["precision"]
            row["fallback_from_mean_abs_prob_diff"] = r["mean_abs_prob_diff"]
            fallback_rows.append(row)
            log(
                f"FULL FALLBACK (float16 CLIP encoder) {r['experiment']}/{r['model']}/s{r['seed']} "
                f"{'PASS' if row['gate_pass'] else 'FAIL'} precision={row['precision']} "
                f"mean_diff={row['mean_abs_prob_diff']:.8g} max_diff={row['max_abs_prob_diff']:.8g}"
            )

    # Merge: primary result bf16, replaced by fallback result only if fallback passes.
    fallback_by_key = {(r["experiment"], r["model"], r["seed"]): r for r in fallback_rows}
    merged_rows = []
    for r in full_rows["bfloat16_encoder"]:
        key = (r["experiment"], r["model"], r["seed"])
        if key in fallback_by_key and fallback_by_key[key]["gate_pass"] and not r["gate_pass"]:
            merged_rows.append(fallback_by_key[key])
        else:
            if key in fallback_by_key:
                r = dict(r)
                r["alt_precision_float16_clip_encoder_mean_abs_prob_diff"] = fallback_by_key[key]["mean_abs_prob_diff"]
                r["alt_precision_float16_clip_encoder_gate_pass"] = fallback_by_key[key]["gate_pass"]
            merged_rows.append(r)
    full_df = pd.DataFrame(merged_rows)
    full_df.to_csv(RESULTS / "gate_full.csv", index=False)
    if fallback_rows:
        pd.DataFrame(fallback_rows).to_csv(RESULTS / "gate_full_clip_encoder_float16_fallback.csv", index=False)

    log(
        f"FULL DONE evaluated={len(full_df)} passed={int(full_df['gate_pass'].sum())} "
        f"failed={int((~full_df['gate_pass']).sum())} "
        f"max_mean_abs_diff={float(full_df['mean_abs_prob_diff'].max()):.8g}"
    )

    # ---------------- Matched precision map for Step 5 (all sets A,B,D,S,J,C) ----------------
    precision_map = []
    for r in full_df.itertuples(index=False):
        key = (str(r.experiment), str(r.model), int(r.seed))
        spec = next(s for s in model_specs if (s["exp"], s["model"], s["seed"]) == key)
        precision_map.append(
            {
                "experiment": str(r.experiment),
                "model": str(r.model),
                "seed": int(r.seed),
                "checkpoint": str(r.checkpoint),
                "saved_logits_fp16_exact": bool(spec["fp16_exact"]),
                "saved_logits_bf16_exact": bool(spec["bf16_exact"]),
                "matching_precision": str(r.precision),
                "gate_full_pass": bool(r.gate_pass),
                "gate_full_mean_abs_prob_diff": float(r.mean_abs_prob_diff),
                "included_for_step5_all_sets_A_B_D_S_J_C": bool(r.gate_pass),
            }
        )
    (RESULTS / "matched_precision_per_model.json").write_text(
        json.dumps(precision_map, indent=2), encoding="utf-8"
    )

    # ---------------- Failure diagnostics + summary ----------------
    failed_full = full_df[~full_df["gate_pass"]].to_dict(orient="records")
    failed_quick = quick_df[~quick_df["gate_pass"]].to_dict(orient="records")
    diagnostics = {
        "data_mode": (
            "offline prebuilt Set A PNGs/metadata in artifact dataset; built locally from "
            f"pinned OpenRL/DeepFakeFace rev={DFF_REVISION} with src/data/preprocess.py"
        ),
        "prebuilt_quick_metadata": str(art / "setA_quick_metadata.csv"),
        "prebuilt_full_metadata": str(art / "setA_full_metadata.csv"),
        "clip_weights_file": str(clip_weights_path),
        "torch_cuda_is_bf16_supported": bf16_supported,
        "quick_png_hash_vs_local": png_diag,
        "kaggle_library_versions": versions,
        "library_version_differences_local_vs_kaggle": version_compare,
        "quick_fallback_rate_kaggle": quick_summary.get("overall_fallback_rate"),
        "quick_fallback_rate_local": local_quick_fb,
        "full_fallback_rate_kaggle": full_summary.get("overall_fallback_rate"),
        "full_fallback_rate_local": local_full_fb,
        "full_per_class_fallback": full_summary.get("per_class_fallback"),
        "failed_full_models": failed_full,
        "failed_quick_models": failed_quick,
    }
    (RESULTS / "failure_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, default=str), encoding="utf-8"
    )

    old_failed_report = []
    for key in sorted(QUICK_FAILED):
        exp, model, seed = key
        old = old_map.get(key, {})
        qrow = quick_df[
            (quick_df["experiment"] == exp)
            & (quick_df["model"] == model)
            & (quick_df["seed"] == seed)
        ]
        new = qrow.iloc[0].to_dict() if len(qrow) else None
        old_failed_report.append(
            {
                "model_key": f"{exp}/{model}/s{seed}",
                "old_mean_abs_prob_diff": old.get("old_mean_abs_prob_diff"),
                "new_mean_abs_prob_diff": None if new is None else new.get("mean_abs_prob_diff"),
                "new_max_abs_prob_diff": None if new is None else new.get("max_abs_prob_diff"),
                "new_precision": None if new is None else new.get("precision"),
                "new_gate_pass": None if new is None else new.get("gate_pass"),
                "old_gate_pass": old.get("old_gate_pass"),
            }
        )

    summary = {
        "scope": "Full",
        "full_scope_source_ids": FULL_SOURCE_IDS,
        "full_scope_rows": int(len(full_final)),
        "seed": SEED,
        "gate_threshold_mean_abs_prob_diff": GATE_THRESHOLD,
        "precision_policy": (
            "bfloat16 for models whose saved logits are bfloat16-exact; float16 for "
            "the model whose saved logits are float16-only; CLIP probes use CLIP "
            "encoder autocast bfloat16 by default and float16 fallback if needed; "
            "passing models reuse matching precision on every set (A,B,D,S,J,C)."
        ),
        "models_evaluated": int(len(full_df)),
        "models_passed": int(full_df["gate_pass"].sum()),
        "models_failed": int((~full_df["gate_pass"]).sum()),
        "failed_models": [
            f"{r.experiment}/{r.model}/s{r.seed}" for r in full_df[~full_df["gate_pass"]].itertuples()
        ],
        "excluded_models": [
            f"{r.experiment}/{r.model}/s{r.seed}" for r in full_df[~full_df["gate_pass"]].itertuples()
        ],
        "quick_old_failures_report": old_failed_report,
        "quick_models_evaluated": int(len(quick_df)),
        "quick_models_passed": int(quick_df["gate_pass"].sum()),
        "quick_models_failed": int((~quick_df["gate_pass"]).sum()),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "note": (
            "Quick scope (750 source_ids, seed 42, CNN only) was used earlier despite "
            "the Full instruction; this Kaggle run gates the instructed Full scope "
            "(1500 source_ids, all 36 available checkpoints incl. CLIP and hybrid). "
            "Run is fully offline using prebuilt local Set A PNGs and bundled OpenCLIP "
            "ViT-L-14 visual weights + vendor packages in the artifact dataset."
        ),
    }
    (RESULTS / "gate_full_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"FULL SUMMARY: {json.dumps(summary, sort_keys=True)}")
    log(f"KAGGLE GATE RUN: COMPLETE wall_s={time.perf_counter()-t0:.2f}")


def spec_precision_is_clip(row: dict, model_specs: list[dict]) -> bool:
    exp, model, seed = row["experiment"], row["model"], row["seed"]
    spec = next(
        (s for s in model_specs if s["exp"] == exp and s["model"] == model and s["seed"] == seed),
        None,
    )
    if spec is None:
        return False
    if spec["is_clip_probe"]:
        return True
    return spec["ckpt"].suffix == ".pt" and (
        spec["ckpt"].stem.split("_")[0] == "E9" or "_e9_" in spec["ckpt"].stem
    )


if __name__ == "__main__":
    main()

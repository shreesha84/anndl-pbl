"""Configuration and credential loader for Colab and local execution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import dotenv_values

SECRET_KEYS = (
    "HF_TOKEN",
    "KAGGLE_API_TOKEN",
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "EXECUTION_TRACK",
    "DRIVE_PROJECT_DIR",
    "LOCAL_STAGING_DIR",
)


def is_colab() -> bool:
    """Return True when running inside a Google Colab runtime."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def _read_colab_secret(key: str) -> Optional[str]:
    if not is_colab():
        return None
    try:
        from google.colab import userdata  # type: ignore
        val = userdata.get(key)
        return val.strip() if isinstance(val, str) and val.strip() else None
    except Exception:
        return None


def load_secrets(
    drive_env_path: Optional[Path] = None,
    local_env_path: Optional[Path] = None,
) -> Dict[str, str]:
    """Load credentials in priority order:
    1. Google Colab Secrets (if in Colab)
    2. Existing environment variables
    3. Drive `.env` (if present)
    4. Local repo `.env` (if present)

    Populates `os.environ` for downstream HF/Kaggle libraries and returns a
    status dict (masked; never logs raw secret values).
    """
    resolved: Dict[str, str] = {}

    drive_vals: Dict[str, Optional[str]] = {}
    if drive_env_path and drive_env_path.is_file():
        drive_vals = dotenv_values(drive_env_path)

    local_vals: Dict[str, Optional[str]] = {}
    if local_env_path and local_env_path.is_file():
        local_vals = dotenv_values(local_env_path)

    sources: Dict[str, str] = {}
    for key in SECRET_KEYS:
        val = _read_colab_secret(key)
        src = "colab_secrets"
        if not val:
            env_val = os.environ.get(key, "").strip()
            if env_val:
                val, src = env_val, "os_environ"
        if not val:
            d_val = (drive_vals.get(key) or "").strip()
            if d_val:
                val, src = d_val, "drive_env"
        if not val:
            l_val = (local_vals.get(key) or "").strip()
            if l_val:
                val, src = l_val, "local_env"

        if val:
            os.environ[key] = val
            resolved[key] = val
            sources[key] = src
        else:
            sources[key] = "missing"

    # Mirror HF_TOKEN to HUGGING_FACE_HUB_TOKEN for compatibility
    if "HF_TOKEN" in resolved and not os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        os.environ["HUGGING_FACE_HUB_TOKEN"] = resolved["HF_TOKEN"]

    return sources


def load_config(
    config_path: str | Path = "configs/track_a.yaml",
    repo_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load YAML config, apply environment overrides, and validate strict rules."""
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute() and repo_root is not None:
        cfg_path = Path(repo_root) / cfg_path
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    # Validate strict imbalance rule (NEVER both WeightedRandomSampler and pos_weight)
    imbalance_strategy = cfg.get("imbalance", {}).get("cnn_strategy")
    if imbalance_strategy not in ("pos_weight", "weighted_sampler"):
        raise ValueError(
            f"Invalid imbalance.cnn_strategy='{imbalance_strategy}'. "
            "Must be strictly one of: 'pos_weight' or 'weighted_sampler'."
        )

    # Allow path overrides via environment variables (useful for local testing)
    paths = cfg.setdefault("paths", {})
    if os.environ.get("LOCAL_STAGING_DIR"):
        staging = Path(os.environ["LOCAL_STAGING_DIR"])
        paths["local_staging_dir"] = str(staging)
        paths["dff_raw_dir"] = str(staging / "dff_raw")
        paths["dff_png_dir"] = str(staging / "dff_png")
        paths["kaggle_140k_dir"] = str(staging / "kaggle_140k")
        paths["openfake_dir"] = str(staging / "openfake_slice")

    if os.environ.get("DRIVE_PROJECT_DIR"):
        paths["drive_project_dir"] = os.environ["DRIVE_PROJECT_DIR"]

    return cfg

"""Configuration and credential loading for fake vs. real image detection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

DEFAULT_KAGGLE_USERNAME = "tristanzhang32"
DEFAULT_KAGGLE_DATASET = "tristanzhang32/ai-generated-images-vs-real-images"


def load_kaggle_credentials(
    env_path: Path = ENV_PATH,
    username: str = DEFAULT_KAGGLE_USERNAME,
    key_env_var: str = "IMAGE",
) -> dict[str, str]:
    """Load Kaggle credentials, extracting the API key from the project's .env file.

    Returns:
        A dict with keys ``username`` and ``key``.

    Raises:
        ValueError: If the API key environment variable is missing or empty.
    """
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)

    api_key = os.getenv(key_env_var, "").strip().strip('"').strip("'")
    if not api_key:
        raise ValueError(
            f"Kaggle API key not found. Ensure '{key_env_var}' is set in {env_path} "
            f"or in the current environment."
        )

    return {"username": username, "key": api_key}


@dataclass
class TrainConfig:
    """Hyperparameters and paths for training."""

    # Dataset & subset download settings
    dataset_slug: str = DEFAULT_KAGGLE_DATASET
    kaggle_username: str = DEFAULT_KAGGLE_USERNAME
    data_dir: Path = PROJECT_ROOT / "data" / "subset"
    checkpoint_dir: Path = PROJECT_ROOT / "checkpoints"
    train_per_class: int = 1000
    val_per_class: int = 250
    download_workers: int = 6

    # Model & preprocessing
    backbone: str = "efficientnet_b0"
    image_size: int = 224
    dropout: float = 0.3
    pretrained: bool = True

    # Optimization
    epochs: int = 15
    freeze_epochs: int = 2
    batch_size: int = 32
    lr: float = 3e-4
    head_lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 5
    num_workers: int = 4
    seed: int = 42
    use_amp: bool = True

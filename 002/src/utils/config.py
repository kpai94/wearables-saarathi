"""Configuration and constants for fingerspelling recognition."""

from pathlib import Path
from typing import Any

import yaml

# ASL alphabet labels (A-Z, 26 classes)
LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CLASSES = len(LABELS)
LABEL_TO_IDX = {label: idx for idx, label in enumerate(LABELS)}
IDX_TO_LABEL = {idx: label for idx, label in enumerate(LABELS)}

# Feature vector dimensions (per RFC-002 Section 5.2)
NORMALIZED_LANDMARKS_DIM = 63   # 21 × 3
FINGER_ANGLES_DIM = 20          # 4 angles × 5 fingers
FINGERTIP_PAIRWISE_DIM = 10     # C(5,2) = 10
CURL_RATIOS_DIM = 5             # 1 per finger
THUMB_TO_FINGER_DIM = 4         # Thumb tip to each other fingertip
HAND_PRESENCE_DIM = 1           # 0 or 1
TOTAL_FEATURE_DIM = (
    NORMALIZED_LANDMARKS_DIM
    + FINGER_ANGLES_DIM
    + FINGERTIP_PAIRWISE_DIM
    + CURL_RATIOS_DIM
    + THUMB_TO_FINGER_DIM
    + HAND_PRESENCE_DIM
)  # = 103

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_EXTERNAL_DIR = DATA_DIR / "external"
MODELS_DIR = PROJECT_ROOT / "experiments" / "models"
LOGS_DIR = PROJECT_ROOT / "experiments" / "logs"

# Default hyperparameters
DEFAULT_CONFIG = {
    "model": {
        "hidden_dims": [256, 128],
        "dropout": 0.3,
        "input_dim": TOTAL_FEATURE_DIM,
        "num_classes": NUM_CLASSES,
    },
    "training": {
        "epochs": 100,
        "batch_size": 64,
        "learning_rate": 0.001,
        "weight_decay": 1e-4,
        "val_split": 0.2,
        "patience": 15,
    },
    "stabilizer": {
        "confidence_threshold": 0.80,
        "hold_frames": 12,
        "transition_threshold": 5,
        "word_pause_frames": 45,
    },
    "augmentation": {
        "spatial_jitter_std": 0.01,
        "scale_range": [0.9, 1.1],
        "rotation_range_deg": 15,
        "landmark_dropout_prob": 0.05,
        "mirror_prob": 0.5,
    },
}


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config from YAML file, falling back to defaults."""
    config = DEFAULT_CONFIG.copy()

    if config_path is not None:
        path = Path(config_path)
        if path.exists():
            with open(path) as f:
                user_config = yaml.safe_load(f)
                if user_config:
                    _deep_merge(config, user_config)

    return config


def _deep_merge(base: dict, override: dict):
    """Recursively merge override into base."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value

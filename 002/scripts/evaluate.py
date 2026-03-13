#!/usr/bin/env python3
"""Evaluate the trained fingerspelling model.

Computes per-letter accuracy, confusion matrix, and identifies
the most confusable letter pairs.

Usage:
    python scripts/evaluate.py [--data-dir PATH] [--model PATH]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.mlp import FingerspellingMLP
from src.preprocessing.normalize import LandmarkNormalizer
from src.preprocessing.features import FeatureExtractor
from src.utils.config import (
    LABELS, LABEL_TO_IDX, IDX_TO_LABEL, NUM_CLASSES,
    DATA_RAW_DIR, MODELS_DIR, load_config,
)

logger = logging.getLogger(__name__)


def load_test_data(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load test data from collected JSON files."""
    normalizer = LandmarkNormalizer()
    feature_extractor = FeatureExtractor()

    all_features = []
    all_labels = []

    for letter in LABELS:
        letter_dir = data_dir / letter
        if not letter_dir.exists():
            continue

        for json_file in letter_dir.glob("*.json"):
            with open(json_file) as f:
                sample = json.load(f)

            for frame in sample.get("frames", []):
                if "features" in frame:
                    all_features.append(frame["features"])
                    all_labels.append(LABEL_TO_IDX[letter])
                elif "landmarks" in frame:
                    landmarks = np.array(frame["landmarks"], dtype=np.float32)
                    handedness = frame.get("handedness", "Right")
                    normalized = normalizer.normalize(landmarks, handedness)
                    features = feature_extractor.extract(normalized)
                    all_features.append(features.tolist())
                    all_labels.append(LABEL_TO_IDX[letter])

    return np.array(all_features, dtype=np.float32), np.array(all_labels, dtype=np.int64)


def print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray):
    """Print a formatted confusion matrix."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1

    # Find which letters have data
    active_labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    print("\n  Confusion Matrix (rows=true, cols=predicted):")
    print("     " + " ".join(f"{IDX_TO_LABEL[i]:>3}" for i in active_labels))
    for i in active_labels:
        row = " ".join(f"{cm[i][j]:3d}" for j in active_labels)
        print(f"  {IDX_TO_LABEL[i]}  {row}")

    return cm


def find_confusable_pairs(cm: np.ndarray, top_k: int = 10) -> list[tuple[str, str, int]]:
    """Find the most commonly confused letter pairs."""
    pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i][j] > 0:
                pairs.append((IDX_TO_LABEL[i], IDX_TO_LABEL[j], cm[i][j]))

    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_k]


def main():
    parser = argparse.ArgumentParser(description="Evaluate fingerspelling model")
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to test data (default: data/raw/fingerspelling)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to model (default: experiments/models/best_model.pt)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print()
    print("=" * 50)
    print("  सारथि  SAARATHI — Evaluate Fingerspelling Model")
    print("=" * 50)
    print()

    # Load model
    model_path = Path(args.model) if args.model else MODELS_DIR / "best_model.pt"
    if not model_path.exists():
        print(f"  ERROR: Model not found at {model_path}")
        sys.exit(1)

    model = FingerspellingMLP.load(model_path)
    logger.info(f"  Model loaded: {model_path}")

    # Load test data
    data_dir = Path(args.data_dir) if args.data_dir else DATA_RAW_DIR / "fingerspelling"
    features, labels = load_test_data(data_dir)
    logger.info(f"  Test samples: {len(features)}")

    # Predict
    import torch
    import torch.nn.functional as F

    model.eval()
    with torch.no_grad():
        x = torch.tensor(features)
        logits = model(x)
        probs = F.softmax(logits, dim=1).numpy()
        preds = logits.argmax(1).numpy()

    # Overall accuracy
    correct = (preds == labels).sum()
    total = len(labels)
    accuracy = correct / total
    print(f"\n  Overall accuracy: {accuracy:.1%} ({correct}/{total})")

    # Per-letter accuracy
    print("\n  Per-letter accuracy:")
    for i in range(NUM_CLASSES):
        mask = labels == i
        if mask.sum() == 0:
            continue
        letter_acc = (preds[mask] == i).sum() / mask.sum()
        status = "OK" if letter_acc >= 0.80 else "LOW" if letter_acc >= 0.60 else "FAIL"
        print(f"    {IDX_TO_LABEL[i]}: {letter_acc:.1%}  [{status}]  ({mask.sum()} samples)")

    # Confusion matrix
    cm = print_confusion_matrix(labels, preds)

    # Top confusable pairs
    pairs = find_confusable_pairs(cm)
    if pairs:
        print("\n  Top confusable pairs (true → predicted : count):")
        for true_letter, pred_letter, count in pairs:
            print(f"    {true_letter} → {pred_letter} : {count}")

    print()


if __name__ == "__main__":
    main()

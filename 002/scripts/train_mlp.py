#!/usr/bin/env python3
"""Train the MLP fingerspelling classifier.

Loads landmark data (self-collected JSON or pre-processed NPZ),
extracts features, trains the MLP, and saves the best model.

Usage:
    python scripts/train_mlp.py [--data-dir DATA_PATH] [--epochs 100]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.mlp import FingerspellingMLP
from src.preprocessing.normalize import LandmarkNormalizer
from src.preprocessing.features import FeatureExtractor
from src.utils.config import (
    LABELS, LABEL_TO_IDX, NUM_CLASSES, TOTAL_FEATURE_DIM,
    DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR,
    load_config,
)

logger = logging.getLogger(__name__)


def load_collected_data(
    data_dir: Path, flatten_z: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Load self-collected JSON data and extract features.

    Args:
        data_dir: Path containing letter subdirectories with JSON files.
        flatten_z: If True, zero out z-coordinates before feature extraction.
                   Use this when targeting Apple Vision (iOS) which only provides x,y.

    Returns:
        Tuple of (features array shape (N, 103), labels array shape (N,)).
    """
    normalizer = LandmarkNormalizer()
    feature_extractor = FeatureExtractor()

    all_features = []
    all_labels = []

    for letter in LABELS:
        letter_dir = data_dir / letter
        if not letter_dir.exists():
            continue

        json_files = list(letter_dir.glob("*.json"))
        logger.info(f"  {letter}: {len(json_files)} sample files")

        for json_file in json_files:
            with open(json_file) as f:
                sample = json.load(f)

            for frame in sample.get("frames", []):
                if "landmarks" in frame:
                    # Raw landmarks — normalize and extract features
                    landmarks = np.array(frame["landmarks"], dtype=np.float32)
                    if flatten_z:
                        landmarks[:, 2] = 0.0  # Zero out z for Vision compatibility
                    handedness = frame.get("handedness", "Right")
                    normalized = normalizer.normalize(landmarks, handedness)
                    features = feature_extractor.extract(normalized)
                    all_features.append(features.tolist())
                    all_labels.append(LABEL_TO_IDX[letter])
                elif "features" in frame and not flatten_z:
                    # Pre-computed features (only usable if not flattening z)
                    all_features.append(frame["features"])
                    all_labels.append(LABEL_TO_IDX[letter])

    if not all_features:
        raise ValueError(f"No data found in {data_dir}")

    return np.array(all_features, dtype=np.float32), np.array(all_labels, dtype=np.int64)


def load_npz_data(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load pre-processed NPZ data.

    Args:
        npz_path: Path to .npz file with 'features' and 'labels' keys.

    Returns:
        Tuple of (features, labels).
    """
    data = np.load(npz_path)
    return data["features"], data["labels"]


def augment_features(
    features: np.ndarray, labels: np.ndarray, config: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Apply data augmentation to the feature set.

    Args:
        features: Shape (N, feature_dim).
        labels: Shape (N,).
        config: Augmentation config dict.

    Returns:
        Augmented (features, labels) — original + augmented samples.
    """
    aug_features = [features]
    aug_labels = [labels]

    n_samples = features.shape[0]

    # Spatial jitter: add Gaussian noise
    jitter_std = config.get("spatial_jitter_std", 0.01)
    if jitter_std > 0:
        noise = np.random.normal(0, jitter_std, features.shape).astype(np.float32)
        aug_features.append(features + noise)
        aug_labels.append(labels)

    # Scale variation
    scale_low, scale_high = config.get("scale_range", [0.9, 1.1])
    scales = np.random.uniform(scale_low, scale_high, (n_samples, 1)).astype(np.float32)
    aug_features.append(features * scales)
    aug_labels.append(labels)

    all_features = np.concatenate(aug_features, axis=0)
    all_labels = np.concatenate(aug_labels, axis=0)

    # Shuffle
    indices = np.random.permutation(len(all_features))
    return all_features[indices], all_labels[indices]


def train(
    features: np.ndarray,
    labels: np.ndarray,
    config: dict,
    save_dir: Path,
):
    """Train the MLP model.

    Args:
        features: Shape (N, feature_dim).
        labels: Shape (N,).
        config: Full config dict.
        save_dir: Where to save the best model.
    """
    train_cfg = config["training"]
    model_cfg = config["model"]

    # Split into train/val
    n = len(features)
    val_split = train_cfg["val_split"]
    indices = np.random.permutation(n)
    val_size = int(n * val_split)

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    X_train, y_train = features[train_idx], labels[train_idx]
    X_val, y_val = features[val_idx], labels[val_idx]

    # Augment training data
    X_train, y_train = augment_features(X_train, y_train, config["augmentation"])

    logger.info(f"  Training samples: {len(X_train)} (after augmentation)")
    logger.info(f"  Validation samples: {len(X_val)}")
    logger.info(f"  Feature dim: {features.shape[1]}")
    logger.info(f"  Classes: {NUM_CLASSES}")

    # Create dataloaders
    train_dataset = TensorDataset(
        torch.tensor(X_train), torch.tensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val), torch.tensor(y_val)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=train_cfg["batch_size"], shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=train_cfg["batch_size"]
    )

    # Model
    model = FingerspellingMLP(
        input_dim=model_cfg["input_dim"],
        hidden_dims=model_cfg["hidden_dims"],
        num_classes=model_cfg["num_classes"],
        dropout=model_cfg["dropout"],
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    # Training loop
    best_val_acc = 0.0
    patience_counter = 0
    patience = train_cfg["patience"]

    for epoch in range(train_cfg["epochs"]):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(batch_x)
            train_correct += (logits.argmax(1) == batch_y).sum().item()
            train_total += len(batch_x)

        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                val_loss += loss.item() * len(batch_x)
                val_correct += (logits.argmax(1) == batch_y).sum().item()
                val_total += len(batch_x)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        avg_val_loss = val_loss / val_total

        scheduler.step(avg_val_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(
                f"  Epoch {epoch+1:3d} | "
                f"Train acc: {train_acc:.3f} | "
                f"Val acc: {val_acc:.3f} | "
                f"Val loss: {avg_val_loss:.4f}"
            )

        # Early stopping + model saving
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save(save_dir / "best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"  Early stopping at epoch {epoch+1}")
                break

    logger.info(f"  Best validation accuracy: {best_val_acc:.3f}")
    logger.info(f"  Model saved to {save_dir / 'best_model.pt'}")
    return best_val_acc


def main():
    parser = argparse.ArgumentParser(description="Train fingerspelling MLP")
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to collected data (default: data/raw/fingerspelling)",
    )
    parser.add_argument(
        "--npz", type=str, default=None,
        help="Path to pre-processed .npz file (overrides --data-dir)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument(
        "--flatten-z", action="store_true",
        help="Zero out z-coordinates for Apple Vision (iOS) compatibility",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = load_config()

    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.lr:
        config["training"]["learning_rate"] = args.lr

    print()
    print("=" * 50)
    print("  सारथि  SAARATHI — Train Fingerspelling MLP")
    print("=" * 50)
    print()

    if args.flatten_z:
        logger.info("  Mode: --flatten-z (iOS Apple Vision compatible)")

    # Load data
    if args.npz:
        logger.info(f"Loading NPZ data from {args.npz}...")
        features, labels = load_npz_data(Path(args.npz))
        if args.flatten_z:
            logger.info("  Note: --flatten-z has no effect on pre-processed NPZ data.")
            logger.info("  Re-run with --data-dir to reprocess from raw landmarks.")
    else:
        data_dir = Path(args.data_dir) if args.data_dir else DATA_RAW_DIR / "fingerspelling"
        logger.info(f"Loading collected data from {data_dir}...")
        features, labels = load_collected_data(data_dir, flatten_z=args.flatten_z)

    logger.info(f"  Total samples: {len(features)}")
    logger.info(f"  Labels present: {sorted(set(labels.tolist()))}")

    # Verify feature dimension
    if features.shape[1] != TOTAL_FEATURE_DIM:
        logger.warning(
            f"  Feature dim mismatch: got {features.shape[1]}, "
            f"expected {TOTAL_FEATURE_DIM}. Adjusting model config."
        )
        config["model"]["input_dim"] = features.shape[1]

    # Train
    logger.info("\nTraining...")
    best_acc = train(features, labels, config, MODELS_DIR)

    print()
    print(f"  Done! Best validation accuracy: {best_acc:.1%}")
    print(f"  Model saved to: {MODELS_DIR / 'best_model.pt'}")
    print()


if __name__ == "__main__":
    main()

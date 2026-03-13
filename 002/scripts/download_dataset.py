#!/usr/bin/env python3
"""Download and prepare public ASL fingerspelling dataset.

Downloads the ASL Alphabet image dataset from Kaggle, runs each
image through MediaPipe to extract landmarks, normalizes them,
extracts features, and saves as training-ready NPZ.

Prerequisites:
    pip install kaggle
    Set up ~/.kaggle/kaggle.json with your API key.
    OR: manually download from https://www.kaggle.com/datasets/grassknoted/asl-alphabet
    and extract to data/external/asl_alphabet_train/

Usage:
    python scripts/download_dataset.py [--input-dir PATH] [--output PATH]
"""

import argparse
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.capture.landmarks import HandLandmarkExtractor
from src.preprocessing.normalize import LandmarkNormalizer
from src.preprocessing.features import FeatureExtractor
from src.utils.config import LABELS, LABEL_TO_IDX, DATA_EXTERNAL_DIR, DATA_PROCESSED_DIR

logger = logging.getLogger(__name__)


def process_images(
    input_dir: Path,
    extractor: HandLandmarkExtractor,
    normalizer: LandmarkNormalizer,
    feature_extractor: FeatureExtractor,
    max_per_letter: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Process images to extract features.

    Expects input_dir to have subdirectories A/ B/ C/ ... Z/
    each containing images of that letter.

    Args:
        input_dir: Path to directory with letter subdirectories.
        max_per_letter: Maximum images to process per letter.

    Returns:
        (features, labels) arrays.
    """
    all_features = []
    all_labels = []

    for letter in LABELS:
        letter_dir = input_dir / letter
        if not letter_dir.exists():
            logger.warning(f"  {letter}: directory not found, skipping")
            continue

        # Get image files
        image_files = sorted(
            letter_dir.glob("*.jpg")
        ) + sorted(
            letter_dir.glob("*.png")
        ) + sorted(
            letter_dir.glob("*.jpeg")
        )

        if not image_files:
            logger.warning(f"  {letter}: no images found")
            continue

        if len(image_files) > max_per_letter:
            image_files = image_files[:max_per_letter]

        success_count = 0
        for img_path in image_files:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue

            hand_result = extractor.extract(frame)
            if not hand_result.detected or hand_result.landmarks is None:
                continue

            normalized = normalizer.normalize(
                hand_result.landmarks, hand_result.handedness
            )
            features = feature_extractor.extract(normalized)

            all_features.append(features)
            all_labels.append(LABEL_TO_IDX[letter])
            success_count += 1

        logger.info(
            f"  {letter}: {success_count}/{len(image_files)} images processed"
        )

    return (
        np.array(all_features, dtype=np.float32),
        np.array(all_labels, dtype=np.int64),
    )


def try_kaggle_download(output_dir: Path) -> bool:
    """Attempt to download the ASL Alphabet dataset via Kaggle API."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        logger.info("  Downloading ASL Alphabet dataset from Kaggle...")
        api.dataset_download_files(
            "grassknoted/asl-alphabet",
            path=str(output_dir),
            unzip=True,
        )
        return True
    except Exception as e:
        logger.info(f"  Kaggle download not available: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download/prepare ASL dataset")
    parser.add_argument(
        "--input-dir", type=str, default=None,
        help="Path to pre-downloaded images (with A/ B/ ... Z/ subdirs)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output NPZ path (default: data/processed/asl_features.npz)",
    )
    parser.add_argument(
        "--max-per-letter", type=int, default=500,
        help="Max images per letter to process",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    print()
    print("=" * 50)
    print("  सारथि  SAARATHI — Prepare ASL Dataset")
    print("=" * 50)
    print()

    # Determine input directory
    if args.input_dir:
        input_dir = Path(args.input_dir)
    else:
        input_dir = DATA_EXTERNAL_DIR / "asl_alphabet_train" / "asl_alphabet_train"
        if not input_dir.exists():
            input_dir = DATA_EXTERNAL_DIR / "asl_alphabet_train"

        if not input_dir.exists():
            logger.info("  Dataset not found locally. Attempting Kaggle download...")
            DATA_EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
            if not try_kaggle_download(DATA_EXTERNAL_DIR):
                print()
                print("  Cannot auto-download. Please either:")
                print("  1. Install kaggle CLI: pip install kaggle")
                print("     Then set up ~/.kaggle/kaggle.json")
                print("  2. Or manually download from:")
                print("     https://www.kaggle.com/datasets/grassknoted/asl-alphabet")
                print(f"     Extract to: {DATA_EXTERNAL_DIR}/asl_alphabet_train/")
                print()
                print("  Then run this script again.")
                sys.exit(1)

    if not input_dir.exists():
        print(f"  ERROR: Input directory not found: {input_dir}")
        sys.exit(1)

    logger.info(f"  Input: {input_dir}")

    # Process
    extractor = HandLandmarkExtractor()
    normalizer = LandmarkNormalizer()
    feature_extractor = FeatureExtractor()

    logger.info("  Processing images...\n")
    features, labels = process_images(
        input_dir, extractor, normalizer, feature_extractor,
        max_per_letter=args.max_per_letter,
    )
    extractor.close()

    logger.info(f"\n  Total samples: {len(features)}")
    logger.info(f"  Feature dim: {features.shape[1] if len(features) > 0 else 'N/A'}")

    # Save
    output_path = Path(args.output) if args.output else DATA_PROCESSED_DIR / "asl_features.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, features=features, labels=labels)
    logger.info(f"  Saved to: {output_path}")
    print()


if __name__ == "__main__":
    main()

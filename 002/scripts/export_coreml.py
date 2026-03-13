#!/usr/bin/env python3
"""Export the trained PyTorch MLP to CoreML format for iOS.

Converts the fingerspelling model so it can run natively on
iPhone's Apple Neural Engine via the CoreML framework.

Usage:
    pip install coremltools
    python scripts/export_coreml.py
    python scripts/export_coreml.py --model experiments/models/best_model.pt

Output: experiments/models/FingerspellingMLP.mlpackage
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.models.mlp import FingerspellingMLP
from src.utils.config import LABELS, TOTAL_FEATURE_DIM, MODELS_DIR

logger = logging.getLogger(__name__)


def export_to_coreml(model_path: Path, output_path: Path):
    """Convert PyTorch MLP to CoreML .mlpackage."""
    try:
        import coremltools as ct
    except ImportError:
        print("  ERROR: coremltools not installed.")
        print("  Run: pip install coremltools")
        sys.exit(1)

    # Load PyTorch model
    logger.info(f"  Loading PyTorch model: {model_path}")
    model = FingerspellingMLP.load(model_path)
    model.eval()

    # Create example input for tracing
    example_input = torch.randn(1, TOTAL_FEATURE_DIM)

    # Trace the model
    logger.info("  Tracing model...")
    traced_model = torch.jit.trace(model, example_input)

    # Convert to CoreML
    logger.info("  Converting to CoreML...")
    mlmodel = ct.convert(
        traced_model,
        inputs=[
            ct.TensorType(
                name="features",
                shape=(1, TOTAL_FEATURE_DIM),
                dtype=np.float32,
            )
        ],
        outputs=[
            ct.TensorType(name="logits"),
        ],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
    )

    # Add metadata
    mlmodel.author = "Saarathi"
    mlmodel.short_description = (
        "ASL Fingerspelling classifier — 103-dim hand features → 26 letters (A-Z)"
    )
    mlmodel.input_description["features"] = (
        "103-dimensional feature vector: normalized landmarks (63) + "
        "finger angles (20) + pairwise distances (10) + curl ratios (5) + "
        "thumb-to-finger distances (4) + hand presence (1)"
    )
    mlmodel.output_description["logits"] = "Raw logits for 26 classes (A-Z)"

    # Add class labels as user-defined metadata
    mlmodel.user_defined_metadata["class_labels"] = ",".join(LABELS)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output_path))
    logger.info(f"  Saved: {output_path}")

    # Print summary
    logger.info(f"\n  Model Summary:")
    logger.info(f"    Input: features — Float32 [{1}, {TOTAL_FEATURE_DIM}]")
    logger.info(f"    Output: logits — Float32 [{1}, {len(LABELS)}]")
    logger.info(f"    Classes: {', '.join(LABELS)}")
    logger.info(f"    Target: iOS 17+")


def main():
    parser = argparse.ArgumentParser(description="Export MLP to CoreML")
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to trained .pt model (default: experiments/models/best_model.pt)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path (default: experiments/models/FingerspellingMLP.mlpackage)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    model_path = Path(args.model) if args.model else MODELS_DIR / "best_model.pt"
    output_path = Path(args.output) if args.output else MODELS_DIR / "FingerspellingMLP.mlpackage"

    if not model_path.exists():
        print(f"  ERROR: Model not found at {model_path}")
        print("  Train a model first: python scripts/train_mlp.py")
        sys.exit(1)

    print()
    print("=" * 50)
    print("  सारथि  SAARATHI — Export to CoreML")
    print("=" * 50)
    print()

    export_to_coreml(model_path, output_path)

    print()
    print("  Next steps:")
    print(f"  1. Drag {output_path.name} into the Xcode project")
    print("  2. Xcode will auto-generate a Swift interface")
    print("  3. Use FingerspellingMLP().prediction(features:) in Swift")
    print()


if __name__ == "__main__":
    main()

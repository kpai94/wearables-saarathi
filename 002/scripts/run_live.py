#!/usr/bin/env python3
"""Run the live fingerspelling recognition demo.

This is the main entry point. Shows the webcam feed with
real-time letter + word recognition.

Usage:
    python scripts/run_live.py
    python scripts/run_live.py --model experiments/models/best_model.pt
    python scripts/run_live.py --source video.mp4
"""

import argparse
import logging
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.inference.pipeline import FingerspellingPipeline


def main():
    parser = argparse.ArgumentParser(description="Saarathi Fingerspelling — Live Demo")
    parser.add_argument(
        "--model", type=str, default=None,
        help="Path to trained model (default: experiments/models/best_model.pt)",
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file",
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Camera device index",
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Video file or stream URL (overrides --camera)",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Verbose logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
    )

    try:
        pipeline = FingerspellingPipeline(
            model_path=args.model,
            config_path=args.config,
            camera_index=args.camera,
            source=args.source,
        )
        pipeline.run()
    except FileNotFoundError as e:
        print(f"\n  ERROR: {e}")
        print("  Hint: Train a model first:")
        print("    1. Collect data: python scripts/collect_data.py")
        print("    2. Train model:  python scripts/train_mlp.py")
        print()
        sys.exit(1)
    except RuntimeError as e:
        print(f"\n  ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

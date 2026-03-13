#!/usr/bin/env python3
"""Data collection app for fingerspelling.

Prompts you to show each ASL letter, captures landmark data,
and saves it for training.

Usage:
    python scripts/collect_data.py [--letters A,B,C] [--samples 50] [--camera 0]
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.capture.webcam import WebcamCapture
from src.capture.landmarks import HandLandmarkExtractor
from src.preprocessing.normalize import LandmarkNormalizer
from src.preprocessing.features import FeatureExtractor
from src.utils.config import LABELS, DATA_RAW_DIR

logger = logging.getLogger(__name__)

# Colors
COLOR_BG = (30, 30, 30)
COLOR_PROMPT = (0, 200, 255)
COLOR_SUCCESS = (0, 255, 128)
COLOR_COUNT = (255, 255, 255)
COLOR_RECORDING = (0, 0, 255)


def collect_for_letter(
    letter: str,
    num_samples: int,
    webcam: WebcamCapture,
    extractor: HandLandmarkExtractor,
    normalizer: LandmarkNormalizer,
    feature_extractor: FeatureExtractor,
    output_dir: Path,
):
    """Collect landmark samples for a single letter."""
    output_dir.mkdir(parents=True, exist_ok=True)
    collected = 0
    frames_per_sample = 30  # ~1 second at 30fps
    window_name = "Saarathi Data Collection"

    print(f"\n  Collecting letter: {letter} ({num_samples} samples)")
    print(f"  Press SPACE to capture, 's' to skip, 'q' to quit")

    recording = False
    record_frames = []
    record_start = None

    while collected < num_samples:
        success, frame = webcam.read()
        if not success or frame is None:
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        hand_result = extractor.extract(frame)
        if hand_result.detected:
            extractor.draw_landmarks(frame, hand_result)

        # Header
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 55), COLOR_BG, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(
            frame,
            f"Letter: {letter}  |  Collected: {collected}/{num_samples}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COLOR_PROMPT,
            2,
        )

        if recording:
            # Recording in progress
            cv2.putText(
                frame,
                "RECORDING...",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                COLOR_RECORDING,
                2,
            )

            if hand_result.detected and hand_result.landmarks is not None:
                normalized = normalizer.normalize(
                    hand_result.landmarks, hand_result.handedness
                )
                features = feature_extractor.extract(normalized)
                record_frames.append({
                    "landmarks": hand_result.landmarks.tolist(),
                    "normalized": normalized.tolist(),
                    "features": features.tolist(),
                    "handedness": hand_result.handedness,
                })

            if len(record_frames) >= frames_per_sample:
                # Save sample
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                sample_path = output_dir / f"{timestamp}.json"
                sample_data = {
                    "letter": letter,
                    "frames": record_frames,
                    "num_frames": len(record_frames),
                    "timestamp": timestamp,
                }
                with open(sample_path, "w") as f:
                    json.dump(sample_data, f)

                collected += 1
                recording = False
                record_frames = []
                print(f"    Sample {collected}/{num_samples} saved")
        else:
            hint = "SPACE to record" if hand_result.detected else "Show your hand"
            cv2.putText(
                frame,
                hint,
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                COLOR_SUCCESS if hand_result.detected else COLOR_RECORDING,
                1,
            )

        # Bottom: show large letter being collected
        cv2.putText(
            frame,
            letter,
            (w // 2 - 30, h - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            3.0,
            COLOR_COUNT,
            4,
        )

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return -1  # Signal quit
        elif key == ord("s"):
            return collected  # Skip this letter
        elif key == ord(" ") and not recording and hand_result.detected:
            recording = True
            record_frames = []
            record_start = time.time()

    return collected


def main():
    parser = argparse.ArgumentParser(description="Collect fingerspelling training data")
    parser.add_argument(
        "--letters", type=str, default=None,
        help="Comma-separated letters to collect (default: all A-Z)",
    )
    parser.add_argument("--samples", type=int, default=50, help="Samples per letter")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    letters = list(args.letters.upper().split(",")) if args.letters else LABELS

    print()
    print("=" * 50)
    print("  सारथि  SAARATHI — Data Collection")
    print("=" * 50)
    print(f"  Letters: {', '.join(letters)}")
    print(f"  Samples per letter: {args.samples}")
    print()

    webcam = WebcamCapture(camera_index=args.camera)
    if not webcam.open():
        print("ERROR: Could not open webcam.")
        return

    extractor = HandLandmarkExtractor()
    normalizer = LandmarkNormalizer()
    feature_extractor = FeatureExtractor()

    results = {}

    try:
        for letter in letters:
            output_dir = DATA_RAW_DIR / "fingerspelling" / letter
            result = collect_for_letter(
                letter, args.samples, webcam, extractor,
                normalizer, feature_extractor, output_dir,
            )
            if result == -1:
                break
            results[letter] = result
    finally:
        webcam.release()
        extractor.close()
        cv2.destroyAllWindows()

    # Summary
    print()
    print("=" * 40)
    print("  Collection Summary")
    print("=" * 40)
    for letter, count in results.items():
        print(f"    {letter}: {count} samples")
    print()


if __name__ == "__main__":
    main()

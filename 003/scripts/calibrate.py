#!/usr/bin/env python3
"""Saarathi Gesture Calibration — Interactive gesture testing.

Walks you through each gesture to verify detection accuracy
and help tune thresholds. No OS actions are dispatched.

Usage:
    python scripts/calibrate.py [--camera CAMERA_INDEX]
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.capture.webcam import WebcamCapture
from src.capture.landmarks import HandLandmarkExtractor
from src.gestures.finger_state import FingerStateCalculator, FingerState
from src.gestures.gesture_matcher import GestureMatcher
from src.gestures.definitions import GESTURE_DEFINITIONS

logger = logging.getLogger(__name__)


# Calibration test sequence
CALIBRATION_GESTURES = [
    ("open_palm", "Show an OPEN PALM (all 5 fingers extended)"),
    ("fist", "Make a FIST (all fingers curled)"),
    ("point_up", "POINT UP with your index finger"),
    ("point_down", "POINT DOWN (flip your hand, index down)"),
    ("peace", "Show a PEACE / V sign (index + middle fingers)"),
    ("three", "Show THREE fingers (index + middle + ring)"),
    ("thumbs_up", "Give a THUMBS UP (palm sideways)"),
    ("pinch", "PINCH — touch thumb and index tips together"),
]

# Colors
COLOR_BG = (30, 30, 30)
COLOR_TEXT = (255, 255, 255)
COLOR_PROMPT = (0, 200, 255)
COLOR_SUCCESS = (0, 255, 128)
COLOR_FAIL = (0, 80, 200)
COLOR_FINGER = (200, 200, 200)
COLOR_INFO = (180, 180, 180)


def draw_finger_state(frame: np.ndarray, finger_state: FingerState, x: int, y: int):
    """Draw a visual representation of finger states."""
    finger_names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
    fingers = finger_state.fingers_as_list

    for i, (name, extended) in enumerate(zip(finger_names, fingers)):
        status = "UP" if extended else "DN"
        color = COLOR_SUCCESS if extended else COLOR_FAIL
        cv2.putText(
            frame,
            f"{name}: {status}",
            (x, y + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )

    # Extra info
    cv2.putText(
        frame,
        f"Pinch dist: {finger_state.thumb_index_distance:.2f}",
        (x, y + 5 * 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        COLOR_INFO,
        1,
    )
    cv2.putText(
        frame,
        f"Palm: {finger_state.palm_facing}",
        (x, y + 6 * 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        COLOR_INFO,
        1,
    )
    cv2.putText(
        frame,
        f"Pointing: {finger_state.hand_pointing}",
        (x, y + 7 * 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        COLOR_INFO,
        1,
    )


def run_calibration(camera_index: int = 0):
    """Run the interactive calibration session."""
    print()
    print("=" * 55)
    print("  सारथि  SAARATHI — Gesture Calibration")
    print("=" * 55)
    print()
    print("  This will test each gesture one by one.")
    print("  Hold each gesture steady for 2 seconds to confirm.")
    print("  Press 'n' to skip to next gesture.")
    print("  Press 'r' to restart current gesture.")
    print("  Press 'q' to quit.")
    print()

    webcam = WebcamCapture(camera_index=camera_index)
    if not webcam.open():
        print("ERROR: Could not open webcam.")
        return

    extractor = HandLandmarkExtractor()
    finger_calc = FingerStateCalculator()
    matcher = GestureMatcher()

    results = {}
    gesture_idx = 0
    hold_start = None
    HOLD_REQUIRED = 2.0  # seconds to hold for confirmation
    mode = "free"  # "free" or "testing"

    window_name = "Saarathi Calibration"

    try:
        while True:
            success, frame = webcam.read()
            if not success or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Extract landmarks
            hand_result = extractor.extract(frame)

            if hand_result.detected:
                extractor.draw_landmarks(frame, hand_result)

            # Header
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 50), COLOR_BG, -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            if mode == "free":
                # Free exploration mode
                cv2.putText(
                    frame,
                    "FREE MODE — Try any gesture. Press 't' to start test sequence.",
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    COLOR_PROMPT,
                    1,
                )

                if hand_result.detected and hand_result.landmarks is not None:
                    finger_state = finger_calc.calculate(
                        hand_result.landmarks, hand_result.handedness
                    )
                    gesture = matcher.match(finger_state)

                    # Show detected gesture
                    display = gesture.replace("_", " ").upper()
                    cv2.putText(
                        frame,
                        f"Detected: {display}",
                        (10, h - 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        COLOR_SUCCESS,
                        2,
                    )

                    # Show finger states
                    draw_finger_state(frame, finger_state, w - 170, 70)
                else:
                    cv2.putText(
                        frame,
                        "No hand detected — show your hand to the camera",
                        (10, h - 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        COLOR_FAIL,
                        1,
                    )

            elif mode == "testing":
                # Sequential gesture test
                if gesture_idx >= len(CALIBRATION_GESTURES):
                    # All done — show results
                    cv2.putText(
                        frame,
                        "CALIBRATION COMPLETE!",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        COLOR_SUCCESS,
                        2,
                    )

                    y_pos = 80
                    for gname, prompt in CALIBRATION_GESTURES:
                        result = results.get(gname, "skipped")
                        color = COLOR_SUCCESS if result == "pass" else COLOR_FAIL
                        symbol = "PASS" if result == "pass" else "SKIP"
                        cv2.putText(
                            frame,
                            f"{gname}: {symbol}",
                            (10, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            1,
                        )
                        y_pos += 25

                    cv2.putText(
                        frame,
                        "Press 'r' to restart or 'q' to quit",
                        (10, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        COLOR_INFO,
                        1,
                    )
                else:
                    target_gesture, prompt = CALIBRATION_GESTURES[gesture_idx]

                    # Show prompt
                    cv2.putText(
                        frame,
                        f"[{gesture_idx + 1}/{len(CALIBRATION_GESTURES)}] {prompt}",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        COLOR_PROMPT,
                        1,
                    )

                    detected_gesture = "unknown"
                    if hand_result.detected and hand_result.landmarks is not None:
                        finger_state = finger_calc.calculate(
                            hand_result.landmarks, hand_result.handedness
                        )
                        detected_gesture = matcher.match(finger_state)

                        # Show finger states
                        draw_finger_state(frame, finger_state, w - 170, 70)

                    # Check if target gesture is held
                    if detected_gesture == target_gesture:
                        if hold_start is None:
                            hold_start = time.time()

                        elapsed = time.time() - hold_start
                        progress = min(elapsed / HOLD_REQUIRED, 1.0)

                        # Progress bar
                        bar_w = 300
                        bar_h = 20
                        bar_x = (w - bar_w) // 2
                        bar_y = h - 80
                        cv2.rectangle(
                            frame,
                            (bar_x, bar_y),
                            (bar_x + bar_w, bar_y + bar_h),
                            COLOR_BG,
                            -1,
                        )
                        cv2.rectangle(
                            frame,
                            (bar_x, bar_y),
                            (bar_x + int(bar_w * progress), bar_y + bar_h),
                            COLOR_SUCCESS,
                            -1,
                        )
                        cv2.putText(
                            frame,
                            f"Hold steady... {elapsed:.1f}s / {HOLD_REQUIRED:.1f}s",
                            (bar_x, bar_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            COLOR_SUCCESS,
                            1,
                        )

                        if elapsed >= HOLD_REQUIRED:
                            results[target_gesture] = "pass"
                            gesture_idx += 1
                            hold_start = None
                            print(f"  ✓ {target_gesture} — PASS")
                    else:
                        hold_start = None
                        display = detected_gesture.replace("_", " ").upper()
                        cv2.putText(
                            frame,
                            f"Detecting: {display}",
                            (10, h - 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            COLOR_FAIL if detected_gesture != "unknown" else COLOR_INFO,
                            1,
                        )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("t"):
                mode = "testing"
                gesture_idx = 0
                results = {}
                hold_start = None
                print("\nStarting calibration test sequence...")
            elif key == ord("n") and mode == "testing":
                if gesture_idx < len(CALIBRATION_GESTURES):
                    target = CALIBRATION_GESTURES[gesture_idx][0]
                    results[target] = "skipped"
                    print(f"  ✗ {target} — SKIPPED")
                    gesture_idx += 1
                    hold_start = None
            elif key == ord("r"):
                if mode == "testing":
                    gesture_idx = 0
                    results = {}
                    hold_start = None
                    print("\nRestarting calibration...")
                else:
                    mode = "free"
            elif key == ord("f"):
                mode = "free"
                hold_start = None

    except KeyboardInterrupt:
        pass
    finally:
        webcam.release()
        extractor.close()
        cv2.destroyAllWindows()

    # Print summary
    if results:
        print()
        print("=" * 40)
        print("  Calibration Results")
        print("=" * 40)
        passed = sum(1 for v in results.values() if v == "pass")
        total = len(CALIBRATION_GESTURES)
        print(f"  Passed: {passed}/{total}")
        for gname, _ in CALIBRATION_GESTURES:
            result = results.get(gname, "not tested")
            symbol = "✓" if result == "pass" else "✗"
            print(f"    {symbol} {gname}: {result}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Saarathi Gesture Calibration — Test your gestures interactively"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_calibration(camera_index=args.camera)


if __name__ == "__main__":
    main()

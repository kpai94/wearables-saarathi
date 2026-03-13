#!/usr/bin/env python3
"""Saarathi Gesture Control — Main Entry Point.

Run this script to start the real-time gesture control pipeline.

Usage:
    python scripts/run_gesture_control.py [--config CONFIG_PATH] [--no-actions] [--camera CAMERA_INDEX]

Controls:
    q — Quit
    p — Pause / resume gesture detection
    l — Toggle latency display
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.inference.pipeline import GestureControlPipeline
from src.actions.macos import is_macos, check_accessibility_permissions


def setup_logging(verbose: bool = False):
    """Configure logging for the application."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def print_banner():
    """Print the startup banner."""
    print()
    print("=" * 55)
    print("  सारथि  SAARATHI — Gesture-Based Device Control")
    print("=" * 55)
    print()
    print("  Controls:")
    print("    q — Quit")
    print("    p — Pause / resume gesture detection")
    print("    l — Toggle latency display")
    print()
    print("  Gestures:")
    print("    ✋ Open Palm    → Play/Pause")
    print("    ✊ Fist         → Mute toggle")
    print("    ☝️  Point Up     → Scroll Up")
    print("    👇 Point Down   → Scroll Down")
    print("    ✌️  Peace (V)    → Next Slide")
    print("    🤟 Three        → Previous Slide")
    print("    👍 Thumbs Up    → Volume Up")
    print("    🤏 Pinch        → Click")
    print()
    print("-" * 55)
    print()


def check_permissions():
    """Check for required OS permissions."""
    if is_macos():
        if not check_accessibility_permissions():
            print("⚠️  WARNING: Accessibility permissions may not be granted.")
            print("   Go to: System Settings → Privacy & Security → Accessibility")
            print("   Add your terminal app to enable key simulation.")
            print()


def main():
    parser = argparse.ArgumentParser(
        description="Saarathi Gesture Control — Control your computer with hand gestures"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to gesture config YAML file (default: config/gestures.yaml)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    parser.add_argument(
        "--no-actions",
        action="store_true",
        help="Disable OS action dispatch (gesture detection only)",
    )
    parser.add_argument(
        "--no-latency",
        action="store_true",
        help="Hide latency display",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose/debug logging",
    )

    args = parser.parse_args()

    setup_logging(verbose=args.verbose)
    print_banner()
    check_permissions()

    pipeline = GestureControlPipeline(
        config_path=args.config,
        camera_index=args.camera,
        show_overlay=True,
        show_latency=not args.no_latency,
        dispatch_actions=not args.no_actions,
    )

    pipeline.run()


if __name__ == "__main__":
    main()

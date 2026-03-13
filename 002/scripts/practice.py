#!/usr/bin/env python3
"""Fingerspelling practice mode.

Shows you words to spell letter-by-letter and scores your accuracy.
Great for practicing ASL fingerspelling while testing the model.

Usage:
    python scripts/practice.py
    python scripts/practice.py --difficulty hard
    python scripts/practice.py --custom "HELLO,WORLD,PYTHON"
"""

import argparse
import logging
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.capture.webcam import WebcamCapture
from src.capture.landmarks import HandLandmarkExtractor
from src.preprocessing.normalize import LandmarkNormalizer
from src.preprocessing.features import FeatureExtractor
from src.models.mlp import FingerspellingMLP
from src.inference.stabilizer import LetterStabilizer
from src.utils.config import MODELS_DIR, load_config, IDX_TO_LABEL

logger = logging.getLogger(__name__)

# ── Word lists by difficulty ─────────────────────────────────────────

WORDS_EASY = [
    "HI", "NO", "OK", "UP", "GO", "YES", "BYE", "CAT", "DOG", "SUN",
]

WORDS_MEDIUM = [
    "HELLO", "WATER", "HELP", "NAME", "THANK", "FOOD", "HOME",
    "PHONE", "BOOK", "COOL", "MUSIC", "HAPPY",
]

WORDS_HARD = [
    "DOCTOR", "PLEASE", "AIRPORT", "SCHOOL", "FRIEND",
    "MEDICINE", "COMPUTER", "LANGUAGE", "PRACTICE", "AWESOME",
]

DIFFICULTY_MAP = {
    "easy": WORDS_EASY,
    "medium": WORDS_MEDIUM,
    "hard": WORDS_HARD,
    "mixed": WORDS_EASY + WORDS_MEDIUM + WORDS_HARD,
}

# ── Colors (BGR) ─────────────────────────────────────────────────────

BLACK = (30, 30, 30)
WHITE = (255, 255, 255)
GREEN = (0, 230, 118)
RED = (80, 80, 255)
AMBER = (0, 200, 255)
GREY = (160, 160, 160)
CYAN = (230, 200, 100)
DARK_GREEN = (0, 160, 80)


class PracticeSession:
    """Interactive fingerspelling practice."""

    def __init__(
        self,
        words: list[str],
        model_path: str | Path | None = None,
        camera_index: int = 0,
        num_rounds: int = 5,
    ):
        config = load_config()

        self.webcam = WebcamCapture(camera_index=camera_index)
        self.extractor = HandLandmarkExtractor()
        self.normalizer = LandmarkNormalizer()
        self.feature_extractor = FeatureExtractor()

        if model_path is None:
            model_path = MODELS_DIR / "best_model.pt"
        self.model = FingerspellingMLP.load(model_path)

        stab_cfg = config["stabilizer"]
        self.stabilizer = LetterStabilizer(
            confidence_threshold=stab_cfg["confidence_threshold"],
            hold_frames=max(stab_cfg["hold_frames"] - 2, 5),  # Slightly faster for practice
            transition_threshold=stab_cfg["transition_threshold"],
            word_pause_frames=stab_cfg["word_pause_frames"],
        )

        self.words = words
        self.num_rounds = min(num_rounds, len(words))

        # Session stats
        self.results: list[dict] = []

    def run(self):
        """Run the full practice session."""
        window = "Saarathi Practice"

        if not self.webcam.open():
            print("  ERROR: Cannot open webcam")
            return

        # Pick words for this session
        round_words = random.sample(self.words, self.num_rounds)

        print()
        print("=" * 50)
        print("  सारथि  SAARATHI — Fingerspelling Practice")
        print("=" * 50)
        print(f"  Words: {self.num_rounds}")
        print(f"  Controls: 'n' skip word | 'r' retry letter | 'q' quit")
        print()

        try:
            for round_idx, word in enumerate(round_words):
                result = self._practice_word(window, word, round_idx, len(round_words))
                if result is None:
                    break  # User quit
                self.results.append(result)
        finally:
            self.webcam.release()
            self.extractor.close()
            cv2.destroyAllWindows()

        self._print_summary()

    def _practice_word(
        self, window: str, word: str, round_idx: int, total_rounds: int
    ) -> dict | None:
        """Practice spelling a single word.

        Returns result dict or None if user quit.
        """
        letters = list(word)
        current_letter_idx = 0
        letter_results = []
        attempts_per_letter: dict[int, int] = {}

        # Show countdown before starting
        self._show_countdown(window, word, round_idx, total_rounds)

        while current_letter_idx < len(letters):
            target_letter = letters[current_letter_idx]
            attempts_per_letter.setdefault(current_letter_idx, 0)
            attempts_per_letter[current_letter_idx] += 1

            result = self._detect_letter(
                window, word, current_letter_idx, round_idx, total_rounds,
                letter_results,
            )

            if result == "quit":
                return None
            elif result == "skip_word":
                # Mark remaining letters as missed
                for i in range(current_letter_idx, len(letters)):
                    letter_results.append({
                        "target": letters[i],
                        "detected": None,
                        "correct": False,
                        "skipped": True,
                    })
                break
            elif result == "retry":
                continue  # Retry same letter
            else:
                detected_letter, correct = result
                letter_results.append({
                    "target": target_letter,
                    "detected": detected_letter,
                    "correct": correct,
                    "skipped": False,
                })

                # Show brief feedback
                self._show_feedback(window, correct, target_letter, detected_letter)

                current_letter_idx += 1

        # Word complete — show result
        correct_count = sum(1 for lr in letter_results if lr["correct"])
        word_correct = correct_count == len(letters)
        self._show_word_result(window, word, letter_results, word_correct)

        return {
            "word": word,
            "letter_results": letter_results,
            "correct_count": correct_count,
            "total_letters": len(letters),
            "word_correct": word_correct,
        }

    def _detect_letter(
        self, window: str, word: str, letter_idx: int,
        round_idx: int, total_rounds: int,
        previous_results: list[dict],
    ) -> str | tuple[str, bool]:
        """Wait for the user to sign a specific letter.

        Returns:
            "quit", "skip_word", "retry",
            or (detected_letter, is_correct)
        """
        target = word[letter_idx]
        self.stabilizer.reset()

        # Track time for timeout
        start_time = time.time()
        timeout_sec = 10.0  # 10 seconds per letter

        while True:
            success, frame = self.webcam.read()
            if not success or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Extract + predict
            hand_result = self.extractor.extract(frame)
            predicted_letter = None
            confidence = 0.0

            if hand_result.detected and hand_result.landmarks is not None:
                self.extractor.draw_landmarks(frame, hand_result)
                normalized = self.normalizer.normalize(
                    hand_result.landmarks, hand_result.handedness
                )
                features = self.feature_extractor.extract(normalized)
                predicted_letter, confidence, _ = self.model.predict(features)

            # Run stabilizer
            emitted, _ = self.stabilizer.update(
                predicted_letter, confidence, hand_result.detected
            )

            # ── Draw overlay ──

            # Top bar: round info + word progress
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 90), BLACK, -1)
            cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

            # Round counter
            cv2.putText(
                frame, f"Word {round_idx + 1}/{total_rounds}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1,
            )

            # Word with letter highlighting
            x_offset = 10
            for i, ch in enumerate(word):
                if i < letter_idx:
                    # Already done
                    was_correct = previous_results[i]["correct"] if i < len(previous_results) else False
                    color = GREEN if was_correct else RED
                elif i == letter_idx:
                    color = AMBER  # Current target
                else:
                    color = GREY  # Upcoming

                cv2.putText(
                    frame, ch,
                    (x_offset, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                    color, 3,
                )
                # Underline current letter
                if i == letter_idx:
                    text_size = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0]
                    cv2.line(
                        frame,
                        (x_offset, 72),
                        (x_offset + text_size[0], 72),
                        AMBER, 3,
                    )
                x_offset += 50

            # Current prediction indicator (right side)
            if predicted_letter:
                pred_color = GREEN if predicted_letter == target else WHITE
                cv2.putText(
                    frame, predicted_letter,
                    (w - 80, 65), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                    pred_color, 3,
                )
                # Confidence bar
                bar_w = int(120 * confidence)
                bar_color = GREEN if confidence >= 0.8 else AMBER
                cv2.rectangle(frame, (w - 160, 75), (w - 160 + bar_w, 85), bar_color, -1)

            # Bottom: instruction
            overlay2 = frame.copy()
            cv2.rectangle(overlay2, (0, h - 50), (w, h), BLACK, -1)
            cv2.addWeighted(overlay2, 0.8, frame, 0.2, 0, frame)

            elapsed = time.time() - start_time
            remaining = max(0, timeout_sec - elapsed)

            hint = f'Show letter "{target}"  |  {remaining:.0f}s  |  n=skip  r=retry  q=quit'
            cv2.putText(
                frame, hint,
                (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1,
            )

            # Timer bar
            timer_frac = remaining / timeout_sec
            timer_w = int((w - 20) * timer_frac)
            timer_color = GREEN if timer_frac > 0.3 else RED
            cv2.rectangle(frame, (10, h - 8), (10 + timer_w, h - 2), timer_color, -1)

            cv2.imshow(window, frame)

            # ── Check for letter emission ──
            if emitted is not None:
                is_correct = emitted == target
                return (emitted, is_correct)

            # Timeout
            if elapsed >= timeout_sec:
                return (None, False)

            # Key handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return "quit"
            elif key == ord("n"):
                return "skip_word"
            elif key == ord("r"):
                return "retry"

    def _show_countdown(
        self, window: str, word: str, round_idx: int, total_rounds: int
    ):
        """3-2-1 countdown before a word starts."""
        for count in [3, 2, 1]:
            for _ in range(10):  # ~0.33 sec per count
                success, frame = self.webcam.read()
                if not success or frame is None:
                    continue
                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape

                # Darken frame
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), BLACK, -1)
                cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

                # Word preview
                cv2.putText(
                    frame, f"Word {round_idx + 1}/{total_rounds}",
                    (w // 2 - 80, h // 2 - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 1,
                )
                cv2.putText(
                    frame, word,
                    (w // 2 - len(word) * 20, h // 2 - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, WHITE, 3,
                )

                # Countdown number
                cv2.putText(
                    frame, str(count),
                    (w // 2 - 20, h // 2 + 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.5, AMBER, 4,
                )

                cv2.putText(
                    frame, "Get ready to spell!",
                    (w // 2 - 120, h // 2 + 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, CYAN, 1,
                )

                cv2.imshow(window, frame)
                cv2.waitKey(33)

    def _show_feedback(
        self, window: str, correct: bool, target: str, detected: str | None
    ):
        """Brief flash showing correct/incorrect."""
        color = GREEN if correct else RED
        text = "Correct!" if correct else f"Expected {target}, got {detected or '?'}"

        for _ in range(15):  # ~0.5 sec
            success, frame = self.webcam.read()
            if not success or frame is None:
                continue
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Flash border
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 8)

            # Feedback text
            cv2.putText(
                frame, text,
                (w // 2 - 150, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2,
            )

            cv2.imshow(window, frame)
            cv2.waitKey(33)

    def _show_word_result(
        self, window: str, word: str, letter_results: list[dict], word_correct: bool
    ):
        """Show the result for a completed word."""
        color = GREEN if word_correct else AMBER

        for _ in range(60):  # ~2 sec
            success, frame = self.webcam.read()
            if not success or frame is None:
                continue
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Dark overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), BLACK, -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

            # Word with color-coded letters
            x_offset = w // 2 - len(word) * 25
            for i, lr in enumerate(letter_results):
                ch = lr["target"]
                lc = GREEN if lr["correct"] else RED
                cv2.putText(
                    frame, ch,
                    (x_offset, h // 2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, lc, 3,
                )
                x_offset += 50

            # Score
            correct_count = sum(1 for lr in letter_results if lr["correct"])
            score_text = f"{correct_count}/{len(letter_results)} letters correct"
            verdict = "Perfect!" if word_correct else "Keep practicing!"
            cv2.putText(
                frame, score_text,
                (w // 2 - 120, h // 2 + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 1,
            )
            cv2.putText(
                frame, verdict,
                (w // 2 - 100, h // 2 + 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
            )

            cv2.imshow(window, frame)
            key = cv2.waitKey(33) & 0xFF
            if key == ord(" ") or key == 13:  # Space or Enter to continue
                break

    def _print_summary(self):
        """Print end-of-session summary."""
        if not self.results:
            return

        print()
        print("=" * 50)
        print("  Practice Session Results")
        print("=" * 50)

        total_letters = 0
        total_correct = 0
        words_perfect = 0

        for result in self.results:
            word = result["word"]
            cc = result["correct_count"]
            tl = result["total_letters"]
            perfect = result["word_correct"]

            total_letters += tl
            total_correct += cc
            if perfect:
                words_perfect += 1

            status = "PERFECT" if perfect else f"{cc}/{tl}"
            icon = "+" if perfect else "-"

            # Show letter-by-letter breakdown
            breakdown = ""
            for lr in result["letter_results"]:
                if lr["correct"]:
                    breakdown += lr["target"]
                elif lr.get("skipped"):
                    breakdown += "."
                else:
                    breakdown += f"({lr.get('detected', '?')})"

            print(f"  {icon} {word:12s}  {status:8s}  [{breakdown}]")

        print()
        print(f"  Words perfect: {words_perfect}/{len(self.results)}")
        print(f"  Letters correct: {total_correct}/{total_letters} ({total_correct/max(total_letters,1):.0%})")

        # Find troublesome letters
        letter_stats: dict[str, dict] = {}
        for result in self.results:
            for lr in result["letter_results"]:
                t = lr["target"]
                letter_stats.setdefault(t, {"correct": 0, "total": 0})
                letter_stats[t]["total"] += 1
                if lr["correct"]:
                    letter_stats[t]["correct"] += 1

        trouble = [
            (letter, s["correct"], s["total"])
            for letter, s in letter_stats.items()
            if s["correct"] < s["total"]
        ]
        if trouble:
            trouble.sort(key=lambda x: x[1] / max(x[2], 1))
            print()
            print("  Letters to practice more:")
            for letter, correct, total in trouble[:5]:
                print(f"    {letter}: {correct}/{total} ({correct/total:.0%})")

        print()


def main():
    parser = argparse.ArgumentParser(description="Fingerspelling Practice")
    parser.add_argument(
        "--difficulty", choices=["easy", "medium", "hard", "mixed"],
        default="mixed", help="Word difficulty (default: mixed)",
    )
    parser.add_argument(
        "--rounds", type=int, default=5, help="Number of words (default: 5)",
    )
    parser.add_argument(
        "--custom", type=str, default=None,
        help="Comma-separated custom words (e.g. 'HELLO,WORLD')",
    )
    parser.add_argument(
        "--model", type=str, default=None, help="Path to model file",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.custom:
        words = [w.strip().upper() for w in args.custom.split(",")]
    else:
        words = DIFFICULTY_MAP[args.difficulty]

    session = PracticeSession(
        words=words,
        model_path=args.model,
        camera_index=args.camera,
        num_rounds=args.rounds,
    )
    session.run()


if __name__ == "__main__":
    main()

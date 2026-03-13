"""Real-time fingerspelling recognition pipeline.

Integrates all components:
    Camera → Landmarks → Normalize → Gesture Check → Features → MLP
          → Stabilizer → Word Buffer → TTS

Gesture support:
    Thumbs-up (quick hold)  → word boundary (commit current word)
    Thumbs-up (long hold)   → sentence end (commit + announce full sentence)

Provides an OpenCV overlay for visual feedback.
"""

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from src.capture.webcam import WebcamCapture
from src.capture.landmarks import HandLandmarkExtractor
from src.preprocessing.normalize import LandmarkNormalizer
from src.preprocessing.features import FeatureExtractor
from src.models.mlp import FingerspellingMLP
from src.inference.stabilizer import LetterStabilizer
from src.inference.word_buffer import WordBuffer
from src.inference.gestures import (
    GestureDetector, GestureTracker, GestureType, GestureCommand,
)
from src.utils.timing import LatencyTracker
from src.utils.tts import Speaker
from src.utils.config import (
    MODELS_DIR, load_config, IDX_TO_LABEL, LABELS,
)

logger = logging.getLogger(__name__)

# Display colors (BGR)
COLOR_BG = (30, 30, 30)
COLOR_TEXT = (255, 255, 255)
COLOR_LETTER = (0, 200, 255)      # Amber for predicted letter
COLOR_CONFIRMED = (0, 255, 128)    # Green for confirmed letter
COLOR_WORD = (255, 200, 100)       # Light blue for word buffer
COLOR_STATE = (180, 180, 180)      # Grey for state info
COLOR_LATENCY = (128, 128, 128)    # Dark grey for latency
COLOR_BAR_FG = (0, 200, 255)       # Confidence bar fill
COLOR_BAR_BG = (60, 60, 60)       # Confidence bar background
COLOR_GESTURE = (0, 180, 255)      # Orange for gesture indicator


class FingerspellingPipeline:
    """Full real-time fingerspelling recognition pipeline."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        config_path: str | Path | None = None,
        camera_index: int = 0,
        source: str | None = None,
    ):
        """Initialize the pipeline.

        Args:
            model_path: Path to trained .pt model file.
            config_path: Optional YAML config path.
            camera_index: Camera device index.
            source: Video file or stream URL (overrides camera_index).
        """
        self.config = load_config(config_path)

        # Initialize components
        self.webcam = WebcamCapture(camera_index=camera_index)
        self.extractor = HandLandmarkExtractor()
        self.normalizer = LandmarkNormalizer()
        self.feature_extractor = FeatureExtractor()

        # Load model
        if model_path is None:
            model_path = MODELS_DIR / "best_model.pt"
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Train a model first with: python scripts/train_mlp.py"
            )
        self.model = FingerspellingMLP.load(model_path)
        logger.info(f"Model loaded from {model_path}")

        # Stabilizer + buffer
        stab_cfg = self.config["stabilizer"]
        self.stabilizer = LetterStabilizer(
            confidence_threshold=stab_cfg["confidence_threshold"],
            hold_frames=stab_cfg["hold_frames"],
            transition_threshold=stab_cfg["transition_threshold"],
            word_pause_frames=stab_cfg["word_pause_frames"],
        )
        self.word_buffer = WordBuffer()

        # Gesture detection
        gesture_cfg = self.config.get("gestures", {})
        self.gestures_enabled = gesture_cfg.get("enabled", False)
        if self.gestures_enabled:
            tu_cfg = gesture_cfg.get("thumbs_up", {})
            self.gesture_detector = GestureDetector(
                thumb_curl_min=tu_cfg.get("thumb_curl_min", 0.65),
                finger_curl_max=tu_cfg.get("finger_curl_max", 0.50),
                thumb_above_offset=tu_cfg.get("thumb_above_offset", 0.2),
            )
            self.gesture_tracker = GestureTracker(
                word_boundary_frames=tu_cfg.get("word_boundary_frames", 10),
                sentence_end_frames=tu_cfg.get("sentence_end_frames", 36),
            )
            logger.info("Gesture detection enabled (thumbs-up for word/sentence)")
        else:
            self.gesture_detector = None
            self.gesture_tracker = None

        # TTS (text-to-speech)
        tts_cfg = self.config.get("tts", {})
        self.tts_enabled = tts_cfg.get("enabled", False)
        if self.tts_enabled:
            self.speaker = Speaker(
                speak_letters=tts_cfg.get("speak_letters", False),
                speak_words=tts_cfg.get("speak_words", True),
                voice=tts_cfg.get("voice"),
                rate=tts_cfg.get("rate", 200),
            )
            self.speak_sentences = tts_cfg.get("speak_sentences", True)
            logger.info("TTS enabled")
        else:
            self.speaker = None
            self.speak_sentences = False

        # Track last gesture command for overlay display
        self._last_gesture_command = GestureCommand.NONE
        self._gesture_display_frames = 0

        # Sentence history (for display after sentence-end gesture)
        self._last_sentence = ""

        # Timing
        self.timer = LatencyTracker(
            stages=["capture", "landmarks", "preprocess", "gesture", "inference", "stabilize", "total"]
        )

        # Video source
        self.source = source

    def run(self):
        """Run the real-time recognition loop."""
        window_name = "Saarathi Fingerspelling"

        if self.source:
            self.webcam = WebcamCapture(camera_index=0)
            self.webcam._cap = cv2.VideoCapture(self.source)
            if not self.webcam._cap.isOpened():
                raise RuntimeError(f"Cannot open video source: {self.source}")
            logger.info(f"Using video source: {self.source}")
        elif not self.webcam.open():
            raise RuntimeError("Cannot open webcam")

        print()
        print("=" * 50)
        print("  सारथि  SAARATHI — Fingerspelling")
        print("=" * 50)
        print("  Controls:")
        print("    q        — Quit")
        print("    c        — Clear current word")
        print("    x        — Clear all text")
        print("    SPACE    — Manual space (word boundary)")
        print("    BACKSPACE — Delete last letter")
        if self.gestures_enabled:
            print()
            print("  Gestures:")
            print("    Thumbs-up (quick)  — Word boundary")
            print("    Thumbs-up (hold)   — Sentence end + announce")
        print()

        try:
            while True:
                t_total_start = time.perf_counter()

                # 1. Capture
                t0 = time.perf_counter()
                success, frame = self.webcam.read()
                if not success or frame is None:
                    if self.source:
                        break  # End of video
                    continue
                frame = cv2.flip(frame, 1)
                self.timer.record("capture", time.perf_counter() - t0)

                # 2. Landmark extraction
                t0 = time.perf_counter()
                hand_result = self.extractor.extract(frame)
                self.timer.record("landmarks", time.perf_counter() - t0)

                # 3. Preprocessing + Gesture Check + Features + Inference
                predicted_letter = None
                confidence = 0.0
                all_probs = None
                gesture_command = GestureCommand.NONE
                gesture_type = GestureType.NONE

                if hand_result.detected and hand_result.landmarks is not None:
                    t0 = time.perf_counter()
                    normalized = self.normalizer.normalize(
                        hand_result.landmarks, hand_result.handedness
                    )
                    self.timer.record("preprocess", time.perf_counter() - t0)

                    # 3a. Check for gestures BEFORE running the letter classifier
                    if self.gestures_enabled and self.gesture_detector is not None:
                        t0 = time.perf_counter()
                        gesture_type = self.gesture_detector.detect(normalized)
                        gesture_command = self.gesture_tracker.update(gesture_type)
                        self.timer.record("gesture", time.perf_counter() - t0)

                    # 3b. Only run letter classification if NO gesture is active
                    if gesture_type == GestureType.NONE:
                        features = self.feature_extractor.extract(normalized)

                        t0 = time.perf_counter()
                        predicted_letter, confidence, all_probs = self.model.predict(features)
                        self.timer.record("inference", time.perf_counter() - t0)
                else:
                    # No hand detected — update gesture tracker to reset hold
                    if self.gestures_enabled and self.gesture_tracker is not None:
                        self.gesture_tracker.update(GestureType.NONE)

                # 4. Handle gesture commands (takes priority over letter stabilization)
                if gesture_command == GestureCommand.SENTENCE_END:
                    # Commit everything and announce the full sentence
                    sentence = self.word_buffer.finalize_sentence()
                    self.stabilizer.on_gesture_command()
                    if sentence:
                        logger.info(f"SENTENCE: {sentence}")
                        self._last_sentence = sentence
                        self._gesture_display_frames = 60  # Show for ~2s
                        if self.speaker and self.speak_sentences:
                            self.speaker.say_text(sentence)
                    self._last_gesture_command = GestureCommand.SENTENCE_END

                elif gesture_command == GestureCommand.WORD_BOUNDARY:
                    # Commit the current word
                    self.word_buffer.add_space()
                    self.stabilizer.on_gesture_command()
                    word = self.word_buffer.completed_words[-1] if self.word_buffer.completed_words else ""
                    if word:
                        logger.info(f"WORD (gesture): {word}")
                        if self.speaker and self.speaker.speak_words:
                            self.speaker.say_word(word)
                    self._last_gesture_command = GestureCommand.WORD_BOUNDARY
                    self._gesture_display_frames = 30  # Show for ~1s

                else:
                    # 5. Normal letter stabilization (no gesture active)
                    t0 = time.perf_counter()
                    emitted, emit_space = self.stabilizer.update(
                        predicted_letter, confidence, hand_result.detected
                    )
                    self.timer.record("stabilize", time.perf_counter() - t0)

                    # 6. Buffer update
                    if emitted:
                        self.word_buffer.add_letter(emitted)
                        logger.info(f"LETTER: {emitted}")
                        if self.speaker:
                            self.speaker.say_letter(emitted)

                    # When gestures are enabled, IGNORE the auto-space from
                    # the stabilizer's word_pause_frames timeout. Word/sentence
                    # boundaries are controlled exclusively by thumbs-up.
                    if emit_space and not self.gestures_enabled:
                        self.word_buffer.add_space()
                        logger.info("SPACE")
                        word = self.word_buffer.completed_words[-1] if self.word_buffer.completed_words else ""
                        if word and self.speaker and self.speaker.speak_words:
                            self.speaker.say_word(word)

                # Decay gesture display counter
                if self._gesture_display_frames > 0:
                    self._gesture_display_frames -= 1

                self.timer.record("total", time.perf_counter() - t_total_start)

                # 7. Draw overlay
                self._draw_overlay(
                    frame, hand_result, predicted_letter, confidence, all_probs,
                    gesture_type=gesture_type,
                )

                cv2.imshow(window_name, frame)

                # Key handling
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    self.word_buffer.clear()
                elif key == ord("x"):
                    self.word_buffer.clear_all()
                    self.stabilizer.reset()
                    if self.gesture_tracker:
                        self.gesture_tracker.reset()
                    self._last_sentence = ""
                    self._gesture_display_frames = 0
                elif key == ord(" "):
                    self.word_buffer.add_space()
                elif key == 8:  # Backspace
                    self.word_buffer.backspace()

        finally:
            self.webcam.release()
            self.extractor.close()
            if self.speaker:
                self.speaker.flush()
            cv2.destroyAllWindows()

    def _draw_overlay(
        self,
        frame: np.ndarray,
        hand_result,
        predicted_letter: str | None,
        confidence: float,
        all_probs: np.ndarray | None,
        gesture_type: GestureType = GestureType.NONE,
    ):
        """Draw the visual overlay on the frame."""
        h, w, _ = frame.shape

        # Draw hand landmarks
        if hand_result.detected:
            self.extractor.draw_landmarks(frame, hand_result)

        # Top bar — current prediction or gesture
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), COLOR_BG, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        if gesture_type == GestureType.THUMBS_UP:
            # Show thumbs-up indicator instead of letter
            cv2.putText(
                frame, "Thumbs Up",
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                COLOR_GESTURE, 3,
            )
            # Show hold progress
            if self.gesture_tracker:
                gs = self.gesture_tracker.status
                hold = gs["hold"]
                word_target = self.gesture_tracker.word_boundary_frames
                sent_target = self.gesture_tracker.sentence_end_frames

                # Progress bar toward word boundary / sentence end
                bar_x, bar_y, bar_w, bar_h = 15, 65, 250, 10
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), COLOR_BAR_BG, -1)

                # Word boundary marker
                word_x = bar_x + int(bar_w * min(word_target / sent_target, 1.0))
                cv2.line(frame, (word_x, bar_y - 2), (word_x, bar_y + bar_h + 2), COLOR_TEXT, 1)

                # Fill
                fill_frac = min(hold / sent_target, 1.0)
                fill_w = int(bar_w * fill_frac)
                fill_color = COLOR_CONFIRMED if gs["sentence_end_emitted"] else (
                    COLOR_GESTURE if gs["word_boundary_emitted"] else COLOR_BAR_FG
                )
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fill_color, -1)

                # Labels
                label = "SENTENCE" if gs["sentence_end_emitted"] else (
                    "WORD" if gs["word_boundary_emitted"] else "hold..."
                )
                cv2.putText(
                    frame, label,
                    (bar_x + bar_w + 10, bar_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    COLOR_TEXT, 1,
                )

        elif predicted_letter:
            # Large predicted letter
            cv2.putText(
                frame, predicted_letter,
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0,
                COLOR_LETTER, 3,
            )

            # Confidence bar
            bar_x, bar_y, bar_w, bar_h = 80, 20, 200, 20
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), COLOR_BAR_BG, -1)
            fill_w = int(bar_w * confidence)
            bar_color = COLOR_CONFIRMED if confidence >= self.stabilizer.confidence_threshold else COLOR_BAR_FG
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
            cv2.putText(
                frame, f"{confidence:.0%}",
                (bar_x + bar_w + 10, bar_y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                COLOR_TEXT, 1,
            )

            # State indicator
            status = self.stabilizer.status
            state_text = f"State: {status['state']}"
            if status["candidate"]:
                state_text += f" ({status['candidate']}: {status['hold']}f)"
            cv2.putText(
                frame, state_text,
                (80, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                COLOR_STATE, 1,
            )
        else:
            cv2.putText(
                frame, "No hand detected",
                (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                COLOR_STATE, 1,
            )

        # Bottom bar — word buffer + sentence announcement
        bottom_height = 100 if self._gesture_display_frames > 0 else 80
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, h - bottom_height), (w, h), COLOR_BG, -1)
        cv2.addWeighted(overlay2, 0.75, frame, 0.25, 0, frame)

        # Show sentence announcement if active
        if self._gesture_display_frames > 0 and self._last_sentence:
            # Announced sentence (prominent)
            cv2.putText(
                frame, self._last_sentence,
                (15, h - 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                COLOR_CONFIRMED, 2,
            )
            label = "Announced:" if self._last_gesture_command == GestureCommand.SENTENCE_END else "Word:"
            cv2.putText(
                frame, label,
                (15, h - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                COLOR_STATE, 1,
            )

        display_text = self.word_buffer.display_text
        cv2.putText(
            frame, display_text,
            (15, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
            COLOR_WORD, 2,
        )

        # Completed words (smaller, above the current line)
        if self.word_buffer.completed_words:
            completed = " ".join(self.word_buffer.completed_words)
            cv2.putText(
                frame, completed,
                (15, h - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                COLOR_STATE, 1,
            )

        # Top-right: latency
        latency_report = self.timer.get_summary()
        if latency_report:
            y_offset = 15
            for line in latency_report.split("\n"):
                cv2.putText(
                    frame, line.strip(),
                    (w - 280, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                    COLOR_LATENCY, 1,
                )
                y_offset += 14

        # Top 5 predictions mini-bar (right side)
        if all_probs is not None:
            top5_idx = np.argsort(all_probs)[-5:][::-1]
            y_start = 100
            for i, idx in enumerate(top5_idx):
                letter = IDX_TO_LABEL[idx]
                prob = all_probs[idx]
                bar_w = int(100 * prob)

                y = y_start + i * 20
                cv2.rectangle(frame, (w - 140, y), (w - 140 + bar_w, y + 14), COLOR_BAR_FG, -1)
                cv2.putText(
                    frame, f"{letter} {prob:.0%}",
                    (w - 160, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    COLOR_TEXT, 1,
                )

"""Real-time gesture control pipeline.

Wires together all stages: webcam → landmarks → finger state →
gesture matching → stabilization → action dispatch, with an
OpenCV overlay for visual feedback and latency tracking.
"""

import logging
import time

import cv2
import numpy as np

from src.capture.webcam import WebcamCapture
from src.capture.landmarks import HandLandmarkExtractor
from src.gestures.finger_state import FingerStateCalculator
from src.gestures.gesture_matcher import GestureMatcher
from src.gestures.stabilizer import GestureStabilizer
from src.actions.dispatcher import ActionDispatcher
from src.utils.timing import LatencyTracker
from src.utils.config import load_config, get_gesture_config

logger = logging.getLogger(__name__)


# --- Overlay colors ---
COLOR_BG = (30, 30, 30)
COLOR_TEXT = (255, 255, 255)
COLOR_GESTURE = (0, 255, 128)
COLOR_ACTION = (0, 200, 255)
COLOR_COOLDOWN = (100, 100, 100)
COLOR_NO_HAND = (80, 80, 200)
COLOR_PAUSED = (0, 0, 200)


class GestureControlPipeline:
    """Full real-time gesture control pipeline with visual feedback."""

    def __init__(
        self,
        config_path: str | None = None,
        camera_index: int = 0,
        show_overlay: bool = True,
        show_latency: bool = True,
        dispatch_actions: bool = True,
        window_name: str = "Saarathi Gesture Control",
    ):
        """Initialize the pipeline.

        Args:
            config_path: Path to YAML config. None for defaults.
            camera_index: Camera device index.
            show_overlay: Show the OpenCV window with visual feedback.
            show_latency: Show latency information on the overlay.
            dispatch_actions: Actually execute OS actions (False for testing).
            window_name: Name of the OpenCV display window.
        """
        self.config = load_config(config_path)
        self.gesture_config = get_gesture_config(self.config)
        self.show_overlay = show_overlay
        self.show_latency = show_latency
        self.dispatch_actions = dispatch_actions
        self.window_name = window_name

        # Pipeline components
        self.webcam = WebcamCapture(camera_index=camera_index)
        self.landmark_extractor = HandLandmarkExtractor()
        self.finger_calc = FingerStateCalculator()
        self.gesture_matcher = GestureMatcher()
        self.stabilizer = GestureStabilizer(self.gesture_config)
        self.action_dispatcher = ActionDispatcher(log_actions=True)
        self.latency_tracker = LatencyTracker(report_interval_sec=30.0)

        # Pipeline state
        self._running = False
        self._paused = False
        self._frame_count = 0

    def run(self):
        """Run the main pipeline loop. Press 'q' to quit."""
        logger.info("Starting Saarathi Gesture Control...")
        logger.info(f"Loaded {len(self.gesture_config)} gesture mappings")
        logger.info("Press 'q' to quit, 'p' to pause, 'l' to toggle latency")

        if not self.webcam.open():
            logger.error("Failed to open webcam. Is a camera connected?")
            return

        self._running = True

        try:
            while self._running:
                self._process_frame()
                self._handle_keyboard()
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        finally:
            self._cleanup()

    def _process_frame(self):
        """Process a single frame through the full pipeline."""
        self.latency_tracker.frame_start()

        # Stage 1: Capture
        success, frame = self.webcam.read()
        self.latency_tracker.stage_end("capture")

        if not success or frame is None:
            return

        # Flip frame for mirror/selfie view
        frame = cv2.flip(frame, 1)

        self._frame_count += 1

        # If paused, just show the frame
        if self._paused:
            self._draw_paused(frame)
            self._show_frame(frame)
            self.latency_tracker.frame_end()
            return

        # Stage 2: Landmark extraction
        hand_result = self.landmark_extractor.extract(frame)
        self.latency_tracker.stage_end("landmarks")

        # Draw hand skeleton on frame
        if hand_result.detected:
            self.landmark_extractor.draw_landmarks(frame, hand_result)

        gesture_name = "unknown"
        action = None

        if hand_result.detected and hand_result.landmarks is not None:
            # Stage 3: Finger state calculation
            finger_state = self.finger_calc.calculate(
                hand_result.landmarks, hand_result.handedness
            )
            self.latency_tracker.stage_end("finger_state")

            # Stage 4: Gesture matching
            gesture_name = self.gesture_matcher.match(finger_state)
            self.latency_tracker.stage_end("gesture_match")

            # Stage 5: Stabilization
            action = self.stabilizer.update(gesture_name)
            self.latency_tracker.stage_end("stabilization")

            # Stage 6: Action dispatch
            if action is not None and self.dispatch_actions:
                self.action_dispatcher.dispatch(action)
            self.latency_tracker.stage_end("dispatch")
        else:
            # No hand detected — update stabilizer with "unknown"
            self.latency_tracker.stage_end("finger_state")
            self.latency_tracker.stage_end("gesture_match")
            self.stabilizer.update("unknown")
            self.latency_tracker.stage_end("stabilization")
            self.latency_tracker.stage_end("dispatch")

        self.latency_tracker.frame_end()

        # Draw overlay
        if self.show_overlay:
            self._draw_overlay(
                frame,
                hand_detected=hand_result.detected,
                gesture=gesture_name,
                action=action,
                handedness=hand_result.handedness,
            )

        self._show_frame(frame)

        # Periodic latency report
        if self.latency_tracker.should_report():
            report = self.latency_tracker.report()
            logger.info(report)

    def _draw_overlay(
        self,
        frame: np.ndarray,
        hand_detected: bool,
        gesture: str,
        action: str | None,
        handedness: str | None,
    ):
        """Draw status overlay on the frame."""
        h, w, _ = frame.shape

        # Semi-transparent background bar at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), COLOR_BG, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(
            frame,
            "SAARATHI Gesture Control",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            COLOR_TEXT,
            1,
        )

        # Hand status
        if not hand_detected:
            cv2.putText(
                frame,
                "No hand detected",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                COLOR_NO_HAND,
                1,
            )
        else:
            # Gesture name
            display_gesture = gesture.replace("_", " ").upper()
            color = COLOR_GESTURE if gesture != "unknown" else COLOR_COOLDOWN
            hand_label = f"({handedness})" if handedness else ""
            cv2.putText(
                frame,
                f"Gesture: {display_gesture} {hand_label}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        # Action fired
        if action is not None:
            cv2.putText(
                frame,
                f">> {action.upper()}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                COLOR_ACTION,
                2,
            )

        # Stabilizer status (bottom left)
        status = self.stabilizer.status
        status_text = f"Hold: {status['hold_count']}"
        if status["cooldown"] > 0:
            status_text += f" | CD: {status['cooldown']}"
        cv2.putText(
            frame,
            status_text,
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLOR_COOLDOWN,
            1,
        )

        # Latency display (bottom right)
        if self.show_latency:
            e2e = self.latency_tracker.get_last_e2e()
            latency_text = f"E2E: {e2e:.0f}ms"
            text_size = cv2.getTextSize(
                latency_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            )[0]
            cv2.putText(
                frame,
                latency_text,
                (w - text_size[0] - 10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                COLOR_TEXT,
                1,
            )

        # Action count (bottom center)
        count_text = f"Actions: {self.action_dispatcher.action_count}"
        text_size = cv2.getTextSize(
            count_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
        )[0]
        cv2.putText(
            frame,
            count_text,
            ((w - text_size[0]) // 2, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLOR_TEXT,
            1,
        )

    def _draw_paused(self, frame: np.ndarray):
        """Draw paused indicator on the frame."""
        h, w, _ = frame.shape
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), COLOR_BG, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(
            frame,
            "PAUSED — press 'p' to resume",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            COLOR_PAUSED,
            2,
        )

    def _show_frame(self, frame: np.ndarray):
        """Display the frame in the OpenCV window."""
        if self.show_overlay:
            cv2.imshow(self.window_name, frame)

    def _handle_keyboard(self):
        """Handle keyboard input from the OpenCV window."""
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            self._running = False
        elif key == ord("p"):
            self._paused = not self._paused
            if self._paused:
                self.stabilizer.reset()
                logger.info("Paused gesture detection")
            else:
                logger.info("Resumed gesture detection")
        elif key == ord("l"):
            self.show_latency = not self.show_latency
            logger.info(f"Latency display: {'on' if self.show_latency else 'off'}")

    def _cleanup(self):
        """Release all resources."""
        logger.info(
            f"Shutting down. Processed {self._frame_count} frames, "
            f"dispatched {self.action_dispatcher.action_count} actions."
        )
        self.webcam.release()
        self.landmark_extractor.close()
        cv2.destroyAllWindows()

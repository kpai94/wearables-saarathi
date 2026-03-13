"""Letter stabilization state machine.

Prevents flickering output by requiring letters to be held for
a minimum number of frames before emitting. Tracks transitions
between letters and detects word boundaries.

States:
    IDLE         → No hand / below confidence threshold
    CANDIDATE    → Seeing a letter, counting hold frames
    CONFIRMED    → Letter accepted, waiting for transition
    TRANSITIONING → Between letters, waiting for next
"""

from enum import Enum


class LetterState(Enum):
    IDLE = "idle"
    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"
    TRANSITIONING = "transitioning"


class LetterStabilizer:
    """State machine for stable letter detection.

    Ensures that a letter is only emitted when held with high
    confidence for a minimum number of frames. Detects transitions
    between letters and word boundaries (long pauses).
    """

    def __init__(
        self,
        confidence_threshold: float = 0.80,
        hold_frames: int = 12,
        transition_threshold: int = 5,
        word_pause_frames: int = 45,
    ):
        """Initialize the stabilizer.

        Args:
            confidence_threshold: Minimum softmax probability to consider.
            hold_frames: Frames a letter must be held to emit (~0.4s at 30fps).
            transition_threshold: Frames of low confidence = transition.
            word_pause_frames: Frames of no hand = word boundary (~1.5s at 30fps).
        """
        self.confidence_threshold = confidence_threshold
        self.hold_frames = hold_frames
        self.transition_threshold = transition_threshold
        self.word_pause_frames = word_pause_frames

        # State
        self.state = LetterState.IDLE
        self.candidate_letter: str | None = None
        self.hold_count: int = 0
        self.low_conf_count: int = 0
        self.no_hand_count: int = 0

    def update(
        self, predicted_letter: str | None, confidence: float, hand_detected: bool
    ) -> tuple[str | None, bool]:
        """Process a new frame's prediction.

        Args:
            predicted_letter: The letter with highest probability (or None).
            confidence: The confidence (softmax probability) of the prediction.
            hand_detected: Whether a hand was detected in this frame.

        Returns:
            Tuple of (emitted_letter_or_None, emit_space).
            emitted_letter is the letter to output (or None if nothing to emit).
            emit_space is True if a word boundary was detected.
        """
        emitted_letter = None
        emit_space = False

        # Track no-hand frames for word boundary detection
        if not hand_detected:
            self.no_hand_count += 1
        else:
            self.no_hand_count = 0

        if self.state == LetterState.IDLE:
            if hand_detected and confidence >= self.confidence_threshold:
                self.candidate_letter = predicted_letter
                self.hold_count = 1
                self.state = LetterState.CANDIDATE
            elif self.no_hand_count >= self.word_pause_frames:
                emit_space = True
                self.no_hand_count = 0  # Reset so we don't emit multiple spaces

        elif self.state == LetterState.CANDIDATE:
            if (
                predicted_letter == self.candidate_letter
                and confidence >= self.confidence_threshold
            ):
                self.hold_count += 1
                if self.hold_count >= self.hold_frames:
                    emitted_letter = self.candidate_letter
                    self.state = LetterState.CONFIRMED
                    self.low_conf_count = 0
            else:
                # Changed letter or low confidence — reset
                self.state = LetterState.IDLE
                self.candidate_letter = None
                self.hold_count = 0

        elif self.state == LetterState.CONFIRMED:
            # Wait for the signer to transition away from the current letter
            if confidence < self.confidence_threshold or not hand_detected:
                self.low_conf_count += 1
                if self.low_conf_count >= self.transition_threshold:
                    self.state = LetterState.TRANSITIONING
                    self.low_conf_count = 0
            elif predicted_letter != self.candidate_letter:
                # Switched to a different high-confidence letter
                self.state = LetterState.TRANSITIONING
                self.low_conf_count = 0
            # Stay confirmed while holding the same letter (don't re-emit)

        elif self.state == LetterState.TRANSITIONING:
            if hand_detected and confidence >= self.confidence_threshold:
                self.candidate_letter = predicted_letter
                self.hold_count = 1
                self.state = LetterState.CANDIDATE
            elif self.no_hand_count >= self.word_pause_frames:
                emit_space = True
                self.no_hand_count = 0
                self.state = LetterState.IDLE

        return emitted_letter, emit_space

    def on_gesture_command(self):
        """Called when a gesture command fires (e.g., thumbs-up).

        Resets the letter state machine so that the gesture hold frames
        are not accidentally accumulated as a letter candidate.
        """
        self.state = LetterState.IDLE
        self.candidate_letter = None
        self.hold_count = 0
        self.low_conf_count = 0
        # Don't reset no_hand_count — gesture is not "no hand"

    def reset(self):
        """Reset all state."""
        self.state = LetterState.IDLE
        self.candidate_letter = None
        self.hold_count = 0
        self.low_conf_count = 0
        self.no_hand_count = 0

    @property
    def status(self) -> dict:
        """Current state for debugging/display."""
        return {
            "state": self.state.value,
            "candidate": self.candidate_letter,
            "hold": self.hold_count,
            "low_conf": self.low_conf_count,
            "no_hand": self.no_hand_count,
        }

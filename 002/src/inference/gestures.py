"""Gesture detection from normalized hand landmarks.

Detects command gestures (e.g., thumbs-up) that are NOT ASL letters,
so they can be used as interaction controls without collision.

Currently supported gestures:
    - THUMBS_UP: All fingers curled, thumb extended upward.
      Used for word boundary (quick) and sentence end (long hold).
"""

import logging
from enum import Enum

import numpy as np

from src.capture.landmarks import (
    WRIST,
    THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP,
    INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP,
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP,
    RING_MCP, RING_PIP, RING_DIP, RING_TIP,
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP,
)

logger = logging.getLogger(__name__)


# ── Gesture types ────────────────────────────────────────────────────

class GestureType(Enum):
    NONE = "none"
    THUMBS_UP = "thumbs_up"


class GestureCommand(Enum):
    """Commands emitted by the gesture tracker based on hold duration."""
    NONE = "none"
    WORD_BOUNDARY = "word_boundary"      # Quick thumbs-up → commit word
    SENTENCE_END = "sentence_end"        # Long thumbs-up → commit sentence


# ── Helpers ──────────────────────────────────────────────────────────

def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _curl_ratio(lm: np.ndarray, joints: list[int]) -> float:
    """Curl ratio: tip-to-base distance / sum of segment lengths.

    Extended ≈ 1.0, fully curled ≈ 0.2–0.3.
    """
    tip_to_base = _distance(lm[joints[-1]], lm[joints[0]])
    segment_sum = 0.0
    for i in range(len(joints) - 1):
        segment_sum += _distance(lm[joints[i]], lm[joints[i + 1]])
    if segment_sum < 1e-6:
        return 0.0
    return tip_to_base / segment_sum


# Finger joint chains: [base, ..., tip]
_THUMB_JOINTS = [THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP]
_INDEX_JOINTS = [INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP]
_MIDDLE_JOINTS = [MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP]
_RING_JOINTS = [RING_MCP, RING_PIP, RING_DIP, RING_TIP]
_PINKY_JOINTS = [PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP]


# ── Single-frame gesture classifier ─────────────────────────────────

class GestureDetector:
    """Detects command gestures from normalized hand landmarks.

    This runs BEFORE the letter classifier. If a gesture is detected,
    the frame is treated as a command rather than a letter.
    """

    def __init__(
        self,
        thumb_curl_min: float = 0.65,
        finger_curl_max: float = 0.50,
        thumb_above_offset: float = 0.2,
    ):
        """Initialize the gesture detector.

        Args:
            thumb_curl_min: Minimum curl ratio for the thumb to be
                considered "extended" (default 0.65).
            finger_curl_max: Maximum curl ratio for index/middle/ring/pinky
                to be considered "curled" (default 0.50).
            thumb_above_offset: How far (in normalized coords) the thumb
                tip must be above (lower y) the index MCP to count as
                "pointing up" (default 0.2).
        """
        self.thumb_curl_min = thumb_curl_min
        self.finger_curl_max = finger_curl_max
        self.thumb_above_offset = thumb_above_offset

    def detect(self, normalized_landmarks: np.ndarray) -> GestureType:
        """Classify the current hand pose as a gesture (or NONE).

        Args:
            normalized_landmarks: Shape (21, 3) — wrist-centered,
                scale-normalized, handedness-normalized.

        Returns:
            The detected GestureType.
        """
        lm = normalized_landmarks

        if self._is_thumbs_up(lm):
            return GestureType.THUMBS_UP

        return GestureType.NONE

    # ── Thumbs-up detection ──────────────────────────────────────────

    def _is_thumbs_up(self, lm: np.ndarray) -> bool:
        """Check if the hand pose is a thumbs-up.

        Criteria:
          1. Thumb curl ratio >= thumb_curl_min (thumb extended)
          2. All other fingers curl ratio <= finger_curl_max (fingers curled)
          3. Thumb tip is above (lower y) the index MCP by an offset
        """
        thumb_curl = _curl_ratio(lm, _THUMB_JOINTS)
        index_curl = _curl_ratio(lm, _INDEX_JOINTS)
        middle_curl = _curl_ratio(lm, _MIDDLE_JOINTS)
        ring_curl = _curl_ratio(lm, _RING_JOINTS)
        pinky_curl = _curl_ratio(lm, _PINKY_JOINTS)

        # 1. Thumb must be extended
        if thumb_curl < self.thumb_curl_min:
            return False

        # 2. All other fingers must be curled
        for curl in (index_curl, middle_curl, ring_curl, pinky_curl):
            if curl > self.finger_curl_max:
                return False

        # 3. Thumb tip must be above the index MCP
        #    In normalized coords (wrist = origin), "up" means lower y.
        thumb_tip_y = lm[THUMB_TIP, 1]
        index_mcp_y = lm[INDEX_MCP, 1]
        if thumb_tip_y > index_mcp_y - self.thumb_above_offset:
            return False

        return True


# ── Gesture hold tracker (temporal) ──────────────────────────────────

class GestureTracker:
    """Tracks gesture hold duration and emits commands.

    - Quick thumbs-up (held for `word_boundary_frames`) → WORD_BOUNDARY
    - Long thumbs-up (held for `sentence_end_frames`) → SENTENCE_END

    Only emits once per hold: WORD_BOUNDARY fires first, then
    SENTENCE_END fires if the hold continues. Resets when the gesture
    is released.
    """

    def __init__(
        self,
        word_boundary_frames: int = 10,
        sentence_end_frames: int = 36,
    ):
        """Initialize the gesture tracker.

        Args:
            word_boundary_frames: Frames to hold thumbs-up for word
                boundary (~0.33s at 30fps).
            sentence_end_frames: Frames to hold thumbs-up for sentence
                end (~1.2s at 30fps).
        """
        self.word_boundary_frames = word_boundary_frames
        self.sentence_end_frames = sentence_end_frames

        # State
        self._current_gesture = GestureType.NONE
        self._hold_count = 0
        self._emitted_word_boundary = False
        self._emitted_sentence_end = False

    def update(self, gesture: GestureType) -> GestureCommand:
        """Process a new frame's gesture detection.

        Args:
            gesture: The gesture detected in this frame.

        Returns:
            The command to emit (NONE, WORD_BOUNDARY, or SENTENCE_END).
        """
        if gesture == GestureType.THUMBS_UP:
            if self._current_gesture == GestureType.THUMBS_UP:
                self._hold_count += 1
            else:
                # New gesture started
                self._current_gesture = GestureType.THUMBS_UP
                self._hold_count = 1
                self._emitted_word_boundary = False
                self._emitted_sentence_end = False

            # Check for sentence end first (longer hold)
            if (
                self._hold_count >= self.sentence_end_frames
                and not self._emitted_sentence_end
            ):
                self._emitted_sentence_end = True
                logger.info("GESTURE: Thumbs-up → SENTENCE_END")
                return GestureCommand.SENTENCE_END

            # Check for word boundary (shorter hold)
            if (
                self._hold_count >= self.word_boundary_frames
                and not self._emitted_word_boundary
            ):
                self._emitted_word_boundary = True
                logger.info("GESTURE: Thumbs-up → WORD_BOUNDARY")
                return GestureCommand.WORD_BOUNDARY

        else:
            # Gesture released — reset
            self._current_gesture = GestureType.NONE
            self._hold_count = 0
            self._emitted_word_boundary = False
            self._emitted_sentence_end = False

        return GestureCommand.NONE

    def reset(self):
        """Reset all state."""
        self._current_gesture = GestureType.NONE
        self._hold_count = 0
        self._emitted_word_boundary = False
        self._emitted_sentence_end = False

    @property
    def status(self) -> dict:
        """Current state for debugging/display."""
        return {
            "gesture": self._current_gesture.value,
            "hold": self._hold_count,
            "word_boundary_emitted": self._emitted_word_boundary,
            "sentence_end_emitted": self._emitted_sentence_end,
        }

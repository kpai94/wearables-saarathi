"""Tests for finger state calculation."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.gestures.finger_state import FingerStateCalculator, FingerState


@pytest.fixture
def calculator():
    return FingerStateCalculator()


def _make_landmarks(
    fingers_extended: list[bool],
    handedness: str = "Right",
) -> np.ndarray:
    """Create synthetic landmarks with specified fingers extended/curled.

    This creates a simplified hand where:
    - Wrist is at (0.5, 0.8, 0) — bottom center
    - MCP joints are at y=0.6
    - PIP joints are at y=0.5
    - DIP joints are at y=0.4
    - Extended TIP at y=0.2 (above PIP), curled TIP at y=0.65 (below PIP)
    """
    landmarks = np.zeros((21, 3), dtype=np.float32)

    # Wrist
    landmarks[0] = [0.5, 0.8, 0.0]

    # Thumb (landmarks 1-4)
    # CMC, MCP, IP, TIP
    landmarks[1] = [0.35, 0.7, 0.0]  # CMC
    landmarks[2] = [0.30, 0.6, 0.0]  # MCP
    landmarks[3] = [0.25, 0.5, 0.0]  # IP

    if fingers_extended[0]:  # Thumb extended
        if handedness == "Right":
            landmarks[4] = [0.15, 0.45, 0.0]  # TIP far left (extended for right hand)
        else:
            landmarks[4] = [0.85, 0.45, 0.0]  # TIP far right (extended for left hand)
    else:
        if handedness == "Right":
            landmarks[4] = [0.30, 0.55, 0.0]  # TIP close to IP (curled)
        else:
            landmarks[4] = [0.30, 0.55, 0.0]

    # Finger x-positions
    finger_x = [0.40, 0.50, 0.60, 0.70]  # index, middle, ring, pinky

    for i, (extended, x) in enumerate(zip(fingers_extended[1:], finger_x)):
        base_idx = 5 + i * 4  # MCP index
        landmarks[base_idx] = [x, 0.6, 0.0]      # MCP
        landmarks[base_idx + 1] = [x, 0.5, 0.0]   # PIP
        landmarks[base_idx + 2] = [x, 0.4, 0.0]   # DIP

        if extended:
            landmarks[base_idx + 3] = [x, 0.2, 0.0]   # TIP (above PIP = extended)
        else:
            landmarks[base_idx + 3] = [x, 0.65, 0.0]  # TIP (below PIP = curled)

    return landmarks


class TestFingerExtension:
    """Test individual finger extension detection."""

    def test_all_extended(self, calculator):
        landmarks = _make_landmarks([True, True, True, True, True])
        state = calculator.calculate(landmarks, "Right")

        assert state.thumb is True
        assert state.index is True
        assert state.middle is True
        assert state.ring is True
        assert state.pinky is True
        assert state.extended_count == 5

    def test_all_curled(self, calculator):
        landmarks = _make_landmarks([False, False, False, False, False])
        state = calculator.calculate(landmarks, "Right")

        assert state.thumb is False
        assert state.index is False
        assert state.middle is False
        assert state.ring is False
        assert state.pinky is False
        assert state.extended_count == 0

    def test_index_only(self, calculator):
        landmarks = _make_landmarks([False, True, False, False, False])
        state = calculator.calculate(landmarks, "Right")

        assert state.thumb is False
        assert state.index is True
        assert state.middle is False
        assert state.ring is False
        assert state.pinky is False
        assert state.extended_count == 1

    def test_peace_sign(self, calculator):
        landmarks = _make_landmarks([False, True, True, False, False])
        state = calculator.calculate(landmarks, "Right")

        assert state.fingers_as_int_list == [0, 1, 1, 0, 0]

    def test_three_fingers(self, calculator):
        landmarks = _make_landmarks([False, True, True, True, False])
        state = calculator.calculate(landmarks, "Right")

        assert state.fingers_as_int_list == [0, 1, 1, 1, 0]


class TestFingerStateProperties:
    """Test FingerState dataclass properties."""

    def test_fingers_as_list(self, calculator):
        landmarks = _make_landmarks([True, False, True, False, True])
        state = calculator.calculate(landmarks, "Right")

        assert state.fingers_as_list == [True, False, True, False, True]
        assert state.fingers_as_int_list == [1, 0, 1, 0, 1]

    def test_extended_count(self, calculator):
        landmarks = _make_landmarks([True, True, False, False, False])
        state = calculator.calculate(landmarks, "Right")
        assert state.extended_count == 2

    def test_hand_pointing_up(self, calculator):
        landmarks = _make_landmarks([True, True, True, True, True])
        state = calculator.calculate(landmarks, "Right")
        # All fingers extended with tips above wrist = pointing up
        assert state.hand_pointing == "up"

    def test_pinch_distance_extended(self, calculator):
        landmarks = _make_landmarks([True, True, True, True, True])
        state = calculator.calculate(landmarks, "Right")
        # Thumb and index are spread apart when extended
        assert state.thumb_index_distance > 0.2

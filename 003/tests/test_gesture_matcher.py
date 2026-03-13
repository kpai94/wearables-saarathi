"""Tests for gesture matching."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.gestures.finger_state import FingerState
from src.gestures.gesture_matcher import GestureMatcher


@pytest.fixture
def matcher():
    return GestureMatcher()


def _make_state(
    fingers: list[bool],
    pinch_dist: float = 1.0,
    palm_facing: str = "camera",
    hand_pointing: str = "up",
    wrist_y: float = 0.8,
) -> FingerState:
    """Create a FingerState for testing."""
    return FingerState(
        thumb=fingers[0],
        index=fingers[1],
        middle=fingers[2],
        ring=fingers[3],
        pinky=fingers[4],
        thumb_index_distance=pinch_dist,
        palm_facing=palm_facing,
        hand_pointing=hand_pointing,
        wrist_y=wrist_y,
    )


class TestCoreGestures:
    """Test recognition of the 8 core gestures."""

    def test_open_palm(self, matcher):
        state = _make_state([True, True, True, True, True])
        assert matcher.match(state) == "open_palm"

    def test_fist(self, matcher):
        state = _make_state([False, False, False, False, False])
        assert matcher.match(state) == "fist"

    def test_point_up(self, matcher):
        state = _make_state(
            [False, True, False, False, False],
            hand_pointing="up",
        )
        assert matcher.match(state) == "point_up"

    def test_point_down(self, matcher):
        state = _make_state(
            [False, True, False, False, False],
            hand_pointing="down",
        )
        assert matcher.match(state) == "point_down"

    def test_peace(self, matcher):
        state = _make_state([False, True, True, False, False])
        assert matcher.match(state) == "peace"

    def test_three(self, matcher):
        state = _make_state([False, True, True, True, False])
        assert matcher.match(state) == "three"

    def test_thumbs_up(self, matcher):
        state = _make_state(
            [True, False, False, False, False],
            palm_facing="side_up",
        )
        assert matcher.match(state) == "thumbs_up"

    def test_thumbs_down(self, matcher):
        state = _make_state(
            [True, False, False, False, False],
            palm_facing="side_down",
        )
        assert matcher.match(state) == "thumbs_down"

    def test_pinch(self, matcher):
        # Pinch: thumb+index close, regardless of other fingers
        state = _make_state(
            [True, True, True, True, True],
            pinch_dist=0.1,  # Below threshold
        )
        assert matcher.match(state) == "pinch"

    def test_pinch_overrides_open_palm(self, matcher):
        """Pinch has higher priority than open palm."""
        state = _make_state(
            [True, True, True, True, True],
            pinch_dist=0.2,  # Below threshold
        )
        assert matcher.match(state) == "pinch"


class TestUnknownGestures:
    """Test that unrecognized hand shapes return 'unknown'."""

    def test_random_fingers(self, matcher):
        # Thumb + ring + pinky — not a defined gesture
        state = _make_state([True, False, False, True, True])
        assert matcher.match(state) == "unknown"

    def test_four_fingers_no_thumb(self, matcher):
        # All fingers except thumb — not defined
        state = _make_state([False, True, True, True, True])
        assert matcher.match(state) == "unknown"


class TestGestureDescription:
    """Test gesture description lookup."""

    def test_known_gesture(self, matcher):
        desc = matcher.get_gesture_description("open_palm")
        assert "five" in desc.lower() or "fingers" in desc.lower()

    def test_unknown_gesture(self, matcher):
        desc = matcher.get_gesture_description("nonexistent")
        assert "unknown" in desc.lower()

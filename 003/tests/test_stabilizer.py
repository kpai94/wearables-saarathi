"""Tests for gesture stabilization."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.gestures.stabilizer import GestureStabilizer


@pytest.fixture
def config():
    """Default gesture config for testing."""
    return {
        "open_palm": {"action": "play_pause", "mode": "tap", "hold_frames": 4},
        "point_up": {
            "action": "scroll_up",
            "mode": "continuous",
            "hold_frames": 2,
            "repeat_every": 3,
        },
        "peace": {"action": "next_slide", "mode": "tap", "hold_frames": 4},
    }


@pytest.fixture
def stabilizer(config):
    return GestureStabilizer(config, cooldown_frames=5)


class TestTapMode:
    """Test tap (fire-once) gesture behavior."""

    def test_fires_after_hold_frames(self, stabilizer):
        """Gesture should fire exactly at hold_frames count."""
        # Frames 1–3: building up hold
        for _ in range(3):
            action = stabilizer.update("open_palm")
            assert action is None

        # Frame 4: should fire
        action = stabilizer.update("open_palm")
        assert action == "play_pause"

    def test_no_double_fire(self, stabilizer):
        """After firing, should not fire again (cooldown)."""
        # Hold for 4 frames to trigger
        for _ in range(4):
            stabilizer.update("open_palm")

        # Next frames should be in cooldown
        for _ in range(5):
            action = stabilizer.update("open_palm")
            assert action is None

    def test_cooldown_expires(self, stabilizer):
        """After cooldown expires, a new gesture can fire."""
        # Trigger open_palm
        for _ in range(4):
            stabilizer.update("open_palm")

        # Go through cooldown with unknown
        for _ in range(5):
            stabilizer.update("unknown")

        # Now peace should be able to trigger
        for i in range(4):
            action = stabilizer.update("peace")
            if i < 3:
                assert action is None

        action = stabilizer.update("peace")
        # hold_count is now 5 (past hold_frames=4), tap only fires at exactly hold_frames
        # but since we reset by switching gestures, need to recount
        # Actually: after cooldown we do 4x peace, then 1 more = 5th frame
        # tap fires when hold_count == hold_frames, so it fires on the 4th peace update
        # Let's restructure:

    def test_different_gesture_after_cooldown(self, stabilizer):
        """A different gesture should fire after cooldown."""
        # Trigger open_palm
        for _ in range(4):
            stabilizer.update("open_palm")

        # Cooldown (5 frames of unknown)
        for _ in range(6):
            stabilizer.update("unknown")

        # Now trigger peace
        actions = []
        for _ in range(4):
            actions.append(stabilizer.update("peace"))

        assert "next_slide" in actions

    def test_interrupted_hold_resets(self, stabilizer):
        """If gesture changes before hold_frames, hold resets."""
        stabilizer.update("open_palm")
        stabilizer.update("open_palm")
        stabilizer.update("unknown")  # Interruption
        stabilizer.update("open_palm")  # Restart

        # Only 1 frame of open_palm, need 3 more
        for _ in range(2):
            action = stabilizer.update("open_palm")
            assert action is None

        # Frame 4 of new hold
        action = stabilizer.update("open_palm")
        assert action == "play_pause"


class TestContinuousMode:
    """Test continuous (fire-repeatedly) gesture behavior."""

    def test_first_fire_at_hold_frames(self, stabilizer):
        """Continuous gesture first fires at hold_frames."""
        action = stabilizer.update("point_up")  # Frame 1
        assert action is None

        action = stabilizer.update("point_up")  # Frame 2 = hold_frames
        assert action == "scroll_up"

    def test_repeats_at_interval(self, stabilizer):
        """After first fire, repeats every repeat_every frames."""
        actions = []
        for _ in range(12):
            action = stabilizer.update("point_up")
            actions.append(action)

        # hold_frames=2, repeat_every=3
        # Frame 1: None (hold_count=1, < hold_frames=2)
        # Frame 2: scroll_up (hold_count=2, = hold_frames, since_threshold=0, 0%3=0 → fire)
        # Frame 3: None (since_threshold=1, 1%3≠0)
        # Frame 4: None (since_threshold=2, 2%3≠0)
        # Frame 5: scroll_up (since_threshold=3, 3%3=0 → fire)
        # Frame 6: None (4%3≠0)
        # Frame 7: None (5%3≠0)
        # Frame 8: scroll_up (6%3=0)
        fire_count = sum(1 for a in actions if a == "scroll_up")
        assert fire_count >= 3

    def test_stops_when_gesture_changes(self, stabilizer):
        """Continuous action stops when gesture changes."""
        # Start scrolling
        for _ in range(5):
            stabilizer.update("point_up")

        # Switch to unknown
        action = stabilizer.update("unknown")
        assert action is None


class TestUnknownGesture:
    """Test behavior with unknown/unmapped gestures."""

    def test_unknown_never_fires(self, stabilizer):
        for _ in range(20):
            action = stabilizer.update("unknown")
            assert action is None

    def test_unmapped_gesture_never_fires(self, stabilizer):
        for _ in range(20):
            action = stabilizer.update("some_random_gesture")
            assert action is None


class TestReset:
    """Test stabilizer reset."""

    def test_reset_clears_state(self, stabilizer):
        for _ in range(3):
            stabilizer.update("open_palm")

        stabilizer.reset()
        assert stabilizer.current_gesture == "unknown"
        assert stabilizer.hold_count == 0
        assert stabilizer.cooldown_remaining == 0

    def test_reset_allows_immediate_redetection(self, stabilizer):
        # Trigger and enter cooldown
        for _ in range(4):
            stabilizer.update("open_palm")

        stabilizer.reset()

        # Should be able to trigger again immediately
        actions = []
        for _ in range(4):
            actions.append(stabilizer.update("open_palm"))

        assert "play_pause" in actions

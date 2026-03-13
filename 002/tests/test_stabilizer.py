"""Tests for the letter stabilization state machine."""

import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.stabilizer import LetterStabilizer, LetterState


@pytest.fixture
def stabilizer():
    return LetterStabilizer(
        confidence_threshold=0.80,
        hold_frames=5,      # Shorter for tests
        transition_threshold=3,
        word_pause_frames=10,
    )


def test_initial_state_is_idle(stabilizer):
    assert stabilizer.state == LetterState.IDLE


def test_high_confidence_enters_candidate(stabilizer):
    stabilizer.update("A", 0.90, True)
    assert stabilizer.state == LetterState.CANDIDATE
    assert stabilizer.candidate_letter == "A"


def test_letter_emitted_after_hold(stabilizer):
    """Hold 'A' at high confidence for hold_frames → should emit."""
    for _ in range(4):
        letter, space = stabilizer.update("A", 0.90, True)
        assert letter is None  # Not yet

    letter, space = stabilizer.update("A", 0.90, True)
    assert letter == "A"
    assert stabilizer.state == LetterState.CONFIRMED


def test_no_double_emission(stabilizer):
    """Once confirmed, continued holding should NOT re-emit."""
    # Hold to confirm
    for _ in range(5):
        stabilizer.update("A", 0.90, True)

    # Keep holding — should not emit again
    for _ in range(10):
        letter, space = stabilizer.update("A", 0.90, True)
        assert letter is None


def test_low_confidence_resets_candidate(stabilizer):
    """Low confidence during candidate phase resets to IDLE."""
    stabilizer.update("A", 0.90, True)  # → CANDIDATE
    stabilizer.update("A", 0.50, True)  # Low confidence
    assert stabilizer.state == LetterState.IDLE


def test_letter_change_resets_candidate(stabilizer):
    """Changing letter during candidate phase resets to IDLE."""
    stabilizer.update("A", 0.90, True)  # → CANDIDATE
    stabilizer.update("B", 0.90, True)  # Different letter
    assert stabilizer.state == LetterState.IDLE


def test_transition_after_confirmed(stabilizer):
    """Low confidence after confirmation → transition."""
    for _ in range(5):
        stabilizer.update("A", 0.90, True)

    # Low confidence frames
    for _ in range(3):
        stabilizer.update("A", 0.50, True)

    assert stabilizer.state == LetterState.TRANSITIONING


def test_new_letter_after_transition(stabilizer):
    """After transitioning, a new letter can be detected."""
    # Confirm A
    for _ in range(5):
        stabilizer.update("A", 0.90, True)

    # Transition
    for _ in range(3):
        stabilizer.update(None, 0.30, True)

    assert stabilizer.state == LetterState.TRANSITIONING

    # Start B
    stabilizer.update("B", 0.90, True)
    assert stabilizer.state == LetterState.CANDIDATE
    assert stabilizer.candidate_letter == "B"


def test_word_boundary_from_idle(stabilizer):
    """Long pause with no hand in IDLE → emit space."""
    for i in range(10):
        _, space = stabilizer.update(None, 0.0, False)

    assert space is True


def test_word_boundary_from_transition(stabilizer):
    """Long pause in TRANSITIONING state → emit space."""
    # Confirm A
    for _ in range(5):
        stabilizer.update("A", 0.90, True)
    # Transition
    for _ in range(3):
        stabilizer.update(None, 0.30, False)

    # Wait for word boundary — space is emitted when no_hand_count reaches threshold
    space_emitted = False
    for i in range(15):
        _, space = stabilizer.update(None, 0.0, False)
        if space:
            space_emitted = True

    assert space_emitted is True


def test_reset(stabilizer):
    stabilizer.update("A", 0.90, True)
    stabilizer.reset()
    assert stabilizer.state == LetterState.IDLE
    assert stabilizer.candidate_letter is None
    assert stabilizer.hold_count == 0

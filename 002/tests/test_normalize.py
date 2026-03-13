"""Tests for landmark normalization."""

import numpy as np
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.normalize import LandmarkNormalizer
from src.capture.landmarks import WRIST, MIDDLE_MCP


@pytest.fixture
def normalizer():
    return LandmarkNormalizer()


@pytest.fixture
def sample_landmarks():
    """Create a realistic-looking set of 21 landmarks."""
    rng = np.random.default_rng(42)
    landmarks = rng.random((21, 3)).astype(np.float32)
    # Ensure wrist and middle MCP are distinct
    landmarks[WRIST] = [0.5, 0.5, 0.0]
    landmarks[MIDDLE_MCP] = [0.5, 0.3, 0.0]  # palm_size = 0.2
    return landmarks


def test_wrist_at_origin(normalizer, sample_landmarks):
    """After normalization, wrist should be at [0, 0, 0]."""
    result = normalizer.normalize(sample_landmarks, "Right")
    np.testing.assert_allclose(result[WRIST], [0.0, 0.0, 0.0], atol=1e-6)


def test_scale_invariance(normalizer, sample_landmarks):
    """Scaling landmarks should produce the same normalized output."""
    result1 = normalizer.normalize(sample_landmarks, "Right")
    result2 = normalizer.normalize(sample_landmarks * 2.0, "Right")
    np.testing.assert_allclose(result1, result2, atol=1e-5)


def test_translation_invariance(normalizer, sample_landmarks):
    """Translating landmarks should produce the same normalized output."""
    offset = np.array([10.0, -5.0, 3.0])
    result1 = normalizer.normalize(sample_landmarks, "Right")
    result2 = normalizer.normalize(sample_landmarks + offset, "Right")
    np.testing.assert_allclose(result1, result2, atol=1e-5)


def test_left_hand_mirror(normalizer, sample_landmarks):
    """Left hand normalization should mirror x-coordinates."""
    right = normalizer.normalize(sample_landmarks, "Right")
    left = normalizer.normalize(sample_landmarks, "Left")

    # x should be negated, y and z should match
    np.testing.assert_allclose(right[:, 0], -left[:, 0], atol=1e-6)
    np.testing.assert_allclose(right[:, 1], left[:, 1], atol=1e-6)
    np.testing.assert_allclose(right[:, 2], left[:, 2], atol=1e-6)


def test_palm_size_normalization(normalizer, sample_landmarks):
    """Middle MCP should be at unit distance from wrist after normalization."""
    result = normalizer.normalize(sample_landmarks, "Right")
    palm_dist = np.linalg.norm(result[MIDDLE_MCP])
    assert abs(palm_dist - 1.0) < 1e-5, f"Palm size should be 1.0, got {palm_dist}"


def test_output_shape(normalizer, sample_landmarks):
    """Output should be (21, 3)."""
    result = normalizer.normalize(sample_landmarks, "Right")
    assert result.shape == (21, 3)

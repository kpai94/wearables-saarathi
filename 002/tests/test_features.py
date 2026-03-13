"""Tests for feature extraction."""

import numpy as np
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.features import FeatureExtractor
from src.utils.config import TOTAL_FEATURE_DIM


@pytest.fixture
def extractor():
    return FeatureExtractor()


@pytest.fixture
def normalized_landmarks():
    """Normalized landmarks (21×3, wrist at origin)."""
    rng = np.random.default_rng(42)
    lm = rng.random((21, 3)).astype(np.float32)
    lm[0] = [0, 0, 0]  # Wrist at origin
    return lm


def test_feature_dim_matches_config(extractor, normalized_landmarks):
    """Feature vector dim should match the configured TOTAL_FEATURE_DIM."""
    features = extractor.extract(normalized_landmarks)
    assert features.shape == (TOTAL_FEATURE_DIM,), (
        f"Expected ({TOTAL_FEATURE_DIM},), got {features.shape}"
    )


def test_feature_dim_property(extractor):
    """The feature_dim property should match TOTAL_FEATURE_DIM."""
    assert extractor.feature_dim == TOTAL_FEATURE_DIM


def test_features_are_float32(extractor, normalized_landmarks):
    """Features should be float32."""
    features = extractor.extract(normalized_landmarks)
    assert features.dtype == np.float32


def test_hand_presence_flag(extractor, normalized_landmarks):
    """The last feature should be 1.0 (hand present)."""
    features = extractor.extract(normalized_landmarks)
    assert features[-1] == 1.0


def test_curl_ratios_between_0_and_1(extractor, normalized_landmarks):
    """Curl ratios should be between 0 and ~1."""
    features = extractor.extract(normalized_landmarks)
    # Curl ratios are at indices [93:98] (after landmarks + angles + pairwise)
    curl_start = 63 + 20 + 10
    curl_end = curl_start + 5
    curls = features[curl_start:curl_end]
    assert all(0.0 <= c <= 2.0 for c in curls), f"Unexpected curl values: {curls}"


def test_pairwise_distances_non_negative(extractor, normalized_landmarks):
    """Pairwise distances should be non-negative."""
    features = extractor.extract(normalized_landmarks)
    dist_start = 63 + 20
    dist_end = dist_start + 10
    distances = features[dist_start:dist_end]
    assert all(d >= 0 for d in distances), f"Negative distances: {distances}"


def test_thumb_to_finger_distances_non_negative(extractor, normalized_landmarks):
    """Thumb-to-finger distances should be non-negative."""
    features = extractor.extract(normalized_landmarks)
    t2f_start = 63 + 20 + 10 + 5
    t2f_end = t2f_start + 4
    distances = features[t2f_start:t2f_end]
    assert all(d >= 0 for d in distances), f"Negative distances: {distances}"


def test_deterministic_output(extractor, normalized_landmarks):
    """Same input should give same output."""
    f1 = extractor.extract(normalized_landmarks)
    f2 = extractor.extract(normalized_landmarks)
    np.testing.assert_array_equal(f1, f2)

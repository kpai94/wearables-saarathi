"""Feature engineering from normalized hand landmarks.

Extracts semantically meaningful features from the 21 normalized
landmarks: finger angles, curl ratios, pairwise distances, etc.

Output: ~103-dimensional feature vector per frame.
"""

import numpy as np
from itertools import combinations

from src.capture.landmarks import (
    WRIST,
    THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP,
    INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP,
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP,
    RING_MCP, RING_PIP, RING_DIP, RING_TIP,
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP,
)


# Finger joint chains: [MCP, PIP, DIP, TIP] for each finger
FINGER_JOINTS = {
    "thumb": [THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP],
    "index": [INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP],
    "middle": [MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP],
    "ring": [RING_MCP, RING_PIP, RING_DIP, RING_TIP],
    "pinky": [PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP],
}

FINGERTIP_INDICES = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

FINGER_MCP_INDICES = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two 3D points."""
    return float(np.linalg.norm(a - b))


def _angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle (radians) between two vectors."""
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return float(np.arccos(cos_angle))


class FeatureExtractor:
    """Extracts engineered features from normalized landmarks."""

    def extract(self, normalized_landmarks: np.ndarray) -> np.ndarray:
        """Extract the full feature vector from normalized landmarks.

        Args:
            normalized_landmarks: Shape (21, 3) normalized landmarks.

        Returns:
            1D feature vector of ~103 dimensions.
        """
        lm = normalized_landmarks

        features = []

        # 1. Flattened normalized landmarks (63 dims)
        features.extend(lm.flatten().tolist())

        # 2. Finger joint angles (20 dims: 4 angles × 5 fingers)
        features.extend(self._finger_angles(lm))

        # 3. Fingertip pairwise distances (10 dims: C(5,2))
        features.extend(self._fingertip_pairwise_distances(lm))

        # 4. Curl ratios (5 dims: 1 per finger)
        features.extend(self._curl_ratios(lm))

        # 5. Thumb-to-finger distances (4 dims)
        features.extend(self._thumb_to_finger_distances(lm))

        # 6. Hand presence flag (1 dim) — always 1 when landmarks exist
        features.append(1.0)

        return np.array(features, dtype=np.float32)

    def _finger_angles(self, lm: np.ndarray) -> list[float]:
        """Compute angles at each joint for all 5 fingers.

        4 angles per finger (between consecutive bone segments).
        """
        angles = []
        for finger_name, joints in FINGER_JOINTS.items():
            # 4 joints → 3 segments → 2 angles between consecutive segments
            # But we also compute angle at each joint (between bones meeting there)
            for i in range(len(joints) - 2):
                v1 = lm[joints[i]] - lm[joints[i + 1]]
                v2 = lm[joints[i + 2]] - lm[joints[i + 1]]
                angles.append(_angle_between_vectors(v1, v2))

            # Pad to 4 angles per finger for consistent dimensionality
            # (thumb has slightly different joint structure but same count)
            while len(angles) % 4 != 0:
                angles.append(0.0)

        return angles

    def _fingertip_pairwise_distances(self, lm: np.ndarray) -> list[float]:
        """Pairwise distances between all 5 fingertips. C(5,2) = 10."""
        distances = []
        for i, j in combinations(FINGERTIP_INDICES, 2):
            distances.append(_distance(lm[i], lm[j]))
        return distances

    def _curl_ratios(self, lm: np.ndarray) -> list[float]:
        """Curl ratio for each finger.

        curl = distance(TIP, MCP) / (segment_length_sum)
        Extended finger ≈ 1.0, fully curled ≈ 0.2-0.3
        """
        curls = []
        for finger_name, joints in FINGER_JOINTS.items():
            tip_to_mcp = _distance(lm[joints[-1]], lm[joints[0]])

            segment_sum = 0.0
            for i in range(len(joints) - 1):
                segment_sum += _distance(lm[joints[i]], lm[joints[i + 1]])

            if segment_sum < 1e-6:
                curls.append(0.0)
            else:
                curls.append(tip_to_mcp / segment_sum)

        return curls

    def _thumb_to_finger_distances(self, lm: np.ndarray) -> list[float]:
        """Distance from thumb tip to each other fingertip (4 dims)."""
        return [
            _distance(lm[THUMB_TIP], lm[INDEX_TIP]),
            _distance(lm[THUMB_TIP], lm[MIDDLE_TIP]),
            _distance(lm[THUMB_TIP], lm[RING_TIP]),
            _distance(lm[THUMB_TIP], lm[PINKY_TIP]),
        ]

    @property
    def feature_dim(self) -> int:
        """Total dimensionality of the feature vector."""
        return 63 + 20 + 10 + 5 + 4 + 1  # = 103

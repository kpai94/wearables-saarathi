"""Landmark normalization pipeline.

Transforms raw MediaPipe landmarks into position-invariant,
scale-invariant, handedness-invariant representations.

Pipeline:
    1. Translation: subtract wrist position (position-invariant)
    2. Scale: divide by palm size (scale-invariant)
    3. Handedness: mirror left hands to right (handedness-invariant)
"""

import numpy as np

from src.capture.landmarks import WRIST, MIDDLE_MCP


class LandmarkNormalizer:
    """Normalizes raw hand landmarks for classification."""

    def normalize(
        self, landmarks: np.ndarray, handedness: str = "Right"
    ) -> np.ndarray:
        """Normalize 21 landmarks to be position/scale/handedness invariant.

        Args:
            landmarks: Shape (21, 3) raw landmarks from MediaPipe.
            handedness: "Left" or "Right" from MediaPipe.

        Returns:
            Shape (21, 3) normalized landmarks.
        """
        normalized = landmarks.copy()

        # Step 1: Translation — origin at wrist
        wrist = normalized[WRIST].copy()
        normalized = normalized - wrist

        # Step 2: Scale — normalize by palm size (wrist to middle MCP distance)
        palm_size = np.linalg.norm(normalized[MIDDLE_MCP])
        if palm_size < 1e-6:
            palm_size = 1e-6
        normalized = normalized / palm_size

        # Step 3: Handedness — mirror left hand to right
        if handedness == "Left":
            normalized[:, 0] = -normalized[:, 0]  # Flip x-axis

        return normalized

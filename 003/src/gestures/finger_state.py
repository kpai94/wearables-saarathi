"""Finger state calculation from hand landmarks.

Determines which fingers are extended/curled and computes
key geometric features (pinch distance, palm orientation)
for gesture matching.
"""

from dataclasses import dataclass

import numpy as np

from src.capture.landmarks import (
    WRIST,
    THUMB_CMC,
    THUMB_MCP,
    THUMB_IP,
    THUMB_TIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_DIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_DIP,
    MIDDLE_TIP,
    RING_MCP,
    RING_PIP,
    RING_DIP,
    RING_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_DIP,
    PINKY_TIP,
)


@dataclass
class FingerState:
    """State of all five fingers plus geometric features."""

    # Per-finger extension: True = extended, False = curled
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    # Additional geometric features
    thumb_index_distance: float  # Normalized distance between thumb and index tips
    palm_facing: str  # "camera", "away", "side_up", "side_down"
    hand_pointing: str  # "up" or "down" (based on wrist vs fingertip positions)
    wrist_y: float  # Raw wrist y-coordinate for orientation

    @property
    def fingers_as_list(self) -> list[bool]:
        """Return finger states as [thumb, index, middle, ring, pinky]."""
        return [self.thumb, self.index, self.middle, self.ring, self.pinky]

    @property
    def fingers_as_int_list(self) -> list[int]:
        """Return finger states as [0/1, 0/1, 0/1, 0/1, 0/1]."""
        return [int(f) for f in self.fingers_as_list]

    @property
    def extended_count(self) -> int:
        """Count of extended fingers."""
        return sum(self.fingers_as_list)


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two 3D points."""
    return float(np.linalg.norm(a - b))


class FingerStateCalculator:
    """Calculates finger extension states and geometric features from landmarks."""

    # Pinch threshold: if thumb-index distance is less than this
    # fraction of palm size, fingers are "touching"
    PINCH_RATIO_THRESHOLD = 0.35

    def calculate(self, landmarks: np.ndarray, handedness: str) -> FingerState:
        """Calculate finger states from 21 landmarks.

        Args:
            landmarks: Shape (21, 3) array of hand landmarks.
            handedness: "Left" or "Right" from MediaPipe.

        Returns:
            FingerState with all finger states and geometric features.
        """
        # --- Finger extension detection ---
        thumb = self._is_thumb_extended(landmarks, handedness)
        index = self._is_finger_extended(landmarks, INDEX_TIP, INDEX_PIP)
        middle = self._is_finger_extended(landmarks, MIDDLE_TIP, MIDDLE_PIP)
        ring = self._is_finger_extended(landmarks, RING_TIP, RING_PIP)
        pinky = self._is_finger_extended(landmarks, PINKY_TIP, PINKY_PIP)

        # --- Pinch distance (normalized by palm size) ---
        palm_size = _distance(landmarks[WRIST], landmarks[MIDDLE_MCP])
        if palm_size < 1e-6:
            palm_size = 1e-6  # Avoid division by zero

        thumb_index_dist = _distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP])
        normalized_pinch = thumb_index_dist / palm_size

        # --- Palm orientation ---
        palm_facing = self._detect_palm_facing(landmarks, handedness)

        # --- Hand pointing direction ---
        hand_pointing = self._detect_hand_pointing(landmarks)

        return FingerState(
            thumb=thumb,
            index=index,
            middle=middle,
            ring=ring,
            pinky=pinky,
            thumb_index_distance=normalized_pinch,
            palm_facing=palm_facing,
            hand_pointing=hand_pointing,
            wrist_y=float(landmarks[WRIST, 1]),
        )

    def _is_finger_extended(
        self, landmarks: np.ndarray, tip_idx: int, pip_idx: int
    ) -> bool:
        """Check if a finger (index through pinky) is extended.

        A finger is extended if its TIP is above (lower y in image coords)
        its PIP joint.
        """
        return bool(landmarks[tip_idx, 1] < landmarks[pip_idx, 1])

    def _is_thumb_extended(self, landmarks: np.ndarray, handedness: str) -> bool:
        """Check if the thumb is extended.

        Thumb extension is checked on the x-axis (sideways), which depends
        on handedness. MediaPipe's handedness label is from the camera's
        perspective (mirrored).
        """
        # MediaPipe: "Right" label = camera sees it on its right = person's left
        # In a mirrored (selfie) view, the labels match the person's actual hand
        # We compare TIP.x to IP.x for more reliable detection
        if handedness == "Right":
            return bool(landmarks[THUMB_TIP, 0] < landmarks[THUMB_IP, 0])
        else:
            return bool(landmarks[THUMB_TIP, 0] > landmarks[THUMB_IP, 0])

    def _detect_palm_facing(self, landmarks: np.ndarray, handedness: str) -> str:
        """Detect which direction the palm is facing.

        Uses the cross product of two vectors on the palm plane to
        determine the palm normal direction.

        Returns:
            "camera", "away", "side_up", or "side_down"
        """
        # Palm plane vectors: wrist→index_mcp and wrist→pinky_mcp
        v1 = landmarks[INDEX_MCP] - landmarks[WRIST]
        v2 = landmarks[PINKY_MCP] - landmarks[WRIST]

        # Cross product gives palm normal
        normal = np.cross(v1, v2)

        if np.linalg.norm(normal) < 1e-6:
            return "camera"

        normal = normal / np.linalg.norm(normal)

        # z-component of normal tells us if palm faces camera or away
        # For "side" detection, check if the palm is roughly vertical
        # and the normal points mostly in x-direction
        abs_z = abs(normal[2])
        abs_x = abs(normal[0])
        abs_y = abs(normal[1])

        if abs_z > abs_x and abs_z > abs_y:
            return "camera" if normal[2] < 0 else "away"
        elif abs_x > abs_y:
            # Palm is sideways — check if thumb points up or down
            # for thumbs_up vs thumbs_down
            thumb_y = landmarks[THUMB_TIP, 1]
            wrist_y = landmarks[WRIST, 1]
            return "side_up" if thumb_y < wrist_y else "side_down"
        else:
            return "camera"

    def _detect_hand_pointing(self, landmarks: np.ndarray) -> str:
        """Detect if the hand is pointing up or down.

        Compares average fingertip y-position to wrist y-position.
        In image coordinates, lower y = higher on screen.
        """
        # Average y of the four fingertips (excluding thumb)
        fingertip_indices = [INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
        avg_tip_y = np.mean([landmarks[i, 1] for i in fingertip_indices])
        wrist_y = landmarks[WRIST, 1]

        # If fingertips are above (lower y) the wrist, hand points up
        return "up" if avg_tip_y < wrist_y else "down"

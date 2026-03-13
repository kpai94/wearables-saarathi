"""MediaPipe hand landmark extraction (Tasks API).

Wraps MediaPipe HandLandmarker (Tasks API, mediapipe >= 0.10.15) to
extract 21 3D landmarks per hand, plus handedness classification.

The model file (hand_landmarker.task) is auto-downloaded on first run.
"""

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

logger = logging.getLogger(__name__)

# MediaPipe landmark indices (unchanged across API versions)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Hand skeleton connections for drawing
HAND_CONNECTIONS = [
    # Thumb
    (WRIST, THUMB_CMC), (THUMB_CMC, THUMB_MCP),
    (THUMB_MCP, THUMB_IP), (THUMB_IP, THUMB_TIP),
    # Index
    (WRIST, INDEX_MCP), (INDEX_MCP, INDEX_PIP),
    (INDEX_PIP, INDEX_DIP), (INDEX_DIP, INDEX_TIP),
    # Middle
    (WRIST, MIDDLE_MCP), (MIDDLE_MCP, MIDDLE_PIP),
    (MIDDLE_PIP, MIDDLE_DIP), (MIDDLE_DIP, MIDDLE_TIP),
    # Ring
    (WRIST, RING_MCP), (RING_MCP, RING_PIP),
    (RING_PIP, RING_DIP), (RING_DIP, RING_TIP),
    # Pinky
    (WRIST, PINKY_MCP), (PINKY_MCP, PINKY_PIP),
    (PINKY_PIP, PINKY_DIP), (PINKY_DIP, PINKY_TIP),
    # Palm
    (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, RING_MCP),
    (RING_MCP, PINKY_MCP),
]

# Model download URL
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


def _get_model_path() -> Path:
    """Get the path to the hand_landmarker model, downloading if needed."""
    # Store model alongside this source file
    model_dir = Path(__file__).parent / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "hand_landmarker.task"

    if not model_path.exists():
        logger.info("Downloading hand_landmarker model (first run only)...")
        try:
            urllib.request.urlretrieve(MODEL_URL, str(model_path))
            logger.info(f"Model saved to {model_path}")
        except Exception as e:
            raise RuntimeError(
                f"Failed to download hand_landmarker model: {e}\n"
                f"You can download it manually from:\n  {MODEL_URL}\n"
                f"and place it at:\n  {model_path}"
            ) from e

    return model_path


@dataclass
class HandResult:
    """Result from hand landmark extraction for a single frame."""

    landmarks: np.ndarray | None  # Shape (21, 3) — x, y, z per landmark
    handedness: str | None  # "Left" or "Right"
    detected: bool  # Whether a hand was found

    @property
    def landmark_list(self) -> list[np.ndarray] | None:
        """Return landmarks as a list of (x, y, z) arrays for indexing."""
        if self.landmarks is None:
            return None
        return [self.landmarks[i] for i in range(21)]


class HandLandmarkExtractor:
    """Extracts hand landmarks using MediaPipe HandLandmarker (Tasks API)."""

    def __init__(
        self,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
        model_path: str | Path | None = None,
    ):
        """Initialize the landmark extractor.

        Args:
            max_num_hands: Maximum number of hands to detect.
            min_detection_confidence: Minimum confidence for detection.
            min_tracking_confidence: Minimum confidence for tracking.
            model_path: Path to hand_landmarker.task. Auto-downloads if None.
        """
        if model_path is None:
            model_path = _get_model_path()

        options = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            running_mode=RunningMode.VIDEO,
        )

        self._landmarker = HandLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0

    def extract(self, frame: np.ndarray) -> HandResult:
        """Extract hand landmarks from a BGR frame.

        Args:
            frame: BGR image from OpenCV.

        Returns:
            HandResult with landmarks, handedness, and detection status.
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Wrap in MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect — VIDEO mode requires monotonically increasing timestamps
        self._frame_timestamp_ms += 33  # ~30fps
        result = self._landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

        if not result.hand_landmarks:
            return HandResult(landmarks=None, handedness=None, detected=False)

        # Take the first detected hand
        hand_landmarks = result.hand_landmarks[0]
        hand_handedness = result.handedness[0]

        # Convert to numpy array (21, 3)
        landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
            dtype=np.float32,
        )

        # Handedness label
        handedness = hand_handedness[0].category_name

        return HandResult(
            landmarks=landmarks,
            handedness=handedness,
            detected=True,
        )

    def draw_landmarks(
        self,
        frame: np.ndarray,
        hand_result: HandResult,
        landmark_color: tuple[int, int, int] = (0, 255, 0),
        connection_color: tuple[int, int, int] = (0, 200, 0),
        landmark_radius: int = 4,
        connection_thickness: int = 2,
    ) -> np.ndarray:
        """Draw hand landmarks on the frame for visualization.

        Args:
            frame: BGR image to draw on (modified in-place).
            hand_result: The extraction result to visualize.
            landmark_color: BGR color for landmark dots.
            connection_color: BGR color for connection lines.
            landmark_radius: Radius of landmark circles.
            connection_thickness: Thickness of connection lines.

        Returns:
            The frame with landmarks drawn.
        """
        if not hand_result.detected or hand_result.landmarks is None:
            return frame

        h, w, _ = frame.shape
        landmarks = hand_result.landmarks

        # Convert normalized coordinates to pixel coordinates
        points = []
        for i in range(21):
            px = int(landmarks[i, 0] * w)
            py = int(landmarks[i, 1] * h)
            points.append((px, py))

        # Draw connections
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(
                frame,
                points[start_idx],
                points[end_idx],
                connection_color,
                connection_thickness,
            )

        # Draw landmark dots on top
        for i, (px, py) in enumerate(points):
            # Fingertips get a slightly different color
            if i in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP):
                cv2.circle(frame, (px, py), landmark_radius + 2, (0, 0, 255), -1)
            else:
                cv2.circle(frame, (px, py), landmark_radius, landmark_color, -1)

        return frame

    def close(self):
        """Release MediaPipe resources."""
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

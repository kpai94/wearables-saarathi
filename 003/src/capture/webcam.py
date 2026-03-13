"""Webcam frame capture using OpenCV.

Provides a simple wrapper around cv2.VideoCapture for reading
frames from the default webcam (or a specified camera index).
"""

import cv2
import numpy as np


class WebcamCapture:
    """Captures frames from a webcam using OpenCV."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480):
        """Initialize webcam capture.

        Args:
            camera_index: Camera device index (0 = default webcam).
            width: Requested frame width.
            height: Requested frame height.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap = None

    def open(self) -> bool:
        """Open the webcam. Returns True if successful."""
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer lag
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read a single frame.

        Returns:
            Tuple of (success: bool, frame: BGR numpy array or None).
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None
        return self._cap.read()

    def release(self):
        """Release the webcam resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __del__(self):
        self.release()

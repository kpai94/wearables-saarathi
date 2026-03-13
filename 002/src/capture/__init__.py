# Lazy imports to avoid requiring mediapipe at package import time.

def get_webcam():
    from .webcam import WebcamCapture
    return WebcamCapture

def get_extractor():
    from .landmarks import HandLandmarkExtractor
    return HandLandmarkExtractor

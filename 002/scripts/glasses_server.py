#!/usr/bin/env python3
"""Saarathi Glasses Relay Server.

Receives video frames from the Meta Ray-Ban Smart Glasses via the iOS
companion app, runs the fingerspelling pipeline, and speaks results.

Architecture:
    Glasses Camera → iOS App (DAT SDK) → WiFi POST → This Server → Pipeline → TTS

Usage:
    python scripts/glasses_server.py
    python scripts/glasses_server.py --port 8080 --host 0.0.0.0

Then point the iOS app at: http://<your-laptop-ip>:8080/frame
"""

import argparse
import io
import logging
import sys
import threading
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.capture.landmarks import HandLandmarkExtractor
from src.preprocessing.normalize import LandmarkNormalizer
from src.preprocessing.features import FeatureExtractor
from src.models.mlp import FingerspellingMLP
from src.inference.stabilizer import LetterStabilizer
from src.inference.word_buffer import WordBuffer
from src.utils.tts import Speaker
from src.utils.config import MODELS_DIR, IDX_TO_LABEL, load_config

logger = logging.getLogger(__name__)


class GlassesPipeline:
    """Headless (no-GUI) fingerspelling pipeline for glasses relay."""

    def __init__(self, model_path: str | Path | None = None):
        config = load_config()

        self.extractor = HandLandmarkExtractor()
        self.normalizer = LandmarkNormalizer()
        self.feature_extractor = FeatureExtractor()

        if model_path is None:
            model_path = MODELS_DIR / "best_model.pt"
        self.model = FingerspellingMLP.load(model_path)

        stab_cfg = config["stabilizer"]
        self.stabilizer = LetterStabilizer(
            confidence_threshold=stab_cfg["confidence_threshold"],
            hold_frames=stab_cfg["hold_frames"],
            transition_threshold=stab_cfg["transition_threshold"],
            word_pause_frames=stab_cfg["word_pause_frames"],
        )
        self.word_buffer = WordBuffer()
        self.speaker = Speaker(speak_letters=True, speak_words=True)

        self._lock = threading.Lock()
        self._frame_count = 0
        self._last_log_time = time.time()

    def process_frame(self, frame: np.ndarray) -> dict:
        """Process a single frame through the full pipeline.

        Args:
            frame: BGR image as numpy array.

        Returns:
            Dict with prediction info.
        """
        with self._lock:
            self._frame_count += 1

            # 1. Landmarks
            hand_result = self.extractor.extract(frame)

            predicted_letter = None
            confidence = 0.0

            if hand_result.detected and hand_result.landmarks is not None:
                # 2. Normalize + features
                normalized = self.normalizer.normalize(
                    hand_result.landmarks, hand_result.handedness
                )
                features = self.feature_extractor.extract(normalized)

                # 3. MLP inference
                predicted_letter, confidence, _ = self.model.predict(features)

            # 4. Stabilize
            emitted, emit_space = self.stabilizer.update(
                predicted_letter, confidence, hand_result.detected
            )

            # 5. Buffer + TTS
            if emitted:
                self.word_buffer.add_letter(emitted)
                self.speaker.say_letter(emitted)
                logger.info(f"  LETTER: {emitted}  (word so far: {self.word_buffer.current_word})")

            if emit_space:
                completed_word = self.word_buffer.current_word
                self.word_buffer.add_space()
                if completed_word:
                    self.speaker.say_word(completed_word)
                    logger.info(f"  WORD: {completed_word}")

            # Periodic stats
            now = time.time()
            if now - self._last_log_time >= 10.0:
                fps = self._frame_count / (now - self._last_log_time)
                logger.info(f"  [Stats] {fps:.1f} fps | Buffer: {self.word_buffer.display_text}")
                self._frame_count = 0
                self._last_log_time = now

            return {
                "predicted": predicted_letter,
                "confidence": confidence,
                "emitted": emitted,
                "space": emit_space,
                "current_word": self.word_buffer.current_word,
                "full_text": self.word_buffer.full_text,
                "hand_detected": hand_result.detected,
            }


def make_handler(pipeline: GlassesPipeline):
    """Create an HTTP request handler with access to the pipeline."""

    class FrameHandler(BaseHTTPRequestHandler):
        """Handles incoming frames from the iOS app."""

        def do_POST(self):
            if self.path == "/frame":
                content_length = int(self.headers.get("Content-Length", 0))
                if content_length == 0:
                    self.send_response(400)
                    self.end_headers()
                    return

                # Read JPEG data
                jpeg_data = self.rfile.read(content_length)

                try:
                    # Decode JPEG → numpy array
                    np_arr = np.frombuffer(jpeg_data, np.uint8)
                    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                    if frame is not None:
                        result = pipeline.process_frame(frame)

                        # Return result as plain text (lightweight)
                        import json
                        response = json.dumps(result).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(response)))
                        self.end_headers()
                        self.wfile.write(response)
                    else:
                        self.send_response(400)
                        self.end_headers()
                except Exception as e:
                    logger.error(f"Frame processing error: {e}")
                    self.send_response(500)
                    self.end_headers()

            elif self.path == "/clear":
                pipeline.word_buffer.clear_all()
                pipeline.stabilizer.reset()
                self.send_response(200)
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_GET(self):
            if self.path == "/status":
                import json
                status = {
                    "current_word": pipeline.word_buffer.current_word,
                    "full_text": pipeline.word_buffer.full_text,
                    "completed_words": pipeline.word_buffer.completed_words,
                }
                response = json.dumps(status).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(response)
            elif self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            # Suppress per-request logging (too noisy at 24fps)
            pass

    return FrameHandler


def get_local_ip() -> str:
    """Get the local IP address for the iOS app to connect to."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    parser = argparse.ArgumentParser(description="Saarathi Glasses Relay Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address")
    parser.add_argument("--port", type=int, default=8080, help="Port")
    parser.add_argument("--model", type=str, default=None, help="Model path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )

    local_ip = get_local_ip()

    print()
    print("=" * 56)
    print("  सारथि  SAARATHI — Glasses Relay Server")
    print("=" * 56)
    print()
    print("  Loading pipeline...")

    pipeline = GlassesPipeline(model_path=args.model)

    print("  Pipeline ready.")
    print()
    print(f"  Server: http://{local_ip}:{args.port}")
    print(f"  Frame endpoint: POST http://{local_ip}:{args.port}/frame")
    print(f"  Status endpoint: GET  http://{local_ip}:{args.port}/status")
    print()
    print("  Set this URL in the iOS CameraAccess app.")
    print("  Waiting for frames from glasses...")
    print()

    handler = make_handler(pipeline)
    server = HTTPServer((args.host, args.port), handler)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Shutting down...")
        server.shutdown()
        pipeline.speaker.flush()
        pipeline.extractor.close()


if __name__ == "__main__":
    main()

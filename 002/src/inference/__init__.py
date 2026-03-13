# Lazy imports to avoid pulling in heavy dependencies (torch, mediapipe)
# when only stabilizer or word_buffer is needed.

from .stabilizer import LetterStabilizer
from .word_buffer import WordBuffer


def get_pipeline():
    """Lazy import for FingerspellingPipeline (requires torch + mediapipe)."""
    from .pipeline import FingerspellingPipeline
    return FingerspellingPipeline

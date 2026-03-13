# Lazy import to avoid requiring torch at package import time.

def get_model_class():
    """Lazy import for FingerspellingMLP (requires torch)."""
    from .mlp import FingerspellingMLP
    return FingerspellingMLP

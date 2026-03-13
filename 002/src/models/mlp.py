"""MLP classifier for fingerspelling recognition.

A simple feed-forward neural network that classifies a 103-dim
feature vector into one of 26 ASL alphabet letters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path

from src.utils.config import TOTAL_FEATURE_DIM, NUM_CLASSES, IDX_TO_LABEL


class FingerspellingMLP(nn.Module):
    """Multi-layer perceptron for fingerspelling classification.

    Architecture (per RFC-002):
        Input(103) → Dense(256) → BN → ReLU → Dropout(0.3)
                   → Dense(128) → BN → ReLU → Dropout(0.3)
                   → Dense(26) → Softmax
    """

    def __init__(
        self,
        input_dim: int = TOTAL_FEATURE_DIM,
        hidden_dims: list[int] | None = None,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128]

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, input_dim).

        Returns:
            Logits of shape (batch, num_classes).
        """
        return self.network(x)

    def predict(self, features: np.ndarray) -> tuple[str, float, np.ndarray]:
        """Run inference on a single feature vector.

        Args:
            features: 1D numpy array of shape (input_dim,).

        Returns:
            Tuple of (predicted_letter, confidence, all_probabilities).
        """
        self.eval()
        with torch.no_grad():
            x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1).squeeze(0).numpy()

            predicted_idx = int(probs.argmax())
            confidence = float(probs[predicted_idx])
            letter = IDX_TO_LABEL[predicted_idx]

        return letter, confidence, probs

    def save(self, path: str | Path):
        """Save model weights."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, **kwargs) -> "FingerspellingMLP":
        """Load model from saved weights."""
        model = cls(**kwargs)
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        return model

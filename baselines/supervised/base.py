"""Base class for supervised rPPG methods."""

import torch
import torch.nn as nn


class BaseSupervisedMethod(nn.Module):
    """Abstract base for supervised rPPG models.

    Subclasses must implement:
        forward(x: torch.Tensor) -> torch.Tensor
            Input x: (B, C, T, H, W) where C is channel dim (1 for IR).
            Output:  (B,) scalar HR predictions (bpm).

        extract_signal(frames: np.ndarray) -> np.ndarray
            Optional: raw rPPG waveform extraction for visualization.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def extract_signal(self, frames):
        """Override to return raw rPPG waveform (T,) for visualization."""
        raise NotImplementedError("This model does not support waveform extraction")

"""iBVPNet: IR-native 3D Convolutional Neural Network for rPPG.

iBVPNet is designed for infrared (IR) video-based heart rate estimation.
It uses 3D convolutions to extract temporal features from IR ROI sequences.

Reference: Joshi & Cho, "iBVPNet: Infrared-based Remote Photoplethysmography
           for Heart Rate Estimation", Electronics 2024.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .base import BaseSupervisedMethod


class iBVPNet(BaseSupervisedMethod):
    """3D CNN for HR regression.

    Args:
        frames:  Number of input frames.
        in_channels: Number of input channels.
    """

    def __init__(
        self,
        frames: int = 300,
        in_channels: int = 1,
        base_channels: int = 32,
    ):
        super().__init__()
        self.frames = frames
        self.in_channels = in_channels

        # Encoder: 3D conv blocks
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv3d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(base_channels * 2),
            nn.ReLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv3d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(base_channels * 4),
            nn.ReLU(inplace=True),
        )

        # Temporal difference + projection
        self.temporal_diff = nn.Sequential(
            nn.Conv1d(base_channels * 4, base_channels * 2, kernel_size=1),
            nn.ReLU(inplace=True),
        )

        # FC to scalar HR
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(base_channels * 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d) or isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T, H, W)

        Returns:
            (B,) predicted HR values
        """
        B, C, T, H, W = x.shape

        x = x.mean(dim=[3, 4], keepdim=False)
        x = x.unsqueeze(-1).unsqueeze(-1)

        h = self.enc1(x)
        h = self.enc2(h)
        h = self.enc3(h)
        h = h.squeeze(-1).squeeze(-1)

        h = self.temporal_diff(h)
        h = F.relu(h)

        hr = self.fc(h)
        return hr.squeeze(-1)

    def extract_signal(self, frames: torch.Tensor) -> torch.Tensor:
        """Extract rPPG waveform for visualization."""
        raise NotImplementedError("This model does not support waveform extraction")


class iBVPNetBaseline(nn.Module):
    """Simplified iBVPNet that outputs scalar HR directly."""

    def __init__(self, frames: int = 300, in_channels: int = 1):
        super().__init__()
        self.backbone = iBVPNet(frames=frames, in_channels=in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T, H, W)

        Returns:
            (B, 1) predicted HR values
        """
        hr = self.backbone(x)
        return hr.unsqueeze(-1)

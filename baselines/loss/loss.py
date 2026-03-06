"""Loss functions for iBVPNet / rPPG baselines."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NegPearsonLoss(nn.Module):
    """Negative Pearson correlation loss for rPPG waveform supervision."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   (B, T) predicted rPPG signal.
            target: (B, T) ground-truth rPPG / BVP signal.
        Returns:
            Scalar loss.
        """
        pred_z   = pred   - pred.mean(dim=1, keepdim=True)
        target_z = target - target.mean(dim=1, keepdim=True)
        cos = F.cosine_similarity(pred_z, target_z, dim=1)   # (B,)
        return (1.0 - cos).mean()


class HRMSELoss(nn.Module):
    """Simple MSE loss on scalar heart-rate predictions."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Ensure consistent shapes: pred (B,) or (B,1), target (B,)
        pred = pred.squeeze(-1) if pred.dim() > 1 else pred
        return F.mse_loss(pred, target.float())

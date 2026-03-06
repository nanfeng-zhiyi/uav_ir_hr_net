"""iBVPNet Trainer — training, validation, and inference for iBVPNet.

Designed for heart-rate regression from single-channel IR video windows.
The trainer expects a DataLoader whose batches are dicts with keys:
    ir_frames : (B, T, H, W)  float32 normalised IR frames
    hr        : (B,)          float32 scalar HR label (bpm)
    has_hr    : (B,)          bool mask — True when label is valid
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from baselines.supervised.iBVPNet import iBVPNetBaseline
from baselines.loss import HRMSELoss
from baselines.evaluate import compute_metrics


# ------------------------------------------------------------------ #

class iBVPNetTrainer:
    """Train and evaluate iBVPNetBaseline.

    Args:
        frames:      Temporal window length fed to the model (must match
                     the training DataLoader window size).
        in_channels: 1 for IR-only (default), 3 for RGB, 4 for RGB+IR.
        lr:          Initial learning rate.
        device:      'cuda' or 'cpu'; auto-detected when None.
        ckpt_dir:    Directory for saving / loading checkpoints.
    """

    def __init__(
        self,
        frames: int,
        in_channels: int = 1,
        lr: float = 1e-3,
        device: Optional[str] = None,
        ckpt_dir: str | Path = 'checkpoints/ibvpnet',
    ) -> None:
        self.frames = frames
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.model = iBVPNetBaseline(frames=frames, in_channels=in_channels).to(self.device)
        self.criterion = HRMSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100, eta_min=lr * 0.01)

        self.history: dict[str, list] = {'train_loss': [], 'val_loss': [],
                                         'val_mae': [], 'val_rmse': []}

    # ---------------------------------------------------------------- #
    # Internal helpers                                                  #
    # ---------------------------------------------------------------- #

    def _to_model_input(self, ir_frames: torch.Tensor) -> torch.Tensor:
        """(B, T, H, W) → (B, 1, T, H, W)"""
        return ir_frames.unsqueeze(1).to(self.device)

    def _forward_batch(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run forward pass, return (hr_pred, hr_gt, valid_mask)."""
        x     = self._to_model_input(batch['ir_frames'])
        hr_gt = batch['hr'].to(self.device)
        mask  = batch['has_hr']
        if isinstance(mask, torch.Tensor):
            mask = mask.to(self.device).bool()
        else:
            mask = torch.tensor(mask, dtype=torch.bool, device=self.device)

        hr_pred = self.model(x).squeeze(-1)   # (B,)
        return hr_pred, hr_gt, mask

    # ---------------------------------------------------------------- #
    # Train / validate                                                  #
    # ---------------------------------------------------------------- #

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss, n = 0.0, 0

        for batch in loader:
            hr_pred, hr_gt, mask = self._forward_batch(batch)

            # Use only samples with valid HR labels
            if mask.sum() == 0:
                continue
            loss = self.criterion(hr_pred[mask], hr_gt[mask])

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += loss.item() * mask.sum().item()
            n += mask.sum().item()

        return total_loss / max(n, 1)

    @torch.no_grad()
    def validate_epoch(self, loader: DataLoader) -> dict:
        self.model.eval()
        preds, targets = [], []

        for batch in loader:
            hr_pred, hr_gt, mask = self._forward_batch(batch)
            if mask.sum() == 0:
                continue
            preds.append(hr_pred[mask].cpu().numpy())
            targets.append(hr_gt[mask].cpu().numpy())

        if not preds:
            return {'mae': float('nan'), 'rmse': float('nan'), 'n': 0}

        preds   = np.concatenate(preds)
        targets = np.concatenate(targets)
        return compute_metrics(preds, targets)

    # ---------------------------------------------------------------- #
    # Full training loop                                                #
    # ---------------------------------------------------------------- #

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
        patience: int = 10,
        save_best: bool = True,
    ) -> dict:
        """Train for `epochs` epochs with early stopping.

        Returns:
            Dict with final validation metrics.
        """
        best_mae  = float('inf')
        wait      = 0
        best_ckpt = self.ckpt_dir / 'best.pt'

        print(f"\nTraining iBVPNet for up to {epochs} epochs  "
              f"[device={self.device}, patience={patience}]")
        print(f"{'Epoch':>6}  {'Train Loss':>12}  {'Val MAE':>10}  "
              f"{'Val RMSE':>10}  {'LR':>10}")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.validate_epoch(val_loader)
            self.scheduler.step()

            val_mae  = val_metrics.get('mae',  float('nan'))
            val_rmse = val_metrics.get('rmse', float('nan'))
            lr_now   = self.optimizer.param_groups[0]['lr']

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_mae)
            self.history['val_mae'].append(val_mae)
            self.history['val_rmse'].append(val_rmse)

            dt = time.time() - t0
            print(f"{epoch:>6}  {train_loss:>12.4f}  {val_mae:>10.3f}  "
                  f"{val_rmse:>10.3f}  {lr_now:>10.2e}  ({dt:.1f}s)")

            if not math.isnan(val_mae) and val_mae < best_mae:
                best_mae = val_mae
                wait = 0
                if save_best:
                    self.save_checkpoint(best_ckpt)
            else:
                wait += 1
                if wait >= patience:
                    print(f"Early stopping at epoch {epoch} (patience={patience})")
                    break

        # Restore best
        if save_best and best_ckpt.exists():
            self.load_checkpoint(best_ckpt)
            print(f"Restored best checkpoint  (val MAE={best_mae:.3f} bpm)")

        return self.validate_epoch(val_loader)

    # ---------------------------------------------------------------- #
    # Inference / test                                                  #
    # ---------------------------------------------------------------- #

    @torch.no_grad()
    def test(self, loader: DataLoader) -> dict:
        """Evaluate on a test set and print metrics."""
        self.model.eval()
        preds, targets = [], []

        for batch in loader:
            hr_pred, hr_gt, mask = self._forward_batch(batch)
            if mask.sum() == 0:
                continue
            preds.append(hr_pred[mask].cpu().numpy())
            targets.append(hr_gt[mask].cpu().numpy())

        if not preds:
            print("[warn] No valid test samples.")
            return {}

        preds   = np.concatenate(preds)
        targets = np.concatenate(targets)
        metrics = compute_metrics(preds, targets)

        print(f"\n{'─'*48}")
        print(f"  iBVPNet  —  Test Results  (n={metrics['n']})")
        print(f"{'─'*48}")
        print(f"  MAE     : {metrics['mae']:.2f} bpm")
        print(f"  RMSE    : {metrics['rmse']:.2f} bpm")
        print(f"  MAPE    : {metrics['mape']:.2f} %")
        print(f"  Pearson : {metrics['pearson']:.4f}")
        print(f"{'─'*48}\n")
        return metrics

    # ---------------------------------------------------------------- #
    # Checkpoint management                                             #
    # ---------------------------------------------------------------- #

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'history': self.history,
            'frames': self.frames,
        }, path)

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state'])
        if 'optimizer_state' in ckpt:
            self.optimizer.load_state_dict(ckpt['optimizer_state'])
        if 'scheduler_state' in ckpt:
            self.scheduler.load_state_dict(ckpt['scheduler_state'])
        if 'history' in ckpt:
            self.history = ckpt['history']
        print(f"Checkpoint loaded from {path}")

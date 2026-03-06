"""Evaluation utilities for rPPG baseline methods.

HR estimation: bandpass the extracted rPPG signal, then pick the dominant
FFT bin within the physiological range [hr_min, hr_max] bpm.

Metrics computed: MAE, RMSE, MAPE, Pearson-r  (only on samples that have a
valid HR label, i.e. has_hr == True).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import pearsonr
from typing import Optional


# ------------------------------------------------------------------ #
# HR estimation from rPPG signal                                      #
# ------------------------------------------------------------------ #

def _bandpass(sig: np.ndarray, fps: float, hr_min: float, hr_max: float) -> np.ndarray:
    nyq = fps / 2.0
    low  = np.clip((hr_min / 60.0) / nyq, 1e-4, 0.999)
    high = np.clip((hr_max / 60.0) / nyq, low + 1e-4, 0.999)
    b, a = butter(2, [low, high], btype='band')
    padlen = 3 * max(len(a), len(b))
    if len(sig) <= padlen:
        return sig - sig.mean()
    return filtfilt(b, a, sig)


def estimate_hr(
    signal: np.ndarray,
    fps: float,
    hr_min: float = 42.0,
    hr_max: float = 180.0,
) -> float:
    """Estimate HR (bpm) from a 1-D rPPG signal via FFT peak.

    Args:
        signal: (T,) rPPG signal.
        fps:    Camera frame rate (Hz).
        hr_min: Minimum physiological HR (bpm).
        hr_max: Maximum physiological HR (bpm).

    Returns:
        Estimated HR in bpm.
    """
    sig = signal.astype(np.float64)
    sig = sig - sig.mean()
    sig = _bandpass(sig, fps=fps, hr_min=hr_min, hr_max=hr_max)

    N = len(sig)
    freqs = np.fft.rfftfreq(N, d=1.0 / fps) * 60.0   # Hz → bpm
    power = np.abs(np.fft.rfft(sig, n=N)) ** 2

    mask = (freqs >= hr_min) & (freqs <= hr_max)
    if not mask.any():
        return float((hr_min + hr_max) / 2.0)

    return float(freqs[mask][np.argmax(power[mask])])


# ------------------------------------------------------------------ #
# Metrics                                                             #
# ------------------------------------------------------------------ #

def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """Compute MAE, RMSE, MAPE and Pearson-r.

    Args:
        pred:   (N,) predicted HR values (bpm).
        target: (N,) ground-truth HR values (bpm).

    Returns:
        Dict with keys 'mae', 'rmse', 'mape', 'pearson', 'n'.
    """
    err  = pred - target
    mae  = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(np.abs(err) / np.clip(np.abs(target), 1e-6, None)) * 100.0)
    r, _ = pearsonr(pred, target) if len(pred) > 1 else (float('nan'), None)
    return {'mae': mae, 'rmse': rmse, 'mape': mape, 'pearson': float(r), 'n': len(pred)}


# ------------------------------------------------------------------ #
# Full evaluation loop                                                #
# ------------------------------------------------------------------ #

def evaluate_baseline(
    method,
    dataset,
    fps: float = 30.0,
    hr_min: float = 42.0,
    hr_max: float = 180.0,
) -> dict:
    """Run an unsupervised rPPG method on the dataset and compute metrics.

    Args:
        method:  Instance with an `extract_signal(roi_sequence) -> np.ndarray` method.
        dataset: BaselineDataset (or any iterable yielding dicts with
                 'ir_frames', 'hr', 'has_hr').
        fps:     Frame rate.
        hr_min:  Lower HR bound (bpm).
        hr_max:  Upper HR bound (bpm).

    Returns:
        Metrics dict from compute_metrics(), plus 'n_skipped'.
    """
    preds, targets = [], []
    n_skipped = 0

    for sample in dataset:
        has_hr = sample.get('has_hr', True)
        hr_gt  = float(sample['hr'])

        if not has_hr or np.isnan(hr_gt):
            n_skipped += 1
            continue

        frames = sample['ir_frames']
        if hasattr(frames, 'numpy'):
            frames = frames.numpy()
        frames = np.asarray(frames, dtype=np.float32)

        try:
            rppg = method.extract_signal(frames)
        except Exception as e:
            print(f"[warn] extract_signal failed: {e}")
            n_skipped += 1
            continue

        hr_pred = estimate_hr(rppg, fps=fps, hr_min=hr_min, hr_max=hr_max)
        preds.append(hr_pred)
        targets.append(hr_gt)

    if not preds:
        print("[warn] No valid samples to evaluate.")
        return {'mae': float('nan'), 'rmse': float('nan'),
                'mape': float('nan'), 'pearson': float('nan'),
                'n': 0, 'n_skipped': n_skipped}

    metrics = compute_metrics(np.array(preds), np.array(targets))
    metrics['n_skipped'] = n_skipped
    return metrics


def print_metrics(method_name: str, metrics: dict) -> None:
    """Print a formatted metrics table."""
    n = metrics.get('n', '?')
    print(f"\n{'─'*48}")
    print(f"  {method_name}")
    print(f"{'─'*48}")
    print(f"  Samples : {n}  (skipped {metrics.get('n_skipped', 0)})")
    print(f"  MAE     : {metrics['mae']:.2f} bpm")
    print(f"  RMSE    : {metrics['rmse']:.2f} bpm")
    print(f"  MAPE    : {metrics['mape']:.2f} %")
    print(f"  Pearson : {metrics['pearson']:.4f}")
    print(f"{'─'*48}\n")

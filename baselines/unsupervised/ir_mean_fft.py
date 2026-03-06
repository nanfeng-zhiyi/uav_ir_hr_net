"""IR Mean + Bandpass + FFT Peak (IR-FFT)

Inspired by:
  Garbey, M., Sun, N., Merla, A. & Pavlidis, I.
  Contact-Free Measurement of Cardiac Pulse Based on the Analysis of Thermal Imagery.
  IEEE Trans. Biomed. Eng. 54(8), 1418-1426 (2007).

  Álvarez Casado, C. et al.
  Remote photoplethysmography in thermal infrared using OMIT decomposition.
  arXiv:2602.12361 (2026).

Strategy:
  1. Compute spatial mean of the IR ROI at each frame → raw thermal pulse signal.
  2. Apply a zero-phase Butterworth bandpass filter to isolate the cardiac band.
  3. Estimate HR by picking the dominant FFT frequency in [hr_min, hr_max] bpm.

This is the most natural baseline for thermal IR: it directly exploits the
skin-temperature oscillation driven by cutaneous blood flow without any
colour-space assumptions.
"""

import numpy as np
from scipy.signal import butter, filtfilt
from .base import BaseRPPGMethod

_HR_MIN_DEFAULT = 42.0   # bpm
_HR_MAX_DEFAULT = 180.0  # bpm


def _bandpass(signal: np.ndarray, fps: float, hr_min: float, hr_max: float) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth bandpass filter."""
    nyq = fps / 2.0
    low = (hr_min / 60.0) / nyq
    high = (hr_max / 60.0) / nyq
    low = np.clip(low, 1e-4, 0.999)
    high = np.clip(high, low + 1e-4, 0.999)
    b, a = butter(2, [low, high], btype='band')
    # filtfilt needs signal length > 3 * max(len(a), len(b))
    padlen = 3 * max(len(a), len(b))
    if len(signal) <= padlen:
        return signal - signal.mean()
    return filtfilt(b, a, signal)


class IR_MEAN_FFT(BaseRPPGMethod):
    """IR spatial-mean + bandpass + FFT peak frequency baseline.

    Directly applicable to single-channel thermal IR frames without any
    colour-space conversion or multi-channel assumptions.
    """

    def __init__(self, fps: float = 30.0,
                 hr_min: float = _HR_MIN_DEFAULT,
                 hr_max: float = _HR_MAX_DEFAULT):
        super().__init__(fps=fps)
        self.hr_min = hr_min
        self.hr_max = hr_max

    def extract_signal(self, roi_sequence: np.ndarray) -> np.ndarray:
        """Extract IR pulse signal via spatial mean and bandpass filtering.

        Args:
            roi_sequence: (T, H, W) or (T, H, W, C) IR ROI sequence.

        Returns:
            rppg_signal: (T,) bandpass-filtered thermal pulse signal.
        """
        if roi_sequence.ndim == 4:
            # Use luminance / first channel if accidentally given multi-channel
            roi_sequence = roi_sequence[..., 0]

        # Spatial mean → raw thermal pulse
        raw = np.mean(roi_sequence.astype(np.float64), axis=(1, 2))  # (T,)

        # Zero-mean (remove DC offset)
        raw = raw - raw.mean()

        # Bandpass to cardiac band
        filtered = _bandpass(raw, self.fps, self.hr_min, self.hr_max)

        return filtered.astype(np.float32)

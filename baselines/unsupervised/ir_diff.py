"""IR Temporal Difference + Bandpass (IR-Diff)

Rationale:
  Thermal IR frames carry a quasi-static component (mean skin temperature,
  scene background, camera noise) that dwarfs the tiny cardiac pulsation.
  First-order temporal differencing suppresses the static component and
  enhances rapid frame-to-frame changes caused by blood-flow-driven
  micro-temperature oscillations, improving SNR before bandpass filtering.

  This idea mirrors the temporal normalisation used in remote-PPG for visible
  light (e.g. Li et al., Eulerian video magnification) and is referenced in:

    Álvarez Casado, C. et al.
    Remote photoplethysmography in thermal infrared using OMIT decomposition.
    arXiv:2602.12361 (2026).  (temporal contrast processing stage)

Strategy:
  1. Spatial mean at each frame → raw signal (T,).
  2. First-order temporal difference → Δ signal (T-1,).
  3. Zero-phase Butterworth bandpass to isolate cardiac band.
  4. Prepend a zero so output length matches input length T.
"""

import numpy as np
from scipy.signal import butter, filtfilt
from .base import BaseRPPGMethod

_HR_MIN_DEFAULT = 42.0
_HR_MAX_DEFAULT = 180.0


def _bandpass(signal: np.ndarray, fps: float, hr_min: float, hr_max: float) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth bandpass filter."""
    nyq = fps / 2.0
    low = (hr_min / 60.0) / nyq
    high = (hr_max / 60.0) / nyq
    low = np.clip(low, 1e-4, 0.999)
    high = np.clip(high, low + 1e-4, 0.999)
    b, a = butter(2, [low, high], btype='band')
    padlen = 3 * max(len(a), len(b))
    if len(signal) <= padlen:
        return signal - signal.mean()
    return filtfilt(b, a, signal)


class IR_DIFF(BaseRPPGMethod):
    """IR temporal-difference + bandpass baseline.

    Takes the frame-to-frame difference of spatial-mean IR values to suppress
    the static thermal background before bandpass filtering.  Well-suited for
    low-frame-rate thermal cameras where the static component is dominant.
    """

    def __init__(self, fps: float = 30.0,
                 hr_min: float = _HR_MIN_DEFAULT,
                 hr_max: float = _HR_MAX_DEFAULT):
        super().__init__(fps=fps)
        self.hr_min = hr_min
        self.hr_max = hr_max

    def extract_signal(self, roi_sequence: np.ndarray) -> np.ndarray:
        """Extract pulse signal via temporal differencing and bandpass filtering.

        Args:
            roi_sequence: (T, H, W) or (T, H, W, C) IR ROI sequence.

        Returns:
            rppg_signal: (T,) pulse signal (first sample padded with zero).
        """
        if roi_sequence.ndim == 4:
            roi_sequence = roi_sequence[..., 0]

        raw = np.mean(roi_sequence.astype(np.float64), axis=(1, 2))  # (T,)

        # Temporal first-order difference
        diff = np.diff(raw)  # (T-1,)

        # Bandpass in cardiac band
        filtered = _bandpass(diff, self.fps, self.hr_min, self.hr_max)  # (T-1,)

        # Pad front to restore length T
        out = np.concatenate([[0.0], filtered])

        return out.astype(np.float32)

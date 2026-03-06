""" GREEN
Verkruysse, W., Svaasand, L. O. & Nelson, J. S.
Remote plethysmographic imaging using ambient light.
Optical. Express 16, 21434–21445 (2008).
"""

import numpy as np
from .base import BaseRPPGMethod


def process_video(frames):
    """Calculates the average value of each frame. Adapted for IR data."""
    RGB = []
    for frame in frames:
        if frame.ndim == 3:
            # RGB frame: sum across spatial dimensions for each channel
            summation = np.sum(np.sum(frame, axis=1), axis=1)  # (3,)
            avg_values = summation / (frame.shape[1] * frame.shape[2])  # (3,)
        else:
            # IR/grayscale frame: single value
            summation = np.sum(frame)
            avg_value = summation / (frame.shape[0] * frame.shape[1])
            # Replicate to 3 channels for compatibility
            avg_values = np.array([avg_value, avg_value, avg_value])

        RGB.append(avg_values)

    RGB = np.asarray(RGB)  # (T, 3)
    RGB = RGB.transpose(1, 0).reshape(1, 3, -1)  # (1, 3, T)
    return np.asarray(RGB)


class GREEN(BaseRPPGMethod):
    """GREEN method - extracts signal from green channel"""

    def extract_signal(self, roi_sequence: np.ndarray) -> np.ndarray:
        """
        Extract rPPG signal using GREEN method (green channel only)

        Args:
            roi_sequence: (T, H, W) or (T, H, W, 3) ROI video sequence

        Returns:
            rppg_signal: (T,) rPPG signal
        """
        if roi_sequence.ndim == 3:
            # Grayscale/IR - use as green channel
            frames = [roi_sequence[t] for t in range(roi_sequence.shape[0])]
        else:
            # RGB - extract green channel
            frames = [roi_sequence[t, :, :, 1] for t in range(roi_sequence.shape[0])]

        processed_data = process_video(frames)
        BVP = processed_data[:, 1, :]  # Extract green channel signal
        BVP = BVP.reshape(-1)
        return BVP
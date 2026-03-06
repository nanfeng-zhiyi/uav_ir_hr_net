"""OMIT
Face2PPG: An unsupervised pipeline for blood volume pulse extraction from faces.
Álvarez Casado, C., & Bordallo López, M.
IEEE Journal of Biomedical and Health Informatics. (2023).

IR 适配说明：
  原算法对 (3,T) 数据矩阵做 QR 分解，取第一列正交方向 S，
  计算正交补投影 P = I - Sᵀ·S，去除主方向后保留次要信号。
  IR 单通道复制为 [v,v,v] 后矩阵秩为 1，第一正交方向 = 均一向量，
  投影后三通道互相抵消，输出近似全零。
  IR 适配策略：与 LGI 相同，用伪三通道使矩阵满秩；
  QR 分解后取方差最大的非主方向通道作为 BVP 输出。
"""

import numpy as np
from .base import BaseRPPGMethod

_EPS = 1e-8


def _ir_to_pseudo_rgb(ir_mean: np.ndarray) -> np.ndarray:
    """将 IR 单通道均值序列 (T,) 转换为伪三通道 (3, T)。"""
    ch0 = ir_mean / (ir_mean.mean() + _EPS)
    diff = np.diff(ir_mean, prepend=ir_mean[0])
    diff_norm = diff / (np.std(diff) + _EPS)
    diff_shifted = np.roll(diff_norm, 1)
    diff_shifted[0] = diff_norm[0]
    return np.stack([ch0, diff_norm + 1.0, diff_shifted + 1.0], axis=0)  # (3, T)


def process_video(frames):
    """计算每帧均值，IR 单通道自动转换为伪三通道，输出 (1, 3, T)。"""
    is_ir = frames[0].ndim == 2
    if is_ir:
        ir_mean = np.array([f.mean() for f in frames])
        rgb = _ir_to_pseudo_rgb(ir_mean)
        return rgb[np.newaxis, :, :]   # (1, 3, T)
    RGB = []
    for frame in frames:
        if frame.ndim == 3:
            avg = frame.mean(axis=(0, 1)) if frame.shape[2] == 3 else frame.mean(axis=(1, 2))
        else:
            avg = np.array([frame.mean()] * 3)
        RGB.append(avg)
    rgb = np.asarray(RGB).T
    return rgb[np.newaxis, :, :]  # (1, 3, T)


class OMIT(BaseRPPGMethod):
    """OMIT method（含 IR 单通道适配）"""

    def extract_signal(self, roi_sequence: np.ndarray) -> np.ndarray:
        """
        Args:
            roi_sequence: (T, H, W) IR 序列 或 (T, H, W, 3) RGB 序列
        Returns:
            rppg_signal: (T,) rPPG 信号
        """
        frames = [roi_sequence[t] for t in range(roi_sequence.shape[0])]
        processed_data = process_video(frames)[0]      # (3, T)
        Q, _ = np.linalg.qr(processed_data)            # Q: (3, 3)
        S = Q[:, 0].reshape(1, -1)                     # (1, 3) — 主方向
        P = np.identity(3) - S.T @ S                   # (3, 3) 正交补投影
        Y = P @ processed_data                         # (3, T)
        # 取方差最大的次要通道
        var_per_ch = np.var(Y, axis=1)                 # (3,)
        best_ch = int(np.argsort(var_per_ch)[-2])
        bvp = Y[best_ch, :].reshape(-1)
        return bvp

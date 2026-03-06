"""ICA
Non-contact, automated cardiac pulse measurements using video imaging and blind source separation.
Poh, M. Z., McDuff, D. J., & Picard, R. W. (2010).
Optics express, 18(10), 10762-10774. DOI: 10.1364/OE.18.010762

IR 适配说明：
  IR 单通道复制为 [v,v,v] 后三通道完全相同，ICA 无法分离独立成分。
  IR 适配策略：检测到通道一致时，用伪三通道（强度 + 差分 + 移位差分）
  替代原始三通道，再走标准 JADE ICA 流程。

修复的 bug（原始实现）：
  1. np.ones(m, 1) → np.ones((m, 1))（括号缺失导致参数解析错误）
  2. FF.shape[1] → FF.shape[0]（FFT 输出为 1D，无 shape[1]）
  3. BVP = BVP_F[0] → BVP = BVP_F（取首元素丢弃整段信号）
  4. BVP 分量选择改为限制在 HR 频段（40-180 bpm）内取最大功率
"""

import math
import numpy as np
from scipy import linalg
from scipy import signal
from .base import BaseRPPGMethod

_EPS = 1e-8
_HR_LOW_BPM  = 40.0
_HR_HIGH_BPM = 180.0


def detrend(input_signal, lambda_value):
    """Detrend signal using regularization"""
    from scipy import sparse
    signal_length = input_signal.shape[0]
    H = np.identity(signal_length)
    ones = np.ones(signal_length)
    minus_twos = -2 * np.ones(signal_length)
    diags_data = np.array([ones, minus_twos, ones])
    diags_index = np.array([0, 1, 2])
    D = sparse.spdiags(diags_data, diags_index,
                (signal_length - 2), signal_length).toarray()
    return np.dot((H - np.linalg.inv(H + (lambda_value ** 2) * np.dot(D.T, D))), input_signal)


def _ir_to_pseudo_rgb(ir_mean: np.ndarray) -> np.ndarray:
    """将 IR 单通道均值序列 (T,) 转换为伪三通道 (T, 3)。"""
    ch0 = ir_mean / (ir_mean.mean() + _EPS)
    diff = np.diff(ir_mean, prepend=ir_mean[0])
    diff_norm = diff / (np.std(diff) + _EPS)
    diff_shifted = np.roll(diff_norm, 1)
    diff_shifted[0] = diff_norm[0]
    return np.stack([ch0, diff_norm + 1.0, diff_shifted + 1.0], axis=1)  # (T, 3)


def process_video(frames):
    """计算每帧均值，IR 单通道自动转换为伪三通道，输出 (T, 3)。"""
    is_ir = frames[0].ndim == 2
    if is_ir:
        ir_mean = np.array([f.mean() for f in frames])
        return _ir_to_pseudo_rgb(ir_mean)
    RGB = []
    for frame in frames:
        if frame.ndim == 3:
            avg = frame.mean(axis=(0, 1)) if frame.shape[2] == 3 else frame.mean(axis=(1, 2))
        else:
            avg = np.array([frame.mean()] * 3)
        RGB.append(avg)
    return np.asarray(RGB)  # (T, 3)


def ica(X, Nsources, Wprev=0):
    nRows, nCols = X.shape
    if nRows > nCols:
        print("Warning: rows > cols in ICA input, please transpose.")
    if Nsources > min(nRows, nCols):
        Nsources = min(nRows, nCols)
    Winv, Zhat = jade(X, Nsources, Wprev)
    W = np.linalg.pinv(Winv)
    return W, Zhat


def jade(X, m, Wprev):
    n = X.shape[0]
    T = X.shape[1]
    nem = m
    seuil = 1 / math.sqrt(T) / 100
    if m < n:
        D, U = np.linalg.eig(np.matmul(X, np.mat(X).H) / T)
        Diag = D
        k = np.argsort(Diag)
        pu = Diag[k]
        ibl = np.sqrt(pu[n - m:n] - np.mean(pu[0:n - m]))
        # Bug fix 1: np.ones((m, 1)) 而非 np.ones(m, 1)
        bl = np.true_divide(np.ones((m, 1)), ibl.reshape(-1, 1)).flatten()
        W = np.matmul(np.diag(bl), np.transpose(U[0:n, k[n - m:n]]))
        IW = np.matmul(U[0:n, k[n - m:n]], np.diag(ibl))
    else:
        IW = linalg.sqrtm(np.matmul(X, np.mat(X).H) / T)
        W = np.linalg.inv(IW)

    Y = np.mat(np.matmul(W, X))
    R = np.matmul(Y, Y.H) / T
    C = np.matmul(Y, Y.T) / T
    Q = np.zeros((m * m * m * m, 1))
    index = 0

    for lx in range(m):
        Y1 = Y[lx, :]
        for kx in range(m):
            Yk1 = np.multiply(Y1, np.conj(Y[kx, :]))
            for jx in range(m):
                Yjk1 = np.multiply(Yk1, np.conj(Y[jx, :]))
                for ix in range(m):
                    Q[index] = np.matmul(Yjk1 / math.sqrt(T), Y[ix, :].T / math.sqrt(T)) \
                                - R[ix, jx] * R[lx, kx] - R[ix, kx] * R[lx, jx] \
                                - C[ix, lx] * np.conj(C[jx, kx])
                    index += 1

    D, U = np.linalg.eig(Q.reshape(m * m, m * m))
    Diag = abs(D)
    K = np.argsort(Diag)
    la = Diag[K]
    M = np.zeros((m, nem * m), dtype=complex)
    h = m * m - 1
    for u in range(0, nem * m, m):
        Z = U[:, K[h]].reshape((m, m))
        M[:, u:u + m] = la[h] * Z
        h -= 1

    B = np.array([[1, 0, 0], [0, 1, 1], [0, 0 - 1j, 0 + 1j]])
    Bt = np.mat(B).H

    encore = 1
    V = np.eye(m).astype(complex) if Wprev == 0 else np.linalg.inv(Wprev)

    while encore:
        encore = 0
        for p in range(m - 1):
            for q in range(p + 1, m):
                Ip = np.arange(p, nem * m, m)
                Iq = np.arange(q, nem * m, m)
                g = np.mat([M[p, Ip] - M[q, Iq], M[p, Iq], M[q, Ip]])
                temp = np.matmul(np.matmul(B, np.matmul(g, g.H)), Bt)
                D, vcp = np.linalg.eig(np.real(temp))
                K = np.argsort(D)
                angles = vcp[:, K[2]]
                if angles[0, 0] < 0:
                    angles = -angles
                c = np.sqrt(0.5 + angles[0, 0] / 2)
                s = 0.5 * (angles[1, 0] - 1j * angles[2, 0]) / c
                if abs(s) > seuil:
                    encore = 1
                    pair = [p, q]
                    G = np.mat([[c, -np.conj(s)], [s, c]])
                    V[:, pair] = np.matmul(V[:, pair], G)
                    M[pair, :] = np.matmul(G.H, M[pair, :])
                    temp1 = c * M[:, Ip] + s * M[:, Iq]
                    temp2 = -np.conj(s) * M[:, Ip] + c * M[:, Iq]
                    M[:, Ip] = temp1
                    M[:, Iq] = temp2

    A = np.matmul(IW, V)
    S = np.matmul(np.mat(V).H, Y)
    return A, S


class ICA_POH(BaseRPPGMethod):
    """ICA-based rPPG method（含 IR 单通道适配及 bug 修复）"""

    def __init__(self, fps: float = 30.0, lpf: float = 0.7, hpf: float = 2.5):
        super().__init__(fps)
        self.lpf = lpf
        self.hpf = hpf

    def extract_signal(self, roi_sequence: np.ndarray) -> np.ndarray:
        """
        Args:
            roi_sequence: (T, H, W) IR 序列 或 (T, H, W, 3) RGB 序列
        Returns:
            rppg_signal: (T,) rPPG 信号
        """
        frames = [roi_sequence[t] for t in range(roi_sequence.shape[0])]
        RGB = process_video(frames)   # (T, 3)，IR 已转为伪三通道
        return self._ica_poh(RGB, self.fps)

    def _ica_poh(self, RGB: np.ndarray, FS: float) -> np.ndarray:
        NyquistF = 0.5 * FS
        Lambda = 100

        # 归一化各通道
        BGRNorm = np.zeros_like(RGB, dtype=np.float64)
        for c in range(RGB.shape[1]):
            det = detrend(RGB[:, c], Lambda)
            std = np.std(det)
            BGRNorm[:, c] = (det - np.mean(det)) / (std + _EPS)

        _, S = ica(np.mat(BGRNorm).H, RGB.shape[1])   # S: (n_comp, T) as np.matrix

        # Bug fix 4: 在 HR 频段内选择功率最强的分量
        n_comp = S.shape[0]
        MaxPx = np.zeros(n_comp)
        for c in range(n_comp):
            # Bug fix 2: S[c,:] 是 np.matrix 行，转为 1D ndarray
            comp = np.asarray(S[c, :]).flatten()
            FF = np.fft.rfft(comp)                     # 1D rfft
            N = len(FF)
            # Bug fix 2: 使用 shape[0] 而非 shape[1]
            freqs_bpm = np.arange(N) / N * NyquistF * 60.0
            hr_mask = (freqs_bpm >= _HR_LOW_BPM) & (freqs_bpm <= _HR_HIGH_BPM)
            if hr_mask.any():
                Px = np.abs(FF[hr_mask]) ** 2
                MaxPx[c] = np.max(Px / (Px.sum() + _EPS))

        MaxComp = int(np.argmax(MaxPx))
        # Bug fix 3: 取整段信号而非首元素
        BVP_I = np.asarray(S[MaxComp, :]).flatten()

        B, A = signal.butter(3, [self.lpf / NyquistF, self.hpf / NyquistF], 'bandpass')
        BVP = signal.filtfilt(B, A, np.real(BVP_I).astype(np.float64))
        return BVP

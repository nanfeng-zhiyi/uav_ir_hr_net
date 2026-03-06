"""Baseline方法的基类"""
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional


class BaseRPPGMethod(ABC):
    """rPPG信号提取方法的基类"""
    
    def __init__(self, fps: float = 30.0):
        """
        Args:
            fps: 视频帧率（Hz）
        """
        self.fps = fps
    
    @abstractmethod
    def extract_signal(self, roi_sequence: np.ndarray) -> np.ndarray:
        """从ROI序列中提取rPPG信号
        
        Args:
            roi_sequence: (T, H, W) ROI视频序列
            
        Returns:
            rppg_signal: (T,) rPPG信号
        """
        pass
    
    def extract_mean_signal(self, roi_sequence: np.ndarray) -> np.ndarray:
        """提取ROI的平均像素值作为rPPG信号（最简单的baseline）
        
        Args:
            roi_sequence: (T, H, W) ROI视频序列
            
        Returns:
            signal: (T,) 平均像素值序列
        """
        return np.mean(roi_sequence, axis=(1, 2))


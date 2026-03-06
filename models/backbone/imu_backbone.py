"""IMU抗晃动辅助分支"""
import torch
import torch.nn as nn


class IMUBackbone(nn.Module):
    """IMU抗晃动辅助分支
    
    输入: (B, T, 6) 对齐后的IMU序列（三轴加速度+三轴角速度）
    输出: (B, T, 32) 每时刻的运动特征
    """
    def __init__(self, in_dim=6, conv_out_channels=32, 
                 gru_hidden=32, gru_layers=2, out_dim=32):
        super().__init__()
        # 1D CNN提取局部动态模式
        self.conv1d = nn.Conv1d(in_dim, conv_out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(conv_out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # BiGRU建模长期时序变化
        self.gru = nn.GRU(
            input_size=conv_out_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True
        )
        
        # Linear压缩维度
        self.linear = nn.Linear(gru_hidden * 2, out_dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, 6)
        Returns:
            F_imu: (B, T, 32)
        """
        # (B, T, 6) -> (B, 6, T)
        x = x.transpose(1, 2)
        
        # 1D CNN
        x = self.conv1d(x)
        x = self.bn(x)
        x = self.relu(x)
        
        # (B, 32, T) -> (B, T, 32)
        x = x.transpose(1, 2)
        
        # BiGRU
        x, _ = self.gru(x)
        
        # Linear压缩
        x = self.linear(x)
        
        return x


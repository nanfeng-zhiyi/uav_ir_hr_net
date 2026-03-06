"""心率回归头"""
import torch
import torch.nn as nn


class HRHead(nn.Module):
    """心率回归头
    
    输入: g (B, 256) 全局向量
    输出: HR_pred (B, 1) 预测心率值（bpm）
    """
    def __init__(self, in_dim=256, fc1_dim=128, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, fc1_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(fc1_dim, 1)
    
    def forward(self, g):
        """
        Args:
            g: (B, 256)
        Returns:
            HR_pred: (B, 1)
        """
        x = self.fc1(g)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


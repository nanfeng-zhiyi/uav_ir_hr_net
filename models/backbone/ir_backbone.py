"""红外时空特征提取主干（改进版：添加轻量注意力）"""
import torch
import torch.nn as nn
from ..attention import SEBlock, ECABlock, CoordinateAttention


class ResBlock(nn.Module):
    """残差块（带通道注意力）"""
    def __init__(self, in_channels, out_channels, use_attention='se'):
        """
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            use_attention: 注意力类型 ('se', 'eca', 或 None)
        """
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # 添加通道注意力
        if use_attention == 'se':
            self.attention = SEBlock(out_channels)
        elif use_attention == 'eca':
            self.attention = ECABlock(out_channels)
        else:
            self.attention = nn.Identity()
        
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
        
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.attention(out)  # 应用通道注意力
        out = out + identity
        out = self.relu(out)
        out = self.pool(out)
        return out


class IRBackbone(nn.Module):
    """红外时空特征提取主干（改进版：添加轻量注意力）
    
    输入: (B, T, 1, H, W) 预处理后的红外ROI序列
    输出: (B, T, 128) 每帧的时空特征
    
    改进点：
    1. 在ResBlock中添加SE/ECA通道注意力（使网络更关注对HR有贡献的通道）
    2. 在最后一层feature后添加Coordinate Attention（对NIR的细粒度对比变化更敏感）
    """
    def __init__(self, in_channels=1, stem_channels=32, 
                 resblock1_channels=64, resblock2_channels=128, out_dim=128,
                 resblock_attention='se', use_coordinate_attention=True):
        """
        Args:
            in_channels: 输入通道数
            stem_channels: Stem层通道数
            resblock1_channels: 第一个ResBlock的输出通道数
            resblock2_channels: 第二个ResBlock的输出通道数
            out_dim: 输出特征维度
            resblock_attention: ResBlock中的注意力类型 ('se', 'eca', 或 None)
            use_coordinate_attention: 是否在最后一层使用Coordinate Attention
        """
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # ResBlocks（带通道注意力）
        self.resblock1 = ResBlock(stem_channels, resblock1_channels, use_attention=resblock_attention)
        self.resblock2 = ResBlock(resblock1_channels, resblock2_channels, use_attention=resblock_attention)
        
        # Coordinate Attention（在最后一层feature后，GAP之前）
        if use_coordinate_attention:
            self.coord_attention = CoordinateAttention(resblock2_channels)
        else:
            self.coord_attention = nn.Identity()
        
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(resblock2_channels, out_dim)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, 1, H, W)
        Returns:
            F_ir: (B, T, 128)
        """
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        
        x = self.stem(x)
        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.coord_attention(x)  # 应用Coordinate Attention
        x = self.global_pool(x)
        x = x.view(B * T, -1)
        x = self.fc(x)
        
        x = x.view(B, T, -1)
        return x


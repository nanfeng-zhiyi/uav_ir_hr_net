"""时序融合编码器（改进版：使用多头时间注意力）"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .tcn import TCN
from ..attention import MultiHeadTemporalAttention


class TemporalFusionEncoder(nn.Module):
    """时序融合编码器（改进版）
    
    支持单分支（仅IR）和双分支（IR+IMU）两种模式
    使用改进的TCN（4层，kernel=7，dilation=[1,2,4,8]）和多头时间注意力
    
    输入: F_ir (B, T, 128), F_imu (B, T, 32) 或 None
    输出: H (B, T, 256) 序列特征, g (B, 256) 全局向量
    """
    def __init__(self, in_dim=160, temporal_conv_kernel=5, 
                 tcn_channels=None, tcn_kernel_size=7, tcn_dropout=0.2,
                 tcn_dilations=None, out_dim=256, use_imu_branch=True,
                 use_multi_head_attention=True, num_heads=4):
        """
        Args:
            in_dim: 输入特征维度
            temporal_conv_kernel: 初始时序卷积核大小
            tcn_channels: TCN各层通道数列表，例如 [160, 160, 160, 160] 表示4层
            tcn_kernel_size: TCN卷积核大小（推荐7，以获得更大的感受野）
            tcn_dropout: TCN的Dropout比率
            tcn_dilations: TCN膨胀率列表，如果为None则自动使用 [1, 2, 4, 8, ...]
            out_dim: 输出特征维度（应与TCN最后一层通道数匹配）
            use_imu_branch: 是否使用IMU分支
            use_multi_head_attention: 是否使用多头时间注意力（推荐True）
            num_heads: 注意力头数（默认4）
        """
        super().__init__()
        self.use_imu_branch = use_imu_branch
        
        # 短期局部节律建模
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(in_dim, in_dim, kernel_size=temporal_conv_kernel, padding=temporal_conv_kernel//2),
            nn.BatchNorm1d(in_dim),
            nn.ReLU(inplace=True)
        )
        
        # 长期依赖建模 - 使用改进的TCN
        if tcn_channels is None:
            # 默认配置：4层TCN，每层160通道，kernel=7，dilation=[1,2,4,8]
            tcn_channels = [160, 160, 160, 160]
        
        if tcn_dilations is None:
            # 默认膨胀率序列：1, 2, 4, 8
            tcn_dilations = [1, 2, 4, 8]
        
        # TCN处理：输入维度为in_dim，输出维度为tcn_channels[-1]
        self.tcn = TCN(
            num_inputs=in_dim,
            num_channels=tcn_channels,
            kernel_size=tcn_kernel_size,
            dropout=tcn_dropout,
            dilations=tcn_dilations
        )
        
        # 投影层：将TCN输出投影到目标维度
        tcn_out_dim = tcn_channels[-1]
        if tcn_out_dim != out_dim:
            self.projection = nn.Sequential(
                nn.Conv1d(tcn_out_dim, out_dim, kernel_size=1),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(inplace=True)
            )
        else:
            self.projection = nn.Identity()
        
        # 时间注意力池化（改进版：使用多头注意力）
        self.use_multi_head_attention = use_multi_head_attention
        if use_multi_head_attention:
            self.attention = MultiHeadTemporalAttention(
                in_dim=out_dim,
                num_heads=num_heads,
                dropout=0.1
            )
        else:
            # 简单的单头注意力（向后兼容）
            self.attention = nn.Linear(out_dim, 1)
    
    def forward(self, F_ir, F_imu=None):
        """
        Args:
            F_ir: (B, T, 128) IR特征
            F_imu: (B, T, 32) IMU特征，当use_imu_branch=False时可设为None
        Returns:
            H: (B, T, 256) 序列特征
            g: (B, 256) 全局向量
        """
        # 特征拼接或直接使用IR特征
        if self.use_imu_branch:
            if F_imu is None:
                raise ValueError("IMU branch is enabled but F_imu is None")
            F_cat = torch.cat([F_ir, F_imu], dim=-1)  # (B, T, 160)
        else:
            F_cat = F_ir  # (B, T, 128)
        
        # TemporalConv: (B, T, in_dim) -> (B, in_dim, T) -> (B, T, in_dim)
        x = F_cat.transpose(1, 2)  # (B, in_dim, T)
        x = self.temporal_conv(x)  # (B, in_dim, T)
        
        # TCN: (B, in_dim, T) -> (B, tcn_out_dim, T)
        x = self.tcn(x)  # (B, tcn_out_dim, T)
        
        # 投影到目标维度: (B, tcn_out_dim, T) -> (B, out_dim, T)
        x = self.projection(x)  # (B, out_dim, T)
        
        # 转回 (B, T, out_dim) 格式
        H = x.transpose(1, 2)  # (B, T, out_dim)
        
        # 时间注意力池化（改进版：使用多头注意力）
        if self.use_multi_head_attention:
            # 使用多头时间注意力
            g, _ = self.attention(H)  # g: (B, out_dim), 忽略attn_weights
        else:
            # 简单的单头注意力（向后兼容）
            attn_weights = self.attention(H)  # (B, T, 1)
            attn_weights = F.softmax(attn_weights, dim=1)
            g = torch.sum(attn_weights * H, dim=1)  # (B, out_dim)
        
        return H, g


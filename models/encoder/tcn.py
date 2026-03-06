"""Temporal Convolutional Network (TCN) 模块"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBlock(nn.Module):
    """标准TCN残差块（改进版）
    
    按照标准TCN论文实现：
    - Conv1d → BN → ReLU → Dropout
    - 残差连接
    - 每个块包含两个这样的卷积层
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super().__init__()
        # 第一层：Conv1d → BN → ReLU → Dropout
        # 使用对称padding以保持序列长度
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(n_outputs)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(dropout)

        # 第二层：Conv1d → BN → ReLU → Dropout
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(n_outputs)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(dropout)
        
        # 存储padding值，用于可能的裁剪
        self.padding = padding

        # 残差连接的downsample层（如果输入输出维度不同）
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.init_weights()

    def init_weights(self):
        """初始化权重"""
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        """
        Args:
            x: (B, C, T) 输入特征
        Returns:
            out: (B, C, T) 输出特征
        """
        # 第一层
        out = self.conv1(x)
        # 如果输出长度大于输入，裁剪到相同长度（处理padding导致的长度增加）
        if out.size(2) > x.size(2):
            out = out[:, :, :x.size(2)]
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        
        # 第二层
        out = self.conv2(out)
        # 如果输出长度大于输入，裁剪到相同长度
        if out.size(2) > x.size(2):
            out = out[:, :, :x.size(2)]
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.dropout2(out)
        
        # 残差连接
        res = x if self.downsample is None else self.downsample(x)
        # 确保out和res的长度相同
        if out.size(2) != res.size(2):
            min_len = min(out.size(2), res.size(2))
            out = out[:, :, :min_len]
            res = res[:, :, :min_len]
        out = out + res
        return out


class TCN(nn.Module):
    """Temporal Convolutional Network (改进版)
    
    使用膨胀卷积和残差连接来捕获长期时序依赖
    改进点：
    - 使用标准TCN Block结构（Conv1d → BN → ReLU → Dropout）
    - 支持更大的kernel size（7）和更深的层数（4层）
    - 感受野计算：RF ≈ 1 + (kernel-1) × sum(dilations)
      对于4层，dilation=[1,2,4,8]，kernel=7：
      RF ≈ 1 + 6 × (1+2+4+8) = 1 + 6 × 15 = 91帧（基本覆盖96帧窗口）
    """
    def __init__(self, num_inputs, num_channels, kernel_size=7, dropout=0.2, dilations=None):
        """
        Args:
            num_inputs: 输入特征维度
            num_channels: 每层的通道数列表，例如 [160, 160, 160, 160] 表示4层，每层160通道
            kernel_size: 卷积核大小（推荐7，以获得更大的感受野）
            dropout: Dropout比率
            dilations: 膨胀率列表，如果为None则自动使用 [1, 2, 4, 8, ...]
        """
        super().__init__()
        layers = []
        num_levels = len(num_channels)
        
        # 如果没有指定dilations，使用默认的指数增长序列
        if dilations is None:
            dilations = [2 ** i for i in range(num_levels)]  # [1, 2, 4, 8, ...]
        elif len(dilations) != num_levels:
            raise ValueError(f"dilations长度({len(dilations)})必须等于num_channels长度({num_levels})")
        
        for i in range(num_levels):
            dilation_size = dilations[i]
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            # 计算padding以保持序列长度不变
            # 对于dilated convolution，padding = (kernel_size - 1) * dilation_size / 2
            # 使用整数除法，然后在forward中裁剪多余部分
            padding = ((kernel_size - 1) * dilation_size) // 2
            layers += [TemporalBlock(in_channels, out_channels, kernel_size,
                                     stride=1, dilation=dilation_size, padding=padding,
                                     dropout=dropout)]

        self.network = nn.Sequential(*layers)
        
        # 计算感受野（用于信息输出）
        self.receptive_field = 1 + (kernel_size - 1) * sum(dilations)

    def forward(self, x):
        """
        Args:
            x: (B, C, T) 输入特征，其中C=num_inputs
        Returns:
            out: (B, C_out, T) 输出特征，其中C_out=num_channels[-1]
        """
        return self.network(x)


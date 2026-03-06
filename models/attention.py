"""轻量注意力模块"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (SE) 通道注意力模块
    
    参数量极小，但能显著提升网络对重要通道的关注
    """
    def __init__(self, channels, reduction=16):
        """
        Args:
            channels: 输入通道数
            reduction: 压缩比例（默认16）
        """
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W) 加权后的特征
        """
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ECABlock(nn.Module):
    """Efficient Channel Attention (ECA) 模块
    
    相比SE，ECA使用1D卷积替代全连接层，参数量更少
    """
    def __init__(self, channels, k_size=3):
        """
        Args:
            channels: 输入通道数
            k_size: 1D卷积核大小（默认3）
        """
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 自适应选择卷积核大小
        k_size = int(abs((torch.log2(torch.tensor(channels, dtype=torch.float32)) + 1) / 2))
        k_size = k_size if k_size % 2 else k_size + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W) 加权后的特征
        """
        b, c, _, _ = x.size()
        y = self.avg_pool(x)  # (B, C, 1, 1)
        y = y.view(b, 1, c)  # (B, 1, C)
        y = self.conv(y)  # (B, 1, C)
        y = self.sigmoid(y)
        y = y.view(b, c, 1, 1)  # (B, C, 1, 1)
        return x * y.expand_as(x)


class CoordinateAttention(nn.Module):
    """Coordinate Attention (CA) 模块
    
    同时关注通道和空间位置，对NIR的细粒度对比变化更敏感
    类似SS-Net中使用的注意力机制
    """
    def __init__(self, channels, reduction=32):
        """
        Args:
            channels: 输入通道数
            reduction: 压缩比例（默认32）
        """
        super().__init__()
        # 通道压缩
        self.conv_h = nn.Conv2d(channels, channels // reduction, 1)
        self.conv_w = nn.Conv2d(channels, channels // reduction, 1)
        
        # 空间注意力
        self.conv_h_out = nn.Conv2d(channels // reduction, channels, 1)
        self.conv_w_out = nn.Conv2d(channels // reduction, channels, 1)
        
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W)
        Returns:
            out: (B, C, H, W) 加权后的特征
        """
        b, c, h, w = x.size()
        
        # 水平方向池化 (H, W) -> (H, 1)
        x_h = F.adaptive_avg_pool2d(x, (h, 1))  # (B, C, H, 1)
        x_h = self.conv_h(x_h)  # (B, C//r, H, 1)
        x_h = self.relu(x_h)
        x_h = self.conv_h_out(x_h)  # (B, C, H, 1)
        x_h = self.sigmoid(x_h)
        
        # 垂直方向池化 (H, W) -> (1, W)
        x_w = F.adaptive_avg_pool2d(x, (1, w))  # (B, C, 1, W)
        x_w = self.conv_w(x_w)  # (B, C//r, 1, W)
        x_w = self.relu(x_w)
        x_w = self.conv_w_out(x_w)  # (B, C, 1, W)
        x_w = self.sigmoid(x_w)
        
        # 应用注意力
        out = x * x_h * x_w
        return out


class MultiHeadTemporalAttention(nn.Module):
    """多头时间注意力池化模块
    
    用于Temporal Fusion，替代简单的mean pooling
    使HR Head能够关注关键时间片段，在有晃动、遮挡时更稳定
    """
    def __init__(self, in_dim, num_heads=4, dropout=0.1):
        """
        Args:
            in_dim: 输入特征维度
            num_heads: 注意力头数（默认4）
            dropout: Dropout比率
        """
        super().__init__()
        assert in_dim % num_heads == 0, f"in_dim({in_dim})必须能被num_heads({num_heads})整除"
        
        self.in_dim = in_dim
        self.num_heads = num_heads
        self.head_dim = in_dim // num_heads
        
        # 查询、键、值投影
        self.q_proj = nn.Linear(in_dim, in_dim)
        self.k_proj = nn.Linear(in_dim, in_dim)
        self.v_proj = nn.Linear(in_dim, in_dim)
        
        # 输出投影
        self.out_proj = nn.Linear(in_dim, in_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x):
        """
        Args:
            x: (B, T, in_dim) 时序特征
        Returns:
            g: (B, in_dim) 全局向量（加权池化后的特征）
            attn_weights: (B, num_heads, T) 注意力权重（用于可视化）
        """
        B, T, D = x.size()
        
        # 投影到Q, K, V
        Q = self.q_proj(x)  # (B, T, in_dim)
        K = self.k_proj(x)  # (B, T, in_dim)
        V = self.v_proj(x)  # (B, T, in_dim)
        
        # 重塑为多头
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, num_heads, T, head_dim)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, num_heads, T, head_dim)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # (B, num_heads, T, head_dim)
        
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, num_heads, T, T)
        attn_weights = F.softmax(scores, dim=-1)  # (B, num_heads, T, T)
        attn_weights = self.dropout(attn_weights)
        
        # 应用注意力到值
        attn_output = torch.matmul(attn_weights, V)  # (B, num_heads, T, head_dim)
        
        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, D)  # (B, T, in_dim)
        
        # 输出投影
        g = self.out_proj(attn_output)  # (B, T, in_dim)
        
        # 时间维度池化：使用注意力权重加权求和
        # 计算每个时间步的重要性（使用注意力权重的平均值）
        # attn_weights: (B, num_heads, T, T)，对每个query，计算其对应的key的注意力
        # 我们使用自注意力，所以取对角线或平均所有key的注意力
        attn_weights_mean = attn_weights.mean(dim=1)  # (B, T, T) 平均所有头
        # 计算每个时间步的总注意力（作为重要性权重）
        importance = attn_weights_mean.mean(dim=-1)  # (B, T) 每个时间步的重要性
        importance = F.softmax(importance, dim=1).unsqueeze(-1)  # (B, T, 1) 归一化
        
        # 加权求和
        g = (g * importance).sum(dim=1)  # (B, in_dim)
        
        return g, attn_weights_mean


"""UAV-IR心率检测网络完整模型"""
import torch
import torch.nn as nn
from .backbone import IRBackbone, IMUBackbone
from .encoder import TemporalFusionEncoder
from .heads import HRHead


class UAVIRHRNet(nn.Module):
    """多模态时空编码 + 多任务联合预测的UAV-IR心率检测网络
    
    支持单分支（仅IR）和双分支（IR+IMU）两种模式
    """
    def __init__(self, config=None):
        super().__init__()
        if config is None:
            from ..config import Config
            config = Config()
        
        self.use_imu_branch = config.USE_IMU_BRANCH
        
        # IR Backbone (必需，改进版：添加轻量注意力)
        self.ir_backbone = IRBackbone(
            in_channels=config.IR_IN_CHANNELS,
            stem_channels=config.IR_STEM_CHANNELS,
            resblock1_channels=config.IR_RESBLOCK1_CHANNELS,
            resblock2_channels=config.IR_RESBLOCK2_CHANNELS,
            out_dim=config.IR_OUT_DIM,
            resblock_attention=getattr(config, 'IR_RESBLOCK_ATTENTION', 'se'),
            use_coordinate_attention=getattr(config, 'IR_USE_COORDINATE_ATTENTION', True)
        )
        
        # IMU Backbone (可选)
        if self.use_imu_branch:
            self.imu_backbone = IMUBackbone(
                in_dim=config.IMU_DIM,
                conv_out_channels=config.IMU_CONV_OUT_CHANNELS,
                gru_hidden=config.IMU_GRU_HIDDEN,
                gru_layers=config.IMU_GRU_LAYERS,
                out_dim=config.IMU_OUT_DIM
            )
        else:
            self.imu_backbone = None
        
        # 动态获取融合输入维度和TCN通道数
        if hasattr(config, 'get_fusion_in_dim'):
            fusion_in_dim = config.get_fusion_in_dim()
        else:
            # 向后兼容：如果没有get_fusion_in_dim方法，使用旧逻辑
            fusion_in_dim = config.FUSION_IN_DIM if self.use_imu_branch else config.IR_OUT_DIM
        
        if hasattr(config, 'get_tcn_channels'):
            tcn_channels = config.get_tcn_channels()
        else:
            # 向后兼容：如果没有get_tcn_channels方法，使用旧逻辑
            tcn_channels = getattr(config, 'TCN_CHANNELS', [160, 160, 160, 160])
        
        # Encoder (改进版：使用改进的TCN和多头时间注意力)
        self.encoder = TemporalFusionEncoder(
            in_dim=fusion_in_dim,
            temporal_conv_kernel=config.TEMPORAL_CONV_KERNEL,
            tcn_channels=tcn_channels,
            tcn_kernel_size=config.TCN_KERNEL_SIZE,
            tcn_dropout=config.TCN_DROPOUT,
            tcn_dilations=getattr(config, 'TCN_DILATIONS', None),
            out_dim=config.ENCODER_OUT_DIM,
            use_imu_branch=self.use_imu_branch,
            use_multi_head_attention=getattr(config, 'USE_MULTI_HEAD_ATTENTION', True),
            num_heads=getattr(config, 'TEMPORAL_ATTENTION_NUM_HEADS', 4)
        )
        
        # HR Head（唯一输出）
        self.hr_head = HRHead(
            in_dim=config.ENCODER_OUT_DIM,
            fc1_dim=config.HR_FC1_DIM,
            dropout=config.HR_DROPOUT
        )
        
    
    def forward(self, ir_roi, imu_data=None):
        """
        Args:
            ir_roi: (B, T, 1, H, W) 预处理后的红外ROI序列
            imu_data: (B, T, 6) 对齐后的IMU序列，当use_imu_branch=False时可设为None
        Returns:
            hr_pred: (B, 1) 预测心率
            waveform_pred: (B, T) 预测波形，如果USE_WAVEFORM_HEAD=False则为None
            sqi: (B, 1) 信号质量指数，如果USE_SQI_HEAD=False则为None
        """
        # IR特征提取
        F_ir = self.ir_backbone(ir_roi)  # (B, T, 128)
        
        # IMU特征提取（如果启用）
        if self.use_imu_branch:
            if imu_data is None:
                raise ValueError("IMU branch is enabled but imu_data is None")
            F_imu = self.imu_backbone(imu_data)  # (B, T, 32)
        else:
            F_imu = None
        
        # 时序融合编码
        H, g = self.encoder(F_ir, F_imu)  # H: (B, T, 256), g: (B, 256)
        
        # HR 预测
        hr_pred = self.hr_head(g)  # (B, 1)
        return hr_pred


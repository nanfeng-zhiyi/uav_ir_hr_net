"""推理脚本 - 使用训练好的模型进行心率检测"""
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径，以便导入 uav_ir_hrnet 模块
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root.parent))

import torch
import numpy as np
import cv2
from uav_ir_hrnet import UAVIRHRNet
from uav_ir_hrnet.config import Config
from uav_ir_hrnet.data import preprocess_ir_roi


def load_model(checkpoint_path, config=None, device='cuda'):
    """加载训练好的模型
    
    Args:
        checkpoint_path: 模型检查点路径
        config: 配置对象，如果为None则从检查点加载
        device: 设备 ('cuda' 或 'cpu')
    
    Returns:
        加载的模型
    """
    if config is None:
        config = Config()
    
    # 创建模型
    model = UAVIRHRNet(config)
    model = model.to(device)
    
    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 处理不同的检查点格式
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model


def preprocess_video(video_path, roi_coords=None, target_size=(64, 64), fps=30):
    """从视频文件中提取并预处理IR ROI序列
    
    Args:
        video_path: 视频文件路径
        roi_coords: ROI坐标 (x, y, w, h)，如果为None则使用整个帧
        target_size: 目标ROI尺寸 (H, W)
        fps: 视频帧率
    
    Returns:
        ir_sequence: (T, H, W) 预处理后的IR序列
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 转换为灰度图
        if len(frame.shape) == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 提取ROI
        if roi_coords is not None:
            x, y, w, h = roi_coords
            roi = frame[y:y+h, x:x+w]
        else:
            roi = frame
        
        # 调整大小
        roi = cv2.resize(roi, target_size[::-1])  # (W, H)
        frames.append(roi)
    
    cap.release()
    
    # 转换为numpy数组
    ir_sequence = np.stack(frames, axis=0)  # (T, H, W)
    
    # 预处理
    ir_sequence = preprocess_ir_roi(ir_sequence)
    
    return ir_sequence


def predict_hr(model, ir_sequence, imu_data=None, device='cuda', window_size=None, stride=None):
    """使用模型预测心率
    
    Args:
        model: 训练好的模型
        ir_sequence: (T, H, W) IR序列
        imu_data: (T, 6) IMU序列，可选
        device: 设备
        window_size: 滑动窗口大小，如果为None则使用整个序列
        stride: 滑动窗口步长，如果为None则使用window_size
    
    Returns:
        hr_pred: 预测的心率 (bpm)
        waveform_pred: 预测的波形 (T,)
        sqi: 信号质量指数 [0, 1]
    """
    model.eval()
    
    T = ir_sequence.shape[0]
    
    # 如果指定了窗口大小，使用滑动窗口
    if window_size is not None:
        if stride is None:
            stride = window_size
        
        hr_preds = []
        waveform_preds = []
        sqi_preds = []
        
        for start_idx in range(0, T - window_size + 1, stride):
            end_idx = start_idx + window_size
            
            # 提取窗口
            ir_window = ir_sequence[start_idx:end_idx]  # (window_size, H, W)
            imu_window = imu_data[start_idx:end_idx] if imu_data is not None else None
            
            # 转换为tensor并添加batch和channel维度
            ir_tensor = torch.from_numpy(ir_window).float().unsqueeze(0).unsqueeze(2)  # (1, window_size, 1, H, W)
            ir_tensor = ir_tensor.to(device)
            
            if imu_window is not None:
                imu_tensor = torch.from_numpy(imu_window).float().unsqueeze(0)  # (1, window_size, 6)
                imu_tensor = imu_tensor.to(device)
            else:
                imu_tensor = None
            
            # 推理
            with torch.no_grad():
                hr_pred, waveform_pred, sqi = model(ir_tensor, imu_tensor)
            
            hr_preds.append(hr_pred.cpu().numpy()[0, 0])
            if waveform_pred is not None:
                waveform_preds.append(waveform_pred.cpu().numpy()[0])
            if sqi is not None:
                sqi_preds.append(sqi.cpu().numpy()[0, 0])
        
        # 平均所有窗口的预测结果
        hr_pred = np.mean(hr_preds)
        waveform_pred = np.mean(waveform_preds, axis=0) if len(waveform_preds) > 0 else None
        sqi = np.mean(sqi_preds) if len(sqi_preds) > 0 else None
        
    else:
        # 使用整个序列
        ir_tensor = torch.from_numpy(ir_sequence).float().unsqueeze(0).unsqueeze(2)  # (1, T, 1, H, W)
        ir_tensor = ir_tensor.to(device)
        
        if imu_data is not None:
            imu_tensor = torch.from_numpy(imu_data).float().unsqueeze(0)  # (1, T, 6)
            imu_tensor = imu_tensor.to(device)
        else:
            imu_tensor = None
        
        # 推理
        with torch.no_grad():
            hr_pred, waveform_pred, sqi = model(ir_tensor, imu_tensor)
        
        hr_pred = hr_pred.cpu().numpy()[0, 0]
        waveform_pred = waveform_pred.cpu().numpy()[0] if waveform_pred is not None else None
        sqi = sqi.cpu().numpy()[0, 0] if sqi is not None else None
    
    return hr_pred, waveform_pred, sqi


def main():
    """主函数 - 推理示例"""
    import argparse
    
    parser = argparse.ArgumentParser(description='UAV-IR心率检测推理')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--video', type=str, required=True, help='输入视频路径')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径（可选）')
    parser.add_argument('--roi', type=int, nargs=4, default=None, metavar=('X', 'Y', 'W', 'H'), 
                        help='ROI坐标 (x, y, w, h)')
    parser.add_argument('--window_size', type=int, default=None, help='滑动窗口大小（可选）')
    parser.add_argument('--stride', type=int, default=None, help='滑动窗口步长（可选）')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help='设备')
    parser.add_argument('--use_imu_branch', action='store_true', help='是否使用IMU分支')
    
    args = parser.parse_args()
    
    # 加载配置
    config = Config()
    if args.config is not None:
        # 如果提供了配置文件，可以在这里加载
        pass
    
    config.USE_IMU_BRANCH = args.use_imu_branch
    config.DEVICE = args.device
    
    # 加载模型
    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, config=config, device=args.device)
    print("Model loaded successfully!")
    
    # 预处理视频
    print(f"Processing video: {args.video}...")
    ir_sequence = preprocess_video(
        args.video,
        roi_coords=args.roi,
        target_size=(64, 64)
    )
    print(f"Extracted {ir_sequence.shape[0]} frames")
    
    # 推理
    print("Running inference...")
    hr_pred, waveform_pred, sqi = predict_hr(
        model,
        ir_sequence,
        imu_data=None,  # 单分支模式下不需要IMU数据
        device=args.device,
        window_size=args.window_size,
        stride=args.stride
    )
    
    # 输出结果
    print("\n" + "="*50)
    print("Prediction Results:")
    print("="*50)
    print(f"Predicted HR: {hr_pred:.2f} bpm")
    if sqi is not None:
        print(f"Signal Quality Index (SQI): {sqi:.4f}")
    if waveform_pred is not None:
        print(f"Waveform length: {len(waveform_pred)}")
    print("="*50)


if __name__ == '__main__':
    main()


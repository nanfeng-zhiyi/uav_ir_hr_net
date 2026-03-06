import os
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import cv2
import torch

from config import Config

try:
    from uav_ir_hrnet import UAVIRHRNet
except Exception:
    UAVIRHRNet = None

def load_model(checkpoint_path: Optional[str] = None, device: Optional[str] = None):
    cfg = Config()
    device = device or cfg.DEVICE
    if UAVIRHRNet is None:
        print("Warning: cannot import UAVIRHRNet from package. Make sure package is installable.")
        return None
    model = UAVIRHRNet(cfg).to(device)
    ckpt_path = Path(checkpoint_path) if checkpoint_path else cfg.DEFAULT_CHECKPOINT_PATH
    try:
        if ckpt_path.exists():
            checkpoint = torch.load(str(ckpt_path), map_location=device)
            state = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state, strict=False)
            print(f"Loaded checkpoint from {ckpt_path}")
        else:
            print(f"No checkpoint found at {ckpt_path}, model constructed with random weights.")
    except Exception as e:
        print(f"Warning: failed to load checkpoint {ckpt_path}: {e}")
    model.eval()
    return model

def predict_from_video(model, video_path: str, start_time: float = 0.0) -> Tuple[float, str]:
    cfg = Config()
    if model is None:
        return _heuristic_hr_from_video(video_path, cfg), "模型不可用，使用亮度启发式估计"
    if not Path(video_path).exists():
        raise ValueError(f"视频文件不存在: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("无法打开视频文件")
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg.FPS_IR
    start_frame = int(max(0, start_time) * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    max_frames = int(getattr(cfg, 'TEST_WINDOW_FRAMES', 300))
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        target_size = (int(cfg.ROI_TARGET_SIZE[1]), int(cfg.ROI_TARGET_SIZE[0]))
        resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_LINEAR)
        frames.append(resized)
    cap.release()
    if len(frames) == 0:
        raise ValueError("未从视频中读取到任何帧")
    arr = np.stack(frames, axis=0).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(cfg.DEVICE)
    try:
        with torch.no_grad():
            out = model(tensor, imu_data=None)
        if isinstance(out, torch.Tensor):
            vals = out.detach().cpu().numpy()
            hr = float(vals.mean()) if vals.size > 1 else float(vals.item())
        elif isinstance(out, (list, tuple)):
            candidate = out[0]
            hr = float(candidate.detach().cpu().numpy().mean()) if hasattr(candidate, "detach") else float(np.asarray(candidate).mean())
        else:
            hr = float(np.asarray(out).mean())
        return hr, f"模型推理成功 (frames={len(frames)})"
    except Exception as e:
        hr_est = _heuristic_hr_from_array(arr)
        return hr_est, f"模型推理失败，使用亮度启发式估计: {e}"

def _heuristic_hr_from_video(video_path: str, cfg: Config) -> float:
    cap = cv2.VideoCapture(str(video_path))
    vals = []
    count = 0
    while count < 30:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vals.append(float(gray.mean()))
        count += 1
    cap.release()
    if len(vals) == 0:
        return 60.0
    return _heuristic_hr_from_array(np.array(vals))

def _heuristic_hr_from_array(arr: np.ndarray) -> float:
    mean_brightness = float(arr.mean())
    hr = 60.0 + (mean_brightness - 0.5) * 40.0
    return float(max(30.0, min(180.0, hr)))


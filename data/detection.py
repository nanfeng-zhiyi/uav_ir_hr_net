"""人体检测模块 - 使用torchvision检测器在IR帧中检测人体边界框"""
import numpy as np
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from typing import Tuple, List, Optional, Union
import warnings


class HumanDetector:
    """人体检测器基类"""
    
    def __init__(self, confidence_threshold: float = 0.5, device: str = 'cpu'):
        """
        Args:
            confidence_threshold: 置信度阈值，低于此值的检测将被标记为无效
            device: 计算设备 ('cpu' 或 'cuda')
        """
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.model = None
    
    def detect(self, ir_frame: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """
        在IR帧中检测人体边界框
        
        Args:
            ir_frame: IR图像帧 (H, W) 或 (H, W, 1)，值域通常为 [0, 255] 或 [0, 1]
        
        Returns:
            bbox: 边界框 [x1, y1, x2, y2]，如果未检测到或置信度低则返回 None
            confidence: 检测置信度，如果未检测到则返回 0.0
        """
        raise NotImplementedError
    
    def detect_batch(self, ir_frames: np.ndarray) -> Tuple[List[Optional[np.ndarray]], np.ndarray]:
        """
        批量检测人体边界框
        
        Args:
            ir_frames: IR图像序列 (N, H, W) 或 (N, H, W, 1)
        
        Returns:
            bboxes: 边界框列表，每个元素为 [x1, y1, x2, y2] 或 None
            confidences: 置信度数组 (N,)
        """
        N = len(ir_frames)
        bboxes = []
        confidences = np.zeros(N, dtype=np.float32)
        
        for i, frame in enumerate(ir_frames):
            bbox, conf = self.detect(frame)
            bboxes.append(bbox)
            confidences[i] = conf
        
        return bboxes, confidences


class TorchVisionDetector(HumanDetector):
    """基于torchvision的Fapythonster R-CNN人体检测器"""
    
    def __init__(
        self,
        model_name: str = 'fasterrcnn_resnet50_fpn',
        confidence_threshold: float = 0.5,
        device: str = 'cpu'
    ):
        """
        Args:
            model_name: 模型名称，目前支持 'fasterrcnn_resnet50_fpn'
            confidence_threshold: 置信度阈值
            device: 计算设备
        """
        super().__init__(confidence_threshold, device)
        self.model_name = model_name
        self._load_model()
    
    def _load_model(self):
        """加载torchvision检测模型"""
        try:
            if self.model_name == 'fasterrcnn_resnet50_fpn':
                weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
                self.model = fasterrcnn_resnet50_fpn(weights=weights)
                self.model.eval()
                self.model.to(self.device)
                print(f"Loaded torchvision model: {self.model_name}")
            else:
                raise ValueError(f"Unknown model name: {self.model_name}")
        except Exception as e:
            raise ImportError(f"Failed to load torchvision model: {e}")
    
    def detect(self, ir_frame: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """
        使用torchvision检测器检测人体
        
        Args:
            ir_frame: IR图像帧 (H, W) 或 (H, W, 1)
        
        Returns:
            bbox: 边界框 [x1, y1, x2, y2]，如果未检测到或置信度低则返回 None
            confidence: 检测置信度
        """
        # 预处理图像
        if len(ir_frame.shape) == 2:
            # (H, W) -> (H, W, 3) 转换为RGB格式
            img = np.stack([ir_frame] * 3, axis=-1)
        elif ir_frame.shape[2] == 1:
            img = np.repeat(ir_frame, 3, axis=2)
        else:
            img = ir_frame
        
        # 确保值域在 [0, 255]
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
        
        # 转换为torch tensor: (H, W, 3) -> (3, H, W) 并归一化到 [0, 1]
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.to(self.device)
        
        # 检测 (person class id = 1 in COCO)
        with torch.no_grad():
            predictions = self.model([img_tensor])
        
        if len(predictions) == 0 or len(predictions[0]['boxes']) == 0:
            return None, 0.0
        
        # 过滤出person类别 (class_id = 1)
        boxes = predictions[0]['boxes'].cpu().numpy()
        labels = predictions[0]['labels'].cpu().numpy()
        scores = predictions[0]['scores'].cpu().numpy()
        
        # 只保留person类别
        person_mask = labels == 1
        if not person_mask.any():
            return None, 0.0
        
        person_boxes = boxes[person_mask]
        person_scores = scores[person_mask]
        
        # 获取置信度最高的检测框
        best_idx = np.argmax(person_scores)
        confidence = float(person_scores[best_idx])
        
        if confidence < self.confidence_threshold:
            return None, confidence
        
        # 提取边界框 [x1, y1, x2, y2]
        bbox = person_boxes[best_idx].astype(np.float32)
        
        return bbox, confidence


class CenterNetDetector(HumanDetector):
    """CenterNet人体检测器（占位实现）"""
    
    def __init__(
        self,
        model_name: str = 'ctdet_coco_dla_2x',
        confidence_threshold: float = 0.5,
        device: str = 'cpu'
    ):
        """
        Args:
            model_name: CenterNet模型名称
            confidence_threshold: 置信度阈值
            device: 计算设备
        """
        super().__init__(confidence_threshold, device)
        self.model_name = model_name
        warnings.warn(
            "CenterNet detector is not fully implemented. "
            "Using TorchVisionDetector instead. "
            "Please provide CenterNet implementation if needed."
        )
        # 使用TorchVisionDetector作为后备
        self.fallback_detector = TorchVisionDetector(
            confidence_threshold=confidence_threshold,
            device=device
        )
    
    def detect(self, ir_frame: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """
        使用CenterNet检测人体（当前使用后备检测器）
        
        Args:
            ir_frame: IR图像帧 (H, W) 或 (H, W, 1)
        
        Returns:
            bbox: 边界框 [x1, y1, x2, y2]，如果未检测到或置信度低则返回 None
            confidence: 检测置信度
        """
        return self.fallback_detector.detect(ir_frame)


def detect_humans_in_ir_sequence(
    ir_frames: np.ndarray,
    detector_type: str = 'torchvision',
    model_name: Optional[str] = None,
    confidence_threshold: float = 0.5,
    device: str = 'cpu',
    return_valid_mask: bool = True
) -> Union[
    Tuple[List[Optional[np.ndarray]], np.ndarray],
    Tuple[List[Optional[np.ndarray]], np.ndarray, np.ndarray]
]:
    """
    在IR序列中检测人体边界框
    
    Args:
        ir_frames: IR图像序列 (N, H, W) 或 (N, H, W, 1)
        detector_type: 检测器类型 ('torchvision' 或 'centernet')
        model_name: 模型名称或路径，如果为None则使用默认值
        confidence_threshold: 置信度阈值，低于此值的检测将被标记为无效
        device: 计算设备
        return_valid_mask: 是否返回有效帧掩码
    
    Returns:
        bboxes: 边界框列表，每个元素为 [x1, y1, x2, y2] 或 None
        confidences: 置信度数组 (N,)
        valid_mask: 有效帧掩码 (N,)，仅当 return_valid_mask=True 时返回
    """
    # 创建检测器
    if detector_type.lower() == 'torchvision':
        if model_name is None:
            model_name = 'fasterrcnn_resnet50_fpn'
        detector = TorchVisionDetector(
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            device=device
        )
    elif detector_type.lower() == 'centernet':
        if model_name is None:
            model_name = 'ctdet_coco_dla_2x'
        detector = CenterNetDetector(
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            device=device
        )
    else:
        raise ValueError(f"Unknown detector type: {detector_type}. Use 'torchvision' or 'centernet'.")
    
    # 批量检测
    bboxes, confidences = detector.detect_batch(ir_frames)
    
    # 生成有效帧掩码（置信度高于阈值的帧为有效）
    valid_mask = confidences >= confidence_threshold
    
    if return_valid_mask:
        return bboxes, confidences, valid_mask
    else:
        return bboxes, confidences


def filter_invalid_detections(
    ir_frames: np.ndarray,
    bboxes: List[Optional[np.ndarray]],
    confidences: np.ndarray,
    confidence_threshold: float = 0.5
) -> Tuple[np.ndarray, List[Optional[np.ndarray]], np.ndarray]:
    """
    根据检测置信度过滤无效帧
    
    Args:
        ir_frames: IR图像序列 (N, H, W)
        bboxes: 边界框列表
        confidences: 置信度数组 (N,)
        confidence_threshold: 置信度阈值
    
    Returns:
        ir_frames_filtered: 过滤后的IR序列
        bboxes_filtered: 过滤后的边界框列表
        valid_mask: 有效帧掩码 (N,)
    """
    valid_mask = confidences >= confidence_threshold
    valid_indices = np.where(valid_mask)[0]
    
    ir_frames_filtered = ir_frames[valid_indices]
    bboxes_filtered = [bboxes[i] for i in valid_indices]
    confidences_filtered = confidences[valid_indices]
    
    return ir_frames_filtered, bboxes_filtered, valid_mask


"""数据模块"""
from .preprocessing import (
    time_synchronize_sequences,
    preprocess_ir_sequence,
    preprocess_imu_sequence,
    align_sequences,
    # 路径1方案：基于时间的窗口构建（从gt_HR.csv获取HR标签，不再使用BVP计算）
    window_hr_from_gt,
    resample_roi_frames_to_fixed_length,
    # 工具函数
    to_uint8_ir,
    merge_valid_masks,
    _to_seconds,
    # 人脸检测与ROI提取
    FaceDetector,
    HaarCascadeFaceDetector,
    MTCNNFaceDetector,
    detect_faces_in_ir_sequence,
    extract_face_roi,
    extract_face_rois_from_sequence,
    # 基于特征点的ROI提取（新方法）
    FaceLandmarkDetector,
    FaceTracker,
    detect_landmarks_in_sequence,
    extract_cheek_roi_from_landmarks,
    extract_cheek_rois_from_sequence_with_landmarks
)
from .dataset import (
    UAVIRHRDataset, 
    split_dataset_by_subject,
    aggregate_window_predictions_to_video_level,
    get_video_level_ground_truth
)
from .detection import (
    HumanDetector,
    TorchVisionDetector,
    CenterNetDetector,
    detect_humans_in_ir_sequence,
    filter_invalid_detections
)
from .generic_loader import (
    StandardDatasetStructure,
    load_ir_video,
    load_hr_labels,
    load_waveform_data,
    load_timestamps,
    load_imu_data,
    load_standard_sequence,
    load_standard_dataset,
    create_standard_dataset,
    create_vipl_dataset,
    visualize_preprocessing_results,
    visualize_sequence_from_cache,
    visualize_face_detection,
    visualize_landmark_based_roi_extraction
)
# VIPL加载器已迁移到通用加载器，create_vipl_dataset 现在从 generic_loader 导入
# 为了向后兼容，保留以下别名（实际调用通用加载器）
from .generic_loader import (
    load_ir_video as load_vipl_ir_video,
    load_hr_labels as load_vipl_hr_labels,
    load_waveform_data as load_vipl_waveform,
    load_timestamps as load_vipl_time_stamps,
    load_standard_sequence as _load_standard_sequence
)

# 向后兼容的包装函数
def load_vipl_sequence(data_dir: str, source: str = 'source4', load_waveform: bool = True, load_timestamps: bool = False):
    """加载VIPL单个序列数据（向后兼容函数）"""
    from pathlib import Path
    data_path = Path(data_dir)
    source_path = data_path / source
    sequence_info = {
        'subject': data_path.parent.name if data_path.parent.name.startswith('p') else 'unknown',
        'session': data_path.name if data_path.name.startswith('v') else 'unknown',
        'ir_dir': source_path,
        'video_path': source_path / 'video.avi',
        'hr_csv_path': source_path / 'gt_HR.csv' if (source_path / 'gt_HR.csv').exists() else None,
        'wave_csv_path': source_path / 'wave.csv' if (source_path / 'wave.csv').exists() else None,
        'time_txt_path': source_path / 'time.txt' if (source_path / 'time.txt').exists() else None,
        'imu_dir': None,
        'imu_csv_path': None
    }
    ir_frames, hr_labels, waveform, timestamps, _ = _load_standard_sequence(
        sequence_info, load_waveform=load_waveform, load_timestamps=load_timestamps, load_imu=False
    )
    return ir_frames, hr_labels, waveform, timestamps

def load_vipl_dataset(base_dir: str, subjects=None, versions=None, source: str = 'source4', 
                      load_waveform: bool = True, load_timestamps: bool = False):
    """加载VIPL数据集（向后兼容函数，使用通用加载器）"""
    from pathlib import Path
    from .generic_loader import load_standard_dataset, StandardDatasetStructure
    
    vipl_structure = StandardDatasetStructure(
        subject_pattern=r'^p\d+$',
        session_pattern=r'^v\d+$',
        ir_dir_name=source,
        imu_dir_name='imu'
    )
    
    ir_sequences, hr_labels_list, waveform_list, timestamps_list, _ = load_standard_dataset(
        base_dir=base_dir,
        structure=vipl_structure,
        subjects=subjects,
        sessions=versions,
        load_waveform=load_waveform,
        load_timestamps=load_timestamps,
        load_imu=False
    )
    
    return ir_sequences, hr_labels_list, waveform_list, timestamps_list

# 向后兼容的别名
preprocess_ir_roi = preprocess_ir_sequence
preprocess_imu = preprocess_imu_sequence

__all__ = [
    'time_synchronize_sequences',
    'preprocess_ir_sequence',
    'preprocess_imu_sequence',
    'align_sequences',
    # 人脸检测与ROI提取
    'FaceDetector',
    'HaarCascadeFaceDetector',
    'MTCNNFaceDetector',
    'detect_faces_in_ir_sequence',
    'extract_face_roi',
    'extract_face_rois_from_sequence',
    'extract_right_cheek_roi',
    'extract_right_cheek_rois_from_sequence',
    # 基于特征点的ROI提取（新方法）
    'FaceLandmarkDetector',
    'FaceTracker',
    'detect_landmarks_in_sequence',
    'extract_cheek_roi_from_landmarks',
    'extract_cheek_rois_from_sequence_with_landmarks',
    'UAVIRHRDataset',
    'split_dataset_by_subject',  # 按subject划分数据集，避免数据泄露
    # 人体检测
    'HumanDetector',
    'TorchVisionDetector',
    'CenterNetDetector',
    'detect_humans_in_ir_sequence',
    'filter_invalid_detections',
    # 通用数据加载（推荐使用）
    'StandardDatasetStructure',
    'load_ir_video',
    'load_hr_labels',
    'load_waveform_data',
    'load_timestamps',
    'load_imu_data',
    'load_standard_sequence',
    'load_standard_dataset',
    'create_standard_dataset',
    'create_vipl_dataset',  # VIPL数据集便捷函数（基于通用加载器）
    # 可视化工具
    'visualize_preprocessing_results',
    'visualize_sequence_from_cache',
    'visualize_face_detection',
    'visualize_landmark_based_roi_extraction',
    # VIPL数据加载（向后兼容）
    'load_vipl_ir_video',
    'load_vipl_hr_labels',
    'load_vipl_waveform',
    'load_vipl_time_stamps',
    'load_vipl_sequence',
    'load_vipl_dataset',
    # 向后兼容
    'preprocess_ir_roi',
    'preprocess_imu',
    # 路径1方案：基于时间的窗口构建（从gt_HR.csv获取HR标签，不再使用BVP计算）
    'window_hr_from_gt',
    'resample_roi_frames_to_fixed_length',
    # 工具函数
    'to_uint8_ir',
    'merge_valid_masks'
]


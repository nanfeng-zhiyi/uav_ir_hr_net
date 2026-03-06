"""配置加载器 — 从 config.yaml 读取所有超参数，以扁平属性暴露给代码。"""
import torch
import yaml
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent
_CONFIG_YAML = _PROJECT_ROOT / 'config.yaml'


def _resolve_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else _PROJECT_ROOT / p


class Config:
    """从 config.yaml 加载配置，以属性形式访问。

    用法：
        from uav_ir_hrnet.config import Config
        cfg = Config()
        print(cfg.BATCH_SIZE, cfg.TRAIN_WINDOW_FRAMES)
    """

    def __init__(self, yaml_path: str | Path = _CONFIG_YAML):
        with open(yaml_path, 'r', encoding='utf-8') as f:
            raw = yaml.safe_load(f)
        self._load(raw)

    # ------------------------------------------------------------------
    # 内部加载
    # ------------------------------------------------------------------
    def _load(self, r: dict):
        p  = r['paths']
        d  = r['data']
        w  = r['window']
        ip = r['ir_preprocess']
        fd = r['face_detection']
        ro = r['roi']
        m  = r['model']
        lo = r['loss']
        tr = r['training']
        ca = r['cache']
        db = r['debug']

        # ── 路径 ──────────────────────────────────────────────────────
        self.PROJECT_ROOT            = _PROJECT_ROOT
        self.DATA_ROOT_DIR           = _resolve_path(p['data_root'])
        self.CHECKPOINT_DIR          = _resolve_path(p['checkpoint_dir'])
        self.CACHE_DIR               = _resolve_path(p['cache_dir'])
        self.DATASET_CACHE_DIR       = _resolve_path(p['dataset_cache_dir'])
        self.VISUALIZATION_OUTPUT_DIR = _resolve_path(p['visualization_dir'])
        self.WINDOW_VISUALIZATION_DIR = _resolve_path(p['window_vis_dir'])
        self.LANDMARK_PREDICTOR_PATH = _resolve_path(p['landmark_predictor'])

        _fold1 = self.CHECKPOINT_DIR / 'kfold' / 'fold_1' / 'best_model.pth'
        self.DEFAULT_CHECKPOINT_PATH = _fold1 if _fold1.exists() else self.CHECKPOINT_DIR / 'best_model.pth'

        # ── 数据基础 ──────────────────────────────────────────────────
        self.H                  = int(d['roi_h'])
        self.W                  = int(d['roi_w'])
        self.IMU_DIM            = int(d['imu_dim'])
        self.FPS_IR             = float(d['fps_ir'])

        self.SUBJECTS           = d['subjects']
        self.VERSIONS           = d['versions']
        self.IR_SOURCE_NAME     = d['ir_source_name']
        self.LOAD_WAVEFORM      = bool(d['load_waveform'])
        self.LOAD_TIMESTAMPS    = bool(d['load_timestamps'])
        self.LOAD_IMU           = bool(d['load_imu'])
        self.USE_SLIDING_WINDOW = bool(d['use_sliding_window'])
        self.EXTRACT_FACE_ROI   = bool(d['extract_face_roi'])

        self.SUBJECT_PATTERN    = d['subject_pattern']
        self.SESSION_PATTERN    = d['session_pattern']
        self.IR_DIR_NAME        = d['ir_dir_name']
        self.IMU_DIR_NAME       = d['imu_dir_name']
        self.VIDEO_EXTENSIONS   = list(d['video_extensions'])
        self.VIDEO_FILENAME     = d['video_filename']

        # ── 滑动窗口 ──────────────────────────────────────────────────
        self.TRAIN_WINDOW_FRAMES = int(w['train_frames'])
        self.TRAIN_STRIDE_FRAMES = int(w['train_stride'])
        self.TEST_WINDOW_FRAMES  = int(w['test_frames'])
        self.TEST_STRIDE_FRAMES  = int(w['test_stride'])
        self.MIN_VALID_RATIO     = float(w['min_valid_ratio'])
        self.HR_MIN              = float(w['hr_min'])
        self.HR_MAX              = float(w['hr_max'])
        self.DEFAULT_HR_VALUE    = float(w['default_hr'])

        # ── IR 预处理 ─────────────────────────────────────────────────
        self.IR_NUC_ENABLED          = bool(ip['nuc_enabled'])
        self.IR_NUC_SIGMA            = int(ip['nuc_sigma'])
        self.IR_DENOISE_SIGMA        = float(ip['denoise_sigma'])
        self.IR_DISTORTION_CORRECTION = bool(ip['distortion_correction'])

        # ── 人脸检测 ──────────────────────────────────────────────────
        self.FACE_DETECTOR_TYPE                 = fd['detector_type']
        self.FACE_DETECTOR_CASCADE_PATH         = fd['cascade_path']
        self.FACE_DETECTOR_CASCADE_NAMES        = list(fd['cascade_names'])
        self.FACE_MIN_SIZE                      = int(fd['min_size'])
        self.FACE_SCALE_FACTOR                  = float(fd['scale_factor'])
        self.FACE_MIN_NEIGHBORS                 = int(fd['min_neighbors'])
        self.FACE_USE_CLAHE                     = bool(fd['use_clahe'])
        self.FACE_CLAHE_CLIP_LIMIT              = float(fd['clahe_clip_limit'])
        self.FACE_CLAHE_TILE_GRID_SIZE          = tuple(fd['clahe_tile_grid_size'])
        self.FACE_USE_HIST_EQUALIZATION         = bool(fd['use_hist_equalization'])
        self.FACE_USE_GAUSSIAN_BLUR             = bool(fd['use_gaussian_blur'])
        self.FACE_GAUSSIAN_BLUR_KSIZE           = tuple(fd['gaussian_blur_ksize'])
        self.FACE_DETECTION_FALLBACK_THRESHOLD  = float(fd['fallback_threshold'])
        self.USE_HUMAN_DETECTOR_FALLBACK        = bool(fd['use_human_detector_fallback'])
        self.HUMAN_DETECTOR_TYPE                = fd['human_detector_type']
        self.HUMAN_DETECTOR_CONFIDENCE_THRESHOLD = float(fd['human_detector_confidence'])

        # ── ROI ───────────────────────────────────────────────────────
        self.ROI_TARGET_SIZE          = tuple(ro['target_size'])
        self.ROI_EXPAND_RATIO         = float(ro['expand_ratio'])
        self.ROI_PADDING_MODE         = ro['padding_mode']
        self.ROI_PADDING_VALUE        = float(ro['padding_value'])
        self.ROI_USE_TRACKING         = bool(ro['use_tracking'])
        self.SMOOTH_FACE_BBOXES       = bool(ro['smooth_bboxes'])
        self.BBOX_SMOOTH_WINDOW       = int(ro['bbox_smooth_window'])
        self.USE_LANDMARK_BASED_ROI   = bool(ro['use_landmark_based'])
        self.AUTO_DOWNLOAD_DLIB_MODEL = bool(ro['auto_download_dlib_model'])
        self.FACE_TRACKER_TYPE        = ro['tracker_type']
        self.EXTRACT_RIGHT_CHEEK_ROI  = bool(ro['extract_right_cheek'])
        self.CHEEK_X_START            = float(ro['cheek_x_start'])
        self.CHEEK_X_END              = float(ro['cheek_x_end'])
        self.CHEEK_Y_START            = float(ro['cheek_y_start'])
        self.CHEEK_Y_END              = float(ro['cheek_y_end'])

        # ── 模型 ──────────────────────────────────────────────────────
        self.USE_IMU_BRANCH               = bool(m['use_imu_branch'])

        self.IR_IN_CHANNELS               = int(m['ir_in_channels'])
        self.IR_STEM_CHANNELS             = int(m['ir_stem_channels'])
        self.IR_RESBLOCK1_CHANNELS        = int(m['ir_resblock1_channels'])
        self.IR_RESBLOCK2_CHANNELS        = int(m['ir_resblock2_channels'])
        self.IR_OUT_DIM                   = int(m['ir_out_dim'])
        self.IR_RESBLOCK_ATTENTION        = m['ir_resblock_attention']
        self.IR_USE_COORDINATE_ATTENTION  = bool(m['ir_use_coordinate_attention'])
        self.SE_REDUCTION                 = int(m['se_reduction'])
        self.CA_REDUCTION                 = int(m['ca_reduction'])

        self.IMU_CONV_OUT_CHANNELS = int(m['imu_conv_out_channels'])
        self.IMU_CONV_KERNEL_SIZE  = int(m['imu_conv_kernel_size'])
        self.IMU_GRU_HIDDEN        = int(m['imu_gru_hidden'])
        self.IMU_GRU_LAYERS        = int(m['imu_gru_layers'])
        self.IMU_OUT_DIM           = int(m['imu_out_dim'])
        self.IMU_GRAVITY_CUTOFF    = float(m['imu_gravity_cutoff'])
        self.IMU_LP_CUTOFF         = float(m['imu_lp_cutoff'])
        self.IMU_FILTER_ORDER      = int(m['imu_filter_order'])

        self.FUSION_IN_DIM              = int(m['fusion_in_dim'])
        self.TEMPORAL_CONV_KERNEL       = int(m['temporal_conv_kernel'])
        self.TCN_CHANNELS_SINGLE_BRANCH = list(m['tcn_channels_single'])
        self.TCN_CHANNELS_DUAL_BRANCH   = list(m['tcn_channels_dual'])
        self.TCN_KERNEL_SIZE            = int(m['tcn_kernel_size'])
        self.TCN_DILATIONS              = list(m['tcn_dilations'])
        self.TCN_DROPOUT                = float(m['tcn_dropout'])
        self.ENCODER_OUT_DIM            = int(m['encoder_out_dim'])

        self.USE_MULTI_HEAD_ATTENTION       = bool(m['use_multi_head_attention'])
        self.TEMPORAL_ATTENTION_NUM_HEADS   = int(m['temporal_attention_heads'])
        self.TEMPORAL_ATTENTION_DROPOUT     = float(m['temporal_attention_dropout'])

        self.HR_FC1_DIM  = int(m['hr_fc1_dim'])
        self.HR_DROPOUT  = float(m['hr_dropout'])

        # ── 损失 ──────────────────────────────────────────────────────
        self.LAMBDA_HR = float(lo['lambda_hr'])

        # ── 训练 ──────────────────────────────────────────────────────
        self.BATCH_SIZE      = int(tr['batch_size'])
        self.LEARNING_RATE   = float(tr['learning_rate'])
        self.NUM_EPOCHS      = int(tr['num_epochs'])
        self.RANDOM_SEED     = int(tr['random_seed'])
        self.PRINT_FREQ      = int(tr['print_freq'])
        self.VAL_FREQ        = int(tr['val_freq'])
        self.VAL_SPLIT       = float(tr['val_split'])
        self.SAVE_BEST_MODEL = bool(tr['save_best_model'])
        self.NUM_WORKERS     = int(tr['num_workers'])
        self.PIN_MEMORY      = bool(tr['pin_memory'])
        self.USE_K_FOLD      = bool(tr['use_k_fold'])
        self.K_FOLDS         = int(tr['k_folds'])
        self.DEVICE          = 'cuda' if torch.cuda.is_available() else 'cpu'

        # ── 缓存 ──────────────────────────────────────────────────────
        self.CACHE_ENABLED = bool(ca['enabled'])
        self.CACHE_VERSION = ca['version']

        # ── 调试 / 可视化 ─────────────────────────────────────────────
        self.VISUALIZE_FACE_DETECTION  = bool(db['visualize_face_detection'])
        self.VISUALIZE_WINDOW_SAMPLES  = bool(db['visualize_window_samples'])
        self.DEBUG_VISUALIZATION       = bool(db['debug_visualization'])
        self.DEBUG_WINDOW_FILTERING    = bool(db['debug_window_filtering'])

    # ------------------------------------------------------------------
    # 动态方法
    # ------------------------------------------------------------------
    def get_tcn_channels(self):
        return self.TCN_CHANNELS_DUAL_BRANCH if self.USE_IMU_BRANCH else self.TCN_CHANNELS_SINGLE_BRANCH

    def get_fusion_in_dim(self):
        return self.FUSION_IN_DIM if self.USE_IMU_BRANCH else self.IR_OUT_DIM

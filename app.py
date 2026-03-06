import sys
from pathlib import Path
import os
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"

# Ensure project root is importable
project_root = Path(__file__).parent.resolve()
# Ensure the *parent* of the project root is on sys.path so the package folder
# named `uav_ir_hrnet` (which is the project_root directory) can be imported.
package_parent = project_root.parent
if str(package_parent) not in sys.path:
    sys.path.insert(0, str(package_parent))

import traceback
print("DEBUG: sys.path (first 10 entries):")
for p in sys.path[:10]:
    print("  ", p)

import logging
logger = logging.getLogger("uav_ir_hrnet.web")
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

LOG_DIR = Path(__file__).parent / "logs"
os.makedirs(LOG_DIR, exist_ok=True)

def _handle_uncaught(exc_type, exc, exc_tb):
    msg = "".join(traceback.format_exception(exc_type, exc, exc_tb))
    logger.critical("UNCAUGHT EXCEPTION:\n%s", msg)
    try:
        with open(LOG_DIR / "uncaught_exceptions.log", "a", encoding="utf-8") as f:
            f.write(f"\n\n---\n{msg}\n")
    except Exception:
        pass

import sys as _sys
_sys.excepthook = _handle_uncaught

def _ensure_package_loaded(package_name: str, project_root: Path) -> bool:
    import importlib
    try:
        pkg = importlib.import_module(package_name)
        logger.info("Imported %s from %s", package_name, getattr(pkg, "__file__", str(pkg)))
        return True
    except Exception as e:
        logger.debug("Standard import for %s failed: %s", package_name, e)
    pkg_dir = project_root / package_name
    init_file = pkg_dir / "__init__.py"
    if init_file.exists():
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location(package_name, str(init_file))
            module = importlib.util.module_from_spec(spec)
            module.__path__ = [str(pkg_dir)]
            sys.modules[package_name] = module
            spec.loader.exec_module(module)
            logger.info("Loaded package %s from %s via file loader", package_name, init_file)
            return True
        except Exception as e2:
            logger.exception("Failed to load package %s from file %s: %s", package_name, init_file, e2)
            return False
    else:
        logger.debug("Package directory %s not found under project root %s", pkg_dir, project_root)
        return False

if not _ensure_package_loaded("uav_ir_hrnet", package_parent):
    logger.error("Failed to import uav_ir_hrnet. Suggest running from project root or setting PYTHONPATH to project root.")

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import io
import numpy as np
import torch
from config import Config
import time

try:
    from web_inference import load_fold1_model, preprocess_video_for_model, predict_average_hr_over_windows
    WEB_INFERENCE_AVAILABLE = True
    logger.info("Imported web_inference")
except Exception as e:
    WEB_INFERENCE_AVAILABLE = False
    logger.warning("web_inference import failed: %s", e)
    try:
        import importlib
        _pre = importlib.import_module("web_preprocessing")
        logger.info("Imported preprocessing helpers from web_preprocessing")
    except Exception as e2:
        logger.debug("web_preprocessing not available: %s", e2)
        _pre = None
    try:
        import importlib
        module = importlib.import_module("web_inference")
        load_fold1_model = getattr(module, "load_fold1_model", None)
        preprocess_video_for_model = getattr(module, "preprocess_video_for_model", None)
        predict_average_hr_over_windows = getattr(module, "predict_average_hr_over_windows", None)
        if callable(load_fold1_model) and callable(preprocess_video_for_model) and callable(predict_average_hr_over_windows):
            WEB_INFERENCE_AVAILABLE = True
            logger.info("Loaded web_inference via importlib")
    except Exception as e3:
        logger.warning("import_module web_inference failed: %s", e3)
        try:
            import importlib.util
            wf = Path(__file__).parent / "web_inference.py"
            if wf.exists():
                spec = importlib.util.spec_from_file_location("web_inference_file", str(wf))
                module_local = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module_local)
                load_fold1_model = getattr(module_local, "load_fold1_model", None)
                preprocess_video_for_model = getattr(module_local, "preprocess_video_for_model", None)
                predict_average_hr_over_windows = getattr(module_local, "predict_average_hr_over_windows", None)
                if callable(load_fold1_model) and callable(preprocess_video_for_model) and callable(predict_average_hr_over_windows):
                    WEB_INFERENCE_AVAILABLE = True
                    logger.info("Loaded web_inference from file fallback: %s", wf)
        except Exception as e_file:
            logger.warning("Failed to load web_inference via file fallback: %s", e_file)
    try:
        from inference import load_model, predict_from_video
    except Exception as e4:
        logger.warning("inference import failed: %s", e4)
        try:
            import importlib.util
            inf_f = Path(__file__).parent / "inference.py"
            if inf_f.exists():
                spec2 = importlib.util.spec_from_file_location("inference_file", str(inf_f))
                module2 = importlib.util.module_from_spec(spec2)
                spec2.loader.exec_module(module2)
                load_model = getattr(module2, "load_model", None)
                predict_from_video = getattr(module2, "predict_from_video", None)
                logger.info("Loaded inference fallback via file: %s", inf_f)
            else:
                load_model = None
                predict_from_video = None
        except Exception as e5:
            logger.warning("inference file fallback failed: %s", e5)
            load_model = None
            predict_from_video = None

MODEL = None
if WEB_INFERENCE_AVAILABLE:
    try:
        MODEL = load_fold1_model()
    except Exception as e:
        print("Warning: load_fold1_model failed:", e)
else:
    if callable(load_model):
        try:
            MODEL = load_model()
        except Exception as e:
            print("Warning: load_model failed:", e)

def _frames_to_images_for_display(ir_seq):
    seq = ir_seq
    if seq is None:
        return []
    if isinstance(seq, np.ndarray) and seq.ndim == 4 and seq.shape[1] == 1:
        seq = seq[:, 0, :, :]
    if isinstance(seq, np.ndarray) and seq.ndim == 3:
        pass
    else:
        seq = np.squeeze(seq)
    seq = seq.astype(np.float32)
    if seq.max() > 1.5:
        seq = seq / 255.0
    seq = np.clip(seq, 0.0, 1.0)
    imgs = []
    max_display = min(8, seq.shape[0])
    for i in range(max_display):
        arr = (seq[i] * 255.0).astype("uint8")
        rgb = np.stack([arr, arr, arr], axis=-1)
        imgs.append(rgb)
    return imgs


def _plot_per_window_hr(per_window_hr):
    fig, ax = plt.subplots(figsize=(8, 4))
    # 设置现代化的样式
    fig.patch.set_facecolor('#f8f9fa')
    ax.set_facecolor('#ffffff')

    # Plot heart rate curve
    x_vals = list(range(len(per_window_hr)))
    ax.plot(x_vals, per_window_hr, marker='o', linestyle='-', linewidth=2,
            color='#007bff', markersize=6, markerfacecolor='#0056b3',
            markeredgecolor='white', markeredgewidth=1)

    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--', color='#dee2e6')

    # 设置标题和标签
    ax.set_title("Heart Rate Detection Results", fontsize=14, fontweight='bold', color='#2c3e50', pad=20)
    ax.set_xlabel("Window Index", fontsize=12, color='#6c757d')
    ax.set_ylabel("Heart Rate (BPM)", fontsize=12, color='#6c757d')

    # 设置刻度
    ax.tick_params(axis='both', which='major', labelsize=10, colors='#6c757d')

    # 添加数值标签
    for i, hr in enumerate(per_window_hr):
        if not np.isnan(hr):
            ax.annotate(f'{hr:.1f}', (i, hr), xytext=(0, 8), textcoords='offset points',
                       ha='center', va='bottom', fontsize=9, color='#495057',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='none', alpha=0.8))

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _plot_sequence_brightness(ir_seq):
    seq = ir_seq
    if isinstance(seq, np.ndarray) and seq.ndim == 4 and seq.shape[1] == 1:
        seq = seq[:, 0, :, :]
    if isinstance(seq, np.ndarray) and seq.ndim == 3:
        pass
    else:
        seq = np.squeeze(seq)
    means = seq.reshape(seq.shape[0], -1).mean(axis=1)

    fig, ax = plt.subplots(figsize=(8, 4))
    # 设置现代化的样式
    fig.patch.set_facecolor('#f8f9fa')
    ax.set_facecolor('#ffffff')

    # 绘制亮度曲线
    x_vals = list(range(len(means)))
    ax.plot(x_vals, means, linewidth=2, color='#28a745', alpha=0.8)

    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--', color='#dee2e6')

    # 设置标题和标签
    ax.set_title("Sequence Brightness Change", fontsize=14, fontweight='bold', color='#2c3e50', pad=20)
    ax.set_xlabel("Frame Index", fontsize=12, color='#6c757d')
    ax.set_ylabel("Mean Brightness", fontsize=12, color='#6c757d')

    # 设置刻度
    ax.tick_params(axis='both', which='major', labelsize=10, colors='#6c757d')

    # 添加统计信息
    mean_brightness = np.mean(means)
    std_brightness = np.std(means)
    ax.axhline(y=mean_brightness, color='#dc3545', linestyle='--', alpha=0.7, linewidth=1.5,
               label='.1f')
    ax.legend(loc='upper right', fontsize=10)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _plot_window_thumbnails_with_hr(ir_seq, window_size, stride, per_window_hr, max_windows=8, cols=4):
    T = ir_seq.shape[0]
    indices = []
    for start in range(0, max(1, T - window_size + 1), max(1, stride)):
        end = start + window_size
        if end > T:
            break
        mid = start + (window_size // 2)
        indices.append(mid)
    if len(indices) == 0:
        raise RuntimeError("No windows available for thumbnail plotting")
    sel_indices = indices[:max_windows]
    rows = (len(sel_indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0))

    # 设置整体背景
    fig.patch.set_facecolor('#f8f9fa')
    axes = np.array(axes).reshape(-1)

    for ax in axes[len(sel_indices):]:
        ax.axis('off')
        ax.set_facecolor('#f8f9fa')

    for i, idx in enumerate(sel_indices):
        ax = axes[i]
        ax.set_facecolor('#ffffff')

        frame = ir_seq[idx]
        if frame.ndim == 3:
            img = frame
        else:
            arr = (np.clip(frame, 0.0, 1.0) * 255.0).astype("uint8")
            img = np.stack([arr, arr, arr], axis=-1)

        ax.imshow(img, cmap='gray')

        # 优化HR显示
        hr_label = per_window_hr[i] if i < len(per_window_hr) else float('nan')
        if not np.isnan(hr_label):
            # 根据HR值设置颜色
            if 60 <= hr_label <= 100:
                color = '#28a745'  # 绿色 - 正常范围
            elif 50 <= hr_label < 60 or 100 < hr_label <= 120:
                color = '#ffc107'  # 黄色 - 偏离正常
            else:
                color = '#dc3545'  # 红色 - 异常范围

            # 在图像上直接绘制HR文本，避免与总标题重叠
            ax.text(0.5, 0.05, f'HR: {hr_label:.1f} BPM', fontsize=9, fontweight='bold',
                   color=color, ha='center', va='bottom',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor=color, alpha=0.9),
                   transform=ax.transAxes)
        else:
            # 在图像上直接绘制N/A文本
            ax.text(0.5, 0.05, 'HR: N/A', fontsize=9, color='#6c757d', ha='center', va='bottom',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                            edgecolor='#6c757d', alpha=0.9),
                   transform=ax.transAxes)

        ax.axis('off')

    # 设置总标题，调整位置避免与图像内文字重叠
    fig.suptitle('Heart Rate Detection Window Preview', fontsize=14, fontweight='bold', color='#2c3e50', y=0.95)
    fig.tight_layout()
    plt.subplots_adjust(top=0.88)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _plot_per_window_times(per_window_times):
    fig, ax = plt.subplots(figsize=(8, 4))
    # 设置现代化的样式
    fig.patch.set_facecolor('#f8f9fa')
    ax.set_facecolor('#ffffff')

    # 绘制时间曲线
    x_vals = list(range(len(per_window_times)))
    ax.plot(x_vals, per_window_times, marker='s', linestyle='-', linewidth=2,
            color='#ffc107', markersize=6, markerfacecolor='#e0a800',
            markeredgecolor='white', markeredgewidth=1)

    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--', color='#dee2e6')

    # 设置标题和标签
    ax.set_title("Per-Window Processing Time", fontsize=14, fontweight='bold', color='#2c3e50', pad=20)
    ax.set_xlabel("Window Index", fontsize=12, color='#6c757d')
    ax.set_ylabel("Time (seconds)", fontsize=12, color='#6c757d')

    # 设置刻度
    ax.tick_params(axis='both', which='major', labelsize=10, colors='#6c757d')

    # 添加数值标签（只为异常值添加）
    for i, time_val in enumerate(per_window_times):
        if time_val > np.mean(per_window_times) + np.std(per_window_times):
            ax.annotate(f'{time_val:.3f}s', (i, time_val), xytext=(0, 8), textcoords='offset points',
                       ha='center', va='bottom', fontsize=9, color='#dc3545',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#dc3545', alpha=0.9))

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _plot_roi_processing_pipeline(visualization_data, max_frames=6):
    """Display ROI processing pipeline visualization: Original frame -> Face detection -> Raw ROI -> Processed ROI"""
    if not visualization_data or not isinstance(visualization_data, dict):
        # 创建一个占位符图像
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#f8f9fa')
        ax.text(0.5, 0.5, 'No visualization data available',
               ha='center', va='center', fontsize=14, color='#6c757d')
        ax.axis('off')
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches='tight', facecolor='#f8f9fa')
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    # 选择要显示的帧（均匀采样）
    original_frames = visualization_data.get('original_frames', [])
    face_bboxes = visualization_data.get('face_bboxes', [])
    roi_raw = visualization_data.get('roi_raw', [])
    roi_processed = visualization_data.get('roi_preprocessed', [])

    if len(original_frames) == 0:
        return _plot_roi_processing_pipeline(None)  # 返回占位符

    # 选择要显示的帧索引
    total_frames = len(original_frames)
    if total_frames <= max_frames:
        selected_indices = list(range(total_frames))
    else:
        # 均匀采样
        step = max(1, total_frames // max_frames)
        selected_indices = list(range(0, total_frames, step))[:max_frames]

    n_frames = len(selected_indices)
    fig, axes = plt.subplots(4, n_frames, figsize=(n_frames * 2.5, 8))

    # 设置整体样式
    fig.patch.set_facecolor('#f8f9fa')
    for ax in axes.flatten():
        ax.axis('off')
        ax.set_facecolor('#ffffff')

    # 设置行标题
    row_titles = ['Original Frame', 'Face Detection', 'Raw ROI', 'Processed ROI']
    for i, title in enumerate(row_titles):
        axes[i, 0].text(-0.1, 0.5, title, transform=axes[i, 0].transAxes,
                       ha='right', va='center', fontsize=12, fontweight='bold',
                       color='#2c3e50', rotation=90)

    # Display processing pipeline for each column
    for col, frame_idx in enumerate(selected_indices):
        # 1. 原始帧
        if frame_idx < len(original_frames):
            frame = original_frames[frame_idx]
            if frame.ndim == 3:
                img = frame
            else:
                arr = (np.clip(frame.astype(np.float32) / 255.0, 0.0, 1.0) * 255.0).astype("uint8")
                img = np.stack([arr, arr, arr], axis=-1)
            axes[0, col].imshow(img)
            axes[0, col].set_title(f'Frame {frame_idx}', fontsize=10)

        # 2. Face detection results
        if frame_idx < len(original_frames):
            frame = original_frames[frame_idx].copy()
            if frame.ndim == 2:
                frame = np.stack([frame, frame, frame], axis=-1)
            elif frame.ndim == 3 and frame.shape[2] == 1:
                frame = np.repeat(frame, 3, axis=2)

            # 绘制人脸框
            if face_bboxes and frame_idx < len(face_bboxes) and face_bboxes[frame_idx] is not None:
                bbox = face_bboxes[frame_idx]
                if len(bbox) >= 4:
                    x, y, w, h = bbox[:4]
                    rect = plt.Rectangle((x, y), w, h, fill=False, edgecolor='#007bff',
                                       linewidth=2, alpha=0.8)
                    axes[1, col].add_patch(rect)
                    axes[1, col].text(x, y-5, f'Face detected', fontsize=8,
                                    color='#007bff', fontweight='bold',
                                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

            axes[1, col].imshow(frame)
            axes[1, col].set_title(f'Face Detection', fontsize=10)

        # 3. Raw ROI (before preprocessing)
        if frame_idx < len(roi_raw):
            roi = roi_raw[frame_idx]
            if roi.ndim == 3:
                img = roi
            else:
                arr = (np.clip(roi.astype(np.float32) / 255.0, 0.0, 1.0) * 255.0).astype("uint8")
                img = np.stack([arr, arr, arr], axis=-1)
            axes[2, col].imshow(img)
            axes[2, col].set_title(f'Raw ROI\n{roi.shape}', fontsize=9)

        # 4. Processed ROI (after preprocessing)
        if frame_idx < len(roi_processed):
            roi = roi_processed[frame_idx]
            if roi.ndim == 3:
                img = roi
            else:
                arr = (np.clip(roi, 0.0, 1.0) * 255.0).astype("uint8")
                img = np.stack([arr, arr, arr], axis=-1)
            axes[3, col].imshow(img)
            axes[3, col].set_title(f'Processed ROI\n{roi.shape}', fontsize=9)

    # 设置总标题
    fig.suptitle('ROI Processing Pipeline Visualization', fontsize=16, fontweight='bold',
                color='#2c3e50', y=0.98)

    fig.tight_layout()
    plt.subplots_adjust(left=0.1, top=0.9, wspace=0.1, hspace=0.1)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches='tight', facecolor='#f8f9fa')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def run_inference(video_file, start_time: float = 0.0):
    logger.info("run_inference called (video_file=%s, start_time=%s)", getattr(video_file, "name", str(video_file)), start_time)

    # Give immediate feedback that analysis has started
    yield "🔄 Analysis started... Initializing...", None, None, None, None, None, None, None, """
    <div class="status-text">🔄 Analysis started...</div>
    <div class="progress-bar">
        <div class="progress-fill" style="width: 5%"></div>
    </div>
    """

    if video_file is None:
        yield """⚠️ Please upload a video file first

Please upload an infrared video file (supports .avi or .mp4 format)
File size should not exceed 500MB for optimal performance""", None, None, None, None, None, None, """
        <div class="status-text error-text">⚠️ Please upload video file first</div>
        <div class="progress-bar">
            <div class="progress-fill" style="width: 0%; background: linear-gradient(90deg, #ffc107, #fd7e14) !important;"></div>
        </div>
        """
        # 确保函数正常结束，而不是直接return
        return
    video_path = getattr(video_file, "name", str(video_file))
    # preprocessing
    stage = "🔄 Preprocessing Video"
    percent = 5
    yield f"{stage}...", None, None, None, None, None, None, None, f"""
    <div class="status-text">{percent}% - {stage}</div>
    <div class="progress-bar">
        <div class="progress-fill" style="width: {percent}%"></div>
    </div>
    """
    preprocess_start = time.time()
    try:
        preproc_result = preprocess_video_for_model(video_path, roi_coords=None)
        if len(preproc_result) == 5:
            ir_seq, rois, out_dir, preproc_diag, visualization_data = preproc_result
        else:
            ir_seq, rois, out_dir, preproc_diag = preproc_result
            visualization_data = None
    except Exception as e:
        logger.exception("Preprocessing failed: %s", e)
        yield f"❌ Preprocessing failed: {e}", None, None, None, None, None, None, None, """
        <div class="status-text" style="color: #dc3545;">❌ Preprocessing failed</div>
        <div class="progress-bar">
            <div class="progress-fill" style="width: 0%; background: linear-gradient(90deg, #dc3545, #e74c3c) !important;"></div>
        </div>
        """
        return
    preprocess_time = time.time() - preprocess_start
    logger.info("Preprocessing completed in %.3fs", preprocess_time)
    T = ir_seq.shape[0]
    stage = f"🎬 Extracted {T} frames, starting sliding window inference"
    percent = 10
    yield stage, None, None, None, None, None, None, None, f"""
    <div class="status-text">{percent}% - {stage}</div>
    <div class="progress-bar">
        <div class="progress-fill" style="width: {percent}%"></div>
    </div>
    """
    # sliding windows
    cfg = Config()
    # 使用以帧为单位的配置：TEST_WINDOW_FRAMES 和 TEST_STRIDE_FRAMES
    window_size = int(getattr(cfg, "TEST_WINDOW_FRAMES", 300))
    stride = int(getattr(cfg, "TEST_STRIDE_FRAMES", max(1, window_size // 3)))
    if window_size <= 0:
        yield "❌ Configuration error: Invalid window size", None, None, None, None, None, None, None, """
        <div class="status-text" style="color: #dc3545;">❌ Configuration error</div>
        <div class="progress-bar">
            <div class="progress-fill" style="width: 0%; background: linear-gradient(90deg, #dc3545, #e74c3c) !important;"></div>
        </div>
        """
        return
    per_window_hr = []
    per_window_times = []
    starts = list(range(0, max(1, T - window_size + 1), max(1, stride)))
    total_windows = len(starts)  # Total number of attempted windows
    processed_windows = 0  # Number of actually processed windows

    for i, start in enumerate(starts, start=1):
        end = start + window_size
        window = ir_seq[start:end]
        actual_frames = window.shape[0]

        # 如果窗口帧数不足，直接舍弃这个窗口
        if actual_frames < window_size:
            logger.info("Skipping window %d-%d: only %d frames (required %d frames)",
                       start, end, actual_frames, window_size)
            continue

        # measure per-window processing time (inference + small plotting overhead considered)
        win_start_time = time.time()
        try:
            tensor = torch.from_numpy(window).float().unsqueeze(0).unsqueeze(2).to(cfg.DEVICE)
            with torch.no_grad():
                out = MODEL(tensor, None)
        except Exception as e:
            logger.exception("Model inference failed on window %d-%d: %s", start, end, e)
            per_window_hr.append(float('nan'))
            per_window_times.append(float('nan'))
            continue
        win_time = time.time() - win_start_time
        per_window_times.append(win_time)
        if isinstance(out, (list, tuple)):
            hr_pred = out[0]
            hr_val = float(hr_pred.cpu().numpy().reshape(-1).mean()) if isinstance(hr_pred, torch.Tensor) else float(np.asarray(hr_pred).mean())
        elif isinstance(out, torch.Tensor):
            hr_val = float(out.cpu().numpy().reshape(-1).mean())
        else:
            hr_val = float(np.asarray(out).mean())
        per_window_hr.append(hr_val)
        processed_windows += 1

        # progress percent between 10 and 95 (based on actually processed windows)
        expected_total = len([s for s in starts if ir_seq[s:s + window_size].shape[0] >= window_size])
        frac = processed_windows / max(1, expected_total)
        percent = 10 + int(frac * 85)

        # Calculate timing statistics
        # Filter out NaN values for accurate calculations
        valid_times = [t for t in per_window_times if not np.isnan(t)]
        if len(valid_times) > 0:
            avg_time = float(np.mean(valid_times))
            last_time = valid_times[-1] if len(valid_times) > 0 else 0.0
            total_elapsed = sum(valid_times)
        else:
            avg_time = 0.0
            last_time = 0.0
            total_elapsed = 0.0

        # Estimate remaining time (based on expected number of windows to process)
        remaining = max(0, expected_total - processed_windows)
        eta = avg_time * remaining if avg_time > 0 else 0.0

        # Format time display with more details
        eta_str = f"{eta:.1f}s" if eta > 0 else "Calculating..."
        last_str = f"{last_time:.3f}s" if last_time > 0 else "Processing..."
        avg_str = f"{avg_time:.3f}s" if avg_time > 0 else "Calculating..."
        total_str = f"{total_elapsed:.1f}s" if total_elapsed > 0 else "Starting..."
        stage = f"推理窗口 {processed_windows}/{expected_total} - 最新 HR={hr_val:.1f} bpm"
        try:
            hr_plot = _plot_per_window_hr(per_window_hr)
        except Exception:
            hr_plot = None
        try:
            roi_plot = _plot_window_thumbnails_with_hr(rois, window_size, stride, per_window_hr, max_windows=8)
        except Exception:
            roi_plot = None
        # enhanced progress html with timing info
        try:
            times_img = _plot_per_window_times(per_window_times)
        except Exception:
            times_img = None
        try:
            processing_pipeline_plot = _plot_roi_processing_pipeline(visualization_data)
        except Exception:
            processing_pipeline_plot = None
        prog_html = f"""
        <div class="status-text">{percent}% - {stage}</div>
        <div class="progress-bar">
            <div class="progress-fill" style="width: {percent}%"></div>
        </div>
        <div style="text-align: center; color: rgba(255,255,255,0.8); font-size: 0.8em; margin-top: 8px;">
            Window {processed_windows}/{expected_total} • Total: {total_str} • Last: {last_str} • Avg: {avg_str} • ETA: {eta_str}
        </div>
        """
        yield stage, None, roi_plot, hr_plot, processing_pipeline_plot, None, times_img, prog_html
    # finalize - 只使用有效（非NaN）的HR值计算平均值
    valid_hr_values = [hr for hr in per_window_hr if not np.isnan(hr)]
    avg_hr = float(np.mean(valid_hr_values)) if len(valid_hr_values) > 0 else float('nan')

    details = {
        "total_windows_attempted": total_windows,
        "windows_processed": len(per_window_hr),
        "valid_hr_measurements": len(valid_hr_values),
        "per_window_hr": per_window_hr,
        "per_window_times": per_window_times,
        "preprocess_time_s": preprocess_time
    }
    try:
        thumbs = _plot_window_thumbnails_with_hr(ir_seq, window_size, stride, per_window_hr)
    except Exception:
        thumbs = None
    try:
        hr_plot_final = _plot_per_window_hr(per_window_hr)
    except Exception:
        hr_plot_final = None
    try:
        bright = _plot_sequence_brightness(ir_seq)
    except Exception:
        bright = None
    # include per-window times visualization
    try:
        times_plot = _plot_per_window_times(per_window_times)
    except Exception:
        times_plot = None
    try:
        final_processing_pipeline_plot = _plot_roi_processing_pipeline(visualization_data)
    except Exception:
        final_processing_pipeline_plot = None
    # write diagnostics file into out_dir if available
    try:
        if 'out_dir' in locals() and out_dir is not None:
            import json
            diag = preproc_diag.copy() if preproc_diag is not None else {}
            diag.update({
                "preprocess_time_s": float(preprocess_time),
                "per_window_times_s": [float(x) if not np.isnan(x) else None for x in per_window_times],
                "per_window_hr": [float(x) if not np.isnan(x) else None for x in per_window_hr],
                "avg_hr": float(avg_hr)
            })
            with open(Path(out_dir) / "diagnostics.txt", "w", encoding="utf-8") as f:
                json.dump(diag, f, indent=2, ensure_ascii=False)
            logger.info("Wrote diagnostics to %s", Path(out_dir) / "diagnostics.txt")
    except Exception as e:
        logger.exception("Failed to write diagnostics file: %s", e)
    # 创建美观的分析结果HTML
    valid_percentage = (len(valid_hr_values) / len(per_window_hr) * 100) if len(per_window_hr) > 0 else 0
    hr_status = "Normal" if 60 <= avg_hr <= 100 else "High" if avg_hr > 100 else "Low"
    hr_status_color = "#28a745" if hr_status == "Normal" else "#ffc107" if hr_status == "High" else "#dc3545"

    final_msg = f"""
    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 15px; padding: 20px; margin: 10px 0; color: white; box-shadow: 0 8px 32px rgba(0,0,0,0.1);">
        <div style="text-align: center; margin-bottom: 20px;">
            <h2 style="margin: 0; font-size: 2em; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">🎉 Analysis Complete!</h2>
            <p style="margin: 5px 0; opacity: 0.9;">Heart Rate Detection Results</p>
        </div>

        <div style="display: flex; justify-content: space-around; align-items: center; margin: 20px 0;">
            <div style="text-align: center;">
                <div style="font-size: 3em; font-weight: bold; margin: 10px 0;">{avg_hr:.1f}</div>
                <div style="font-size: 1.2em; opacity: 0.9;">BPM</div>
                <div style="font-size: 0.9em; margin-top: 5px; color: {hr_status_color}; font-weight: bold;">{hr_status}</div>
            </div>
            <div style="width: 2px; height: 80px; background: rgba(255,255,255,0.3); border-radius: 1px;"></div>
            <div style="text-align: center;">
                <div style="font-size: 2.5em; font-weight: bold; margin: 10px 0;">{len(valid_hr_values)}</div>
                <div style="font-size: 1em; opacity: 0.9;">Valid Windows</div>
                <div style="font-size: 0.9em; margin-top: 5px; color: #000000;">{valid_percentage:.1f}% Success</div>
            </div>
        </div>

        <div style="background: rgba(255,255,255,0.1); border-radius: 10px; padding: 15px; margin: 15px 0;">
            <h3 style="margin: 0 0 10px 0; font-size: 1.2em;">📊 Performance Statistics</h3>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
                <div style="background: rgba(255,255,255,0.05); padding: 8px; border-radius: 5px; text-align: center;">
                    <div style="font-weight: bold; color: #000000;">{details['total_windows_attempted']}</div>
                    <div style="font-size: 0.9em; opacity: 0.8;">Total Windows</div>
                </div>
                <div style="background: rgba(255,255,255,0.05); padding: 8px; border-radius: 5px; text-align: center;">
                    <div style="font-weight: bold; color: #000000;">{details['windows_processed']}</div>
                    <div style="font-size: 0.9em; opacity: 0.8;">Processed</div>
                </div>
                <div style="background: rgba(255,255,255,0.05); padding: 8px; border-radius: 5px; text-align: center;">
                    <div style="font-weight: bold; color: #000000;">{preprocess_time:.2f}s</div>
                    <div style="font-size: 0.9em; opacity: 0.8;">Preprocess Time</div>
                </div>
                <div style="background: rgba(255,255,255,0.05); padding: 8px; border-radius: 5px; text-align: center;">
                    <div style="font-weight: bold; color: #000000;">{time.strftime('%H:%M:%S')}</div>
                    <div style="font-size: 0.9em; opacity: 0.8;">Completion Time</div>
                </div>
            </div>
        </div>

        <div style="text-align: center; margin-top: 15px; font-size: 0.9em; opacity: 0.8;">
            💡 Normal resting heart rate for adults is 60-100 BPM
        </div>
    </div>
    """
    final_html = f"""
    <div class="status-text" style="color: #28a745;">✅ 100% - Analysis Complete</div>
    <div class="progress-bar">
        <div class="progress-fill" style="width: 100%; background: linear-gradient(90deg, #28a745, #20c997) !important;"></div>
    </div>
    <div style="text-align: center; color: rgba(255,255,255,0.8); font-size: 0.9em; margin-top: 8px;">
        Preprocessing: {preprocess_time:.3f}s • Avg per-window: {float(np.nanmean(per_window_times)) if len(per_window_times)>0 else 0.0:.3f}s
    </div>
    """
    yield final_msg, thumbs, roi_plot, hr_plot_final, final_processing_pipeline_plot, bright, times_plot, final_html
def build_ui():
    # 自定义CSS样式
    css = """
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    @keyframes slideInRight {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }

    .gradio-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        min-height: 100vh;
        animation: fadeIn 1s ease-out;
    }

    .gr-button {
        background: linear-gradient(45deg, #007bff, #0056b3) !important;
        border: none !important;
        color: white !important;
        font-weight: bold !important;
        padding: 12px 24px !important;
        border-radius: 25px !important;
        box-shadow: 0 4px 15px rgba(0, 123, 255, 0.3) !important;
        transition: all 0.3s ease !important;
        position: relative !important;
        overflow: hidden !important;
    }

    .gr-button::before {
        content: '';
        position: absolute;
        top: 0;
        left: -100%;
        width: 100%;
        height: 100%;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
        transition: left 0.5s;
    }

    .gr-button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0, 123, 255, 0.4) !important;
    }

    .gr-button:hover::before {
        left: 100%;
    }

    .gr-form {
        background: rgba(255, 255, 255, 0.95) !important;
        border-radius: 15px !important;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1) !important;
        backdrop-filter: blur(10px) !important;
        animation: slideInRight 0.6s ease-out;
        transition: transform 0.3s ease, box-shadow 0.3s ease !important;
    }

    .gr-form:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.15) !important;
    }

    .gr-markdown h1 {
        color: white !important;
        text-align: center !important;
        font-size: 2.5em !important;
        font-weight: 700 !important;
        margin-bottom: 10px !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3) !important;
        animation: fadeIn 1.2s ease-out;
    }

    .gr-markdown h3 {
        color: white !important;
        text-align: center !important;
        font-size: 1.5em !important;
        font-weight: 500 !important;
        margin: 20px 0 !important;
    }

    .gr-markdown p {
        color: rgba(255, 255, 255, 0.9) !important;
        text-align: center !important;
        font-size: 1.2em !important;
        margin-bottom: 30px !important;
        animation: fadeIn 1.4s ease-out;
    }

    .progress-bar {
        width: 100% !important;
        height: 28px !important;
        background-color: rgba(255, 255, 255, 0.3) !important;
        border-radius: 14px !important;
        overflow: hidden !important;
        box-shadow: inset 0 2px 6px rgba(0,0,0,0.15) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        animation: fadeIn 0.8s ease-out;
        position: relative !important;
        display: block !important;
        margin: 8px 0 !important;
    }

    .progress-fill {
        height: 100% !important;
        background: linear-gradient(90deg, #28a745, #20c997) !important;
        transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1) !important;
        border-radius: 14px !important;
        position: relative !important;
        display: block !important;
        min-width: 2px !important;
    }

    .progress-fill::after {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        bottom: 0;
        right: 0;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
        animation: slideInRight 2s infinite;
    }

    .status-text {
        color: white !important;
        text-align: center !important;
        font-weight: bold !important;
        margin: 10px 0 15px 0 !important;
        animation: fadeIn 0.6s ease-out;
        font-size: 1.1em !important;
        display: block !important;
        position: relative !important;
        z-index: 1 !important;
    }

    .result-box {
        background: rgba(255, 255, 255, 0.95) !important;
        border-radius: 15px !important;
        padding: 20px !important;
        margin: 15px 0 !important;
        border-left: 5px solid #007bff !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1) !important;
        animation: slideInRight 0.7s ease-out;
        transition: all 0.3s ease !important;
    }

    .result-box:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(0,0,0,0.15) !important;
    }

    .gr-tabs {
        background: rgba(255, 255, 255, 0.95) !important;
        border-radius: 15px !important;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1) !important;
        animation: fadeIn 1.6s ease-out;
    }

    .gr-tab {
        transition: all 0.3s ease !important;
    }

    .gr-tab-selected {
        background: linear-gradient(45deg, #007bff, #0056b3) !important;
        color: white !important;
        border-radius: 10px 10px 0 0 !important;
    }

    /* 响应式设计 */
    @media (max-width: 768px) {
        .gr-markdown h1 {
            font-size: 2em !important;
        }
        .gr-markdown p {
            font-size: 1em !important;
        }
        .gr-button {
            padding: 10px 20px !important;
            font-size: 0.9em !important;
        }
    }

    /* 加载动画 */
    .loading {
        animation: pulse 1.5s infinite !important;
    }

    /* 成功状态样式 */
    .success-text {
        color: #28a745 !important;
        font-weight: bold !important;
    }

    /* 错误状态样式 */
    .error-text {
        color: #dc3545 !important;
        font-weight: bold !important;
    }
    """

    with gr.Blocks(css=css) as demo:
        # 标题区域
        gr.Markdown("""
        # 🚀 UAV IR HRNet
        ## Infrared Video Heart Rate Detection System
        Upload infrared video files and the system will automatically detect and analyze heart rate changes
        """)

        # 输入区域
        with gr.Row():
            with gr.Column(scale=2):
                video_input = gr.File(
                    label="📹 选择视频文件",
                    file_types=[".avi", ".mp4", ".mov"],
                    elem_classes=["gr-form"]
                )
            with gr.Column(scale=1):
                start_time = gr.Number(
                    value=0.0,
                    label="⏰ 开始时间（秒）",
                    minimum=0.0,
                    elem_classes=["gr-form"]
                )

        # 控制按钮
        with gr.Row():
            run_btn = gr.Button("🚀 Start Smart Analysis", size="lg", interactive=True, variant="primary")
            reset_btn = gr.Button("🔄 Reset", size="sm", interactive=True, variant="secondary")

        # 结果显示区域 (使用 HTML 以渲染富文本/卡片)
        with gr.Row():
            output = gr.HTML(
                value="""<div style="padding:12px;color:#333;">Analysis results will be displayed here...</div>""",
                label="📊 Analysis Results",
                elem_classes=["result-box"]
            )

        # 进度条
        progress_html = gr.HTML("""
        <div class="status-text">Ready - Please upload video and start analysis</div>
        <div class="progress-bar">
            <div class="progress-fill" style="width: 0%"></div>
        </div>
        """, label="📈 Analysis Progress")

        # 可视化结果区域
        gr.Markdown("""
        ### 📈 Detailed Analysis Results
        <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); border-radius: 10px; padding: 15px; margin: 10px 0; color: white; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.1);">
            <h3 style="margin: 0; font-size: 1.3em;">🔍 Advanced Analysis Dashboard</h3>
            <p style="margin: 5px 0 0 0; opacity: 0.9; font-size: 0.9em;">Explore detailed metrics and visualizations</p>
        </div>
        """)

        with gr.Tabs():
            with gr.TabItem("🏥 Heart Rate Analysis"):
                with gr.Row():
                    hr_plot = gr.Image(
                        type="pil",
                        label="Heart Rate Trend",
                        elem_classes=["gr-form"]
                    )
                with gr.Row():
                    window_thumbs = gr.Image(
                        type="pil",
                        label="Heart Rate Detection Window Preview",
                        elem_classes=["gr-form"]
                    )

            with gr.TabItem("🔬 ROI Processing Pipeline"):
                with gr.Row():
                    processing_pipeline_plot = gr.Image(
                        type="pil",
                        label="Complete ROI Processing Visualization",
                        elem_classes=["gr-form"]
                    )

            with gr.TabItem("📷 Image Analysis"):
                with gr.Row():
                    roi_thumbs = gr.Image(
                        type="pil",
                        label="ROI Region Extraction Results",
                        elem_classes=["gr-form"]
                    )
                    brightness_plot = gr.Image(
                        type="pil",
                        label="Brightness Change Analysis",
                        elem_classes=["gr-form"]
                    )

            with gr.TabItem("⚡ Performance Monitor"):
                with gr.Row():
                    times_plot = gr.Image(
                        type="pil",
                        label="Processing Time Analysis",
                        elem_classes=["gr-form"]
                    )

        # 页脚
        gr.Markdown("""
        ---
        <div style="text-align: center; color: rgba(255,255,255,0.7);">
        🔬 Deep Learning-based Infrared Heart Rate Detection Technology | Real-time Analysis · High Precision · Contactless
        </div>
        """)

        # 连接事件
        try:
            run_btn.click(
                fn=run_inference,
                inputs=[video_input, start_time],
                outputs=[output, window_thumbs, roi_thumbs, hr_plot, processing_pipeline_plot, brightness_plot, times_plot, progress_html]
            )
            reset_btn.click(
                fn=lambda: ('<div class="status-text">Ready - Please upload video and start analysis</div><div class="progress-bar"><div class="progress-fill" style="width: 0%"></div></div>', None, None, None, None, None, None, '<div class="status-text">Ready - Please upload video and start analysis</div><div class="progress-bar"><div class="progress-fill" style="width: 0%"></div></div>'),
                inputs=[],
                outputs=[output, window_thumbs, roi_thumbs, hr_plot, processing_pipeline_plot, brightness_plot, times_plot, progress_html]
            )
        except NameError:
            pass

    return demo

if __name__ == "__main__":
    demo = build_ui()
    try:
        demo.queue()
    except Exception:
        logger.debug("demo.queue() not available; continuing")
    try:
        demo.launch(server_name="127.0.0.1", share=False)
    except Exception:
        try:
            demo.launch(server_name="0.0.0.0", share=True)
        except Exception as e:
            logger.critical("Failed to launch: %s", e)


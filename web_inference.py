import sys
from pathlib import Path
from typing import Optional, Tuple

project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import logging
logger = logging.getLogger("uav_ir_hrnet.web")
if not logger.handlers:
    h = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    h.setFormatter(fmt)
    logger.addHandler(h)
logger.setLevel(logging.INFO)

import cv2
import numpy as np
import torch
from config import Config
import datetime

# Prefer the exact training preprocessing used during model training.
# Primary: import from package uav_ir_hrnet.data.preprocessing.
# Fallback: local web_preprocessing (simpler) if package preprocessing unavailable.
try:
    from uav_ir_hrnet.data.preprocessing import (
        detect_faces_in_ir_sequence,
        smooth_face_bboxes,
        detect_landmarks_in_sequence,
        extract_face_rois_from_sequence,
        extract_right_cheek_rois_from_sequence,
        extract_cheek_rois_from_sequence_with_landmarks,
        resample_roi_frames_to_fixed_length,
        merge_valid_masks,
        preprocess_ir_sequence,
    )
    logger.info("Using training preprocessing from uav_ir_hrnet.data.preprocessing")
except Exception:
    try:
        from web_preprocessing import (
            detect_faces_in_ir_sequence,
            smooth_face_bboxes,
            detect_landmarks_in_sequence,
            extract_face_rois_from_sequence,
            extract_right_cheek_rois_from_sequence,
            extract_cheek_rois_from_sequence_with_landmarks,
            resample_roi_frames_to_fixed_length,
            merge_valid_masks,
            preprocess_ir_sequence,
        )
        logger.info("Using local web_preprocessing as fallback")
    except Exception:
        # Final fallback: try loading data/preprocessing.py directly from disk
        detect_faces_in_ir_sequence = None
        smooth_face_bboxes = None
        detect_landmarks_in_sequence = None
        extract_face_rois_from_sequence = None
        extract_right_cheek_rois_from_sequence = None
        preprocess_ir_sequence = None
        try:
            import importlib.util
            preproc_path = Path(__file__).parent / "data" / "preprocessing.py"
            if not preproc_path.exists():
                # also try project_root / 'data' in case path differs
                preproc_path = Path(__file__).parent.parent / "data" / "preprocessing.py"
            if preproc_path.exists():
                spec = importlib.util.spec_from_file_location("uav_ir_preprocessing_file", str(preproc_path))
                premod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(premod)
                for name in ("detect_faces_in_ir_sequence", "smooth_face_bboxes", "detect_landmarks_in_sequence", "extract_face_rois_from_sequence", "extract_right_cheek_rois_from_sequence", "extract_cheek_rois_from_sequence_with_landmarks", "resample_roi_frames_to_fixed_length", "merge_valid_masks", "preprocess_ir_sequence"):
                    if hasattr(premod, name):
                        globals()[name] = getattr(premod, name)
                logger.info("Loaded preprocessing from data/preprocessing.py at %s", preproc_path)
        except Exception as e:
            logger.debug("Failed to load data/preprocessing.py directly: %s", e)


def _default_fold1_checkpoint(cfg: Config) -> Path:
    fold1 = cfg.CHECKPOINT_DIR / "kfold" / "fold_1" / "best_model.pth"
    try:
        if fold1.exists():
            return fold1
    except PermissionError:
        return fold1
    root_ckpt = cfg.CHECKPOINT_DIR / "best_model.pth"
    try:
        if root_ckpt.exists():
            return root_ckpt
    except PermissionError:
        return root_ckpt
    return fold1

def load_fold1_model(checkpoint_path: Optional[str] = None, device: Optional[str] = None, cfg: Optional[Config] = None):
    cfg = cfg or Config()
    cfg.USE_IMU_BRANCH = False
    device = device or cfg.DEVICE
    logger.info("Web inference: USE_IMU_BRANCH set to False (IMU branch disabled).")
    try:
        from uav_ir_hrnet import UAVIRHRNet
    except Exception:
        logger.error("UAVIRHRNet not importable")
        return None
    model = UAVIRHRNet(cfg).to(device)
    ckpt = Path(checkpoint_path) if checkpoint_path else _default_fold1_checkpoint(cfg)
    try:
        if not ckpt.exists():
            logger.error("Checkpoint not found: %s", ckpt)
            return None
    except PermissionError as e:
        logger.warning("Permission denied checking checkpoint: %s", e)
        return None
    try:
        checkpoint = torch.load(str(ckpt), map_location=device, weights_only=False)
    except Exception as e:
        logger.exception("Failed to load checkpoint: %s", e)
        return None
    if isinstance(checkpoint, dict):
        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    else:
        state = checkpoint
    try:
        model.load_state_dict(state, strict=False)
        model.eval()
        logger.info("Model loaded and set to eval mode.")
        return model
    except Exception as e:
        logger.exception("Failed to load state into model: %s", e)
        return None

def preprocess_video_for_model(video_path: str, roi_coords: Optional[Tuple[int,int,int,int]] = None, cfg: Optional[Config] = None):
    cfg = cfg or Config()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            ch0 = frame[:,:,0]; ch1 = frame[:,:,1]; ch2 = frame[:,:,2]
            if np.array_equal(ch0, ch1) and np.array_equal(ch0, ch2):
                frame = ch0
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if roi_coords is not None:
            x,y,w,h = roi_coords
            roi = frame[y:y+h, x:x+w]
        else:
            roi = frame
        frames.append(roi)
    cap.release()
    if len(frames) == 0:
        raise ValueError("No frames extracted")
    ir_frames = np.stack(frames, axis=0)
    # ROI extraction
    if roi_coords is not None:
        x,y,w,h = roi_coords
        rois = np.array([f[y:y+h, x:x+w] for f in ir_frames])
        valid_mask = np.ones(len(rois), dtype=bool)
    else:
        if cfg.EXTRACT_FACE_ROI and detect_faces_in_ir_sequence is not None:
            try:
                bboxes, confidences, face_valid_mask = detect_faces_in_ir_sequence(ir_frames, detector_type=cfg.FACE_DETECTOR_TYPE, return_valid_mask=True)
            except Exception:
                bboxes = [None]*len(ir_frames); face_valid_mask = np.ones(len(ir_frames), dtype=bool)
            try:
                bboxes_smoothed = smooth_face_bboxes(bboxes, window_size=max(1, int(cfg.BBOX_SMOOTH_WINDOW)))
            except Exception:
                bboxes_smoothed = bboxes
            if cfg.USE_LANDMARK_BASED_ROI and detect_landmarks_in_sequence is not None:
                try:
                    pred_path = Path(cfg.LANDMARK_PREDICTOR_PATH) if getattr(cfg, "LANDMARK_PREDICTOR_PATH", None) is not None else None
                    logger.info("Attempting landmark detection (dlib) using predictor=%s auto_download=%s", pred_path, getattr(cfg, "AUTO_DOWNLOAD_DLIB_MODEL", False))
                except Exception:
                    logger.info("Attempting landmark detection (dlib) - predictor info unavailable")
                try:
                    landmarks_list, tracked_bboxes = detect_landmarks_in_sequence(
                        ir_frames,
                        bboxes_smoothed,
                        predictor_path=cfg.LANDMARK_PREDICTOR_PATH,
                        use_tracking=cfg.USE_FACE_TRACKING,
                        tracker_type=cfg.FACE_TRACKER_TYPE,
                        auto_download=cfg.AUTO_DOWNLOAD_DLIB_MODEL
                    )
                    # count detections
                    num_landmarks = sum(1 for l in (landmarks_list or []) if l is not None)
                    logger.info("Landmark detection returned landmarks for %d/%d frames", num_landmarks, len(ir_frames))
                    bboxes_for_extraction = tracked_bboxes
                except Exception as e:
                    logger.exception("Landmark detection failed, falling back to smoothed bboxes: %s", e)
                    bboxes_for_extraction = bboxes_smoothed
            else:
                bboxes_for_extraction = bboxes_smoothed
            try:
                # Prefer landmark-based cheek extraction if configured and available
                if getattr(cfg, "USE_LANDMARK_BASED_ROI", False) and 'extract_cheek_rois_from_sequence_with_landmarks' in globals() and extract_cheek_rois_from_sequence_with_landmarks is not None:
                    try:
                        logger.info("Using landmark-based cheek extraction (extract_cheek_rois_from_sequence_with_landmarks).")
                        rois, roi_valid_mask = extract_cheek_rois_from_sequence_with_landmarks(
                            ir_frames,
                            bboxes_for_extraction,
                            predictor_path=cfg.LANDMARK_PREDICTOR_PATH,
                            target_size=tuple(cfg.ROI_TARGET_SIZE),
                            use_tracking=cfg.USE_FACE_TRACKING,
                            tracker_type=cfg.FACE_TRACKER_TYPE,
                            padding_mode=cfg.ROI_PADDING_MODE,
                            padding_value=cfg.ROI_PADDING_VALUE,
                            auto_download=cfg.AUTO_DOWNLOAD_DLIB_MODEL
                        )
                    except Exception as e:
                        logger.exception("Landmark-based cheek extraction failed: %s. Falling back to other ROI extraction.", e)
                        if getattr(cfg, "EXTRACT_RIGHT_CHEEK_ROI", False) and extract_right_cheek_rois_from_sequence is not None:
                            rois, roi_valid_mask = extract_right_cheek_rois_from_sequence(ir_frames, bboxes_for_extraction, target_size=tuple(cfg.ROI_TARGET_SIZE), expand_ratio=cfg.ROI_EXPAND_RATIO, padding_mode=cfg.ROI_PADDING_MODE, padding_value=cfg.ROI_PADDING_VALUE, use_tracking=cfg.USE_FACE_TRACKING)
                        else:
                            rois, roi_valid_mask = extract_face_rois_from_sequence(ir_frames, bboxes_for_extraction, target_size=tuple(cfg.ROI_TARGET_SIZE), expand_ratio=cfg.ROI_EXPAND_RATIO, padding_mode=cfg.ROI_PADDING_MODE, padding_value=cfg.ROI_PADDING_VALUE, use_tracking=cfg.USE_FACE_TRACKING)
                else:
                    if getattr(cfg, "EXTRACT_RIGHT_CHEEK_ROI", False) and extract_right_cheek_rois_from_sequence is not None:
                        rois, roi_valid_mask = extract_right_cheek_rois_from_sequence(ir_frames, bboxes_for_extraction, target_size=tuple(cfg.ROI_TARGET_SIZE), expand_ratio=cfg.ROI_EXPAND_RATIO, padding_mode=cfg.ROI_PADDING_MODE, padding_value=cfg.ROI_PADDING_VALUE, use_tracking=cfg.USE_FACE_TRACKING)
                    else:
                        rois, roi_valid_mask = extract_face_rois_from_sequence(ir_frames, bboxes_for_extraction, target_size=tuple(cfg.ROI_TARGET_SIZE), expand_ratio=cfg.ROI_EXPAND_RATIO, padding_mode=cfg.ROI_PADDING_MODE, padding_value=cfg.ROI_PADDING_VALUE, use_tracking=cfg.USE_FACE_TRACKING)
                # merge valid masks (face detection + roi extraction)
                try:
                    if 'merge_valid_masks' in globals() and merge_valid_masks is not None:
                        valid_mask = merge_valid_masks(valid_mask if 'valid_mask' in locals() else None, face_valid_mask, roi_valid_mask)
                    else:
                        valid_mask = roi_valid_mask
                except Exception:
                    valid_mask = roi_valid_mask
            except Exception as e:
                logger.exception("ROI extraction failed, falling back to raw frames: %s", e)
                rois = ir_frames; valid_mask = np.ones(len(ir_frames), dtype=bool)
        else:
            rois = ir_frames; valid_mask = np.ones(len(ir_frames), dtype=bool)
    # apply preprocess_ir_sequence if available
    if 'preprocess_ir_sequence' in globals() and preprocess_ir_sequence is not None:
        ir_seq = preprocess_ir_sequence(rois, nuc_enabled=cfg.IR_NUC_ENABLED, distortion_correction=cfg.IR_DISTORTION_CORRECTION, denoise=True, valid_mask=valid_mask)
        if isinstance(ir_seq, np.ndarray) and ir_seq.ndim == 4 and ir_seq.shape[1] == 1:
            ir_seq_out = ir_seq[:,0,:,:]
        else:
            ir_seq_out = ir_seq

            # Save ROI sequence and preprocessed frames for visualization/debugging
        try:
            video_stem = Path(video_path).stem if video_path is not None else "video"
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = Path(__file__).parent / "web_outputs" / f"{video_stem}_{ts}"
            roi_raw_dir = out_dir / "roi_raw"
            roi_pre_dir = out_dir / "roi_preprocessed"
            roi_raw_dir.mkdir(parents=True, exist_ok=True)
            roi_pre_dir.mkdir(parents=True, exist_ok=True)

            # save raw ROIs
            rois_arr = np.array(rois)
            for i in range(rois_arr.shape[0]):
                frm = rois_arr[i]
                if frm.dtype != np.uint8:
                    if frm.max() <= 1.5:
                        img = (np.clip(frm, 0.0, 1.0) * 255.0).astype("uint8")
                    else:
                        img = np.clip(frm, 0, 255).astype("uint8")
                else:
                    img = frm
                # ensure 2D -> save grayscale PNG
                cv2.imwrite(str(roi_raw_dir / f"roi_raw_{i:04d}.png"), img)

            # save preprocessed frames (ir_seq_out may be float in [0,1] or [0,255])
            pre_arr = np.array(ir_seq_out)
            for i in range(pre_arr.shape[0]):
                frm = pre_arr[i]
                if frm.dtype != np.uint8:
                    if frm.max() <= 1.5:
                        img = (np.clip(frm, 0.0, 1.0) * 255.0).astype("uint8")
                    else:
                        img = np.clip(frm, 0, 255).astype("uint8")
                else:
                    img = frm
                cv2.imwrite(str(roi_pre_dir / f"roi_pre_{i:04d}.png"), img)
            # build preprocessing diagnostics
            diagnostics = {}
            diagnostics['out_dir'] = str(out_dir)
            diagnostics['video_stem'] = str(video_stem)
            diagnostics['timestamp'] = ts
            diagnostics['num_frames'] = int(len(ir_frames))
            try:
                diagnostics['face_detected_count'] = int(np.sum(face_valid_mask)) if 'face_valid_mask' in locals() and face_valid_mask is not None else None
            except Exception:
                diagnostics['face_detected_count'] = None
            try:
                diagnostics['roi_valid_count'] = int(np.sum(roi_valid_mask)) if 'roi_valid_mask' in locals() and roi_valid_mask is not None else None
            except Exception:
                diagnostics['roi_valid_count'] = None
            try:
                diagnostics['predictor_path'] = str(cfg.LANDMARK_PREDICTOR_PATH) if getattr(cfg, 'LANDMARK_PREDICTOR_PATH', None) is not None else None
            except Exception:
                diagnostics['predictor_path'] = None
            try:
                diagnostics['auto_download_dlib'] = bool(getattr(cfg, 'AUTO_DOWNLOAD_DLIB_MODEL', False))
            except Exception:
                diagnostics['auto_download_dlib'] = None
            try:
                diagnostics['landmark_detected_count'] = int(num_landmarks) if 'num_landmarks' in locals() else None
            except Exception:
                diagnostics['landmark_detected_count'] = None
            logger.info("Saved ROI sequence visualizations to %s", out_dir)
        except Exception as e:
            logger.exception("Failed to save ROI visualizations: %s", e)
        return ir_seq_out, np.array(rois), out_dir, diagnostics
    else:
        ir_seq = np.array(rois).astype(np.float32)/255.0
        return ir_seq, np.array(rois), None, None


def predict_average_hr_over_windows(model, ir_sequence: np.ndarray, cfg: Optional[Config] = None, device: Optional[str] = None) -> Tuple[float, dict]:
    """Sliding-window inference wrapper used by the web UI."""
    cfg = cfg or Config()
    device = device or cfg.DEVICE
    fps = cfg.FPS_IR
    window_seconds = cfg.TEST_WINDOW_SECONDS
    stride_seconds = cfg.TEST_STRIDE_SECONDS
    window_size = int(round(window_seconds * fps))
    if hasattr(cfg, "TEST_STRIDE_FRAMES") and cfg.TEST_STRIDE_FRAMES is not None:
        stride = int(cfg.TEST_STRIDE_FRAMES)
    else:
        stride = int(round(stride_seconds * fps))
    if window_size <= 0:
        raise ValueError("Invalid window size computed from config")
    T = ir_sequence.shape[0]
    hr_list = []
    per_window = []
    for start in range(0, max(1, T - window_size + 1), max(1, stride)):
        end = start + window_size
        if end > T:
            break
        window = ir_sequence[start:end]
        try:
            tensor = torch.from_numpy(window).float().unsqueeze(0).unsqueeze(2).to(device)
            with torch.no_grad():
                out = model(tensor, None)
        except Exception as e:
            logger.exception("Model inference failed on window %d-%d: %s", start, end, e)
            continue
        hr_val = None
        if isinstance(out, (list, tuple)):
            hr_pred = out[0]
            if isinstance(hr_pred, torch.Tensor):
                hr_val = float(hr_pred.cpu().numpy().reshape(-1).mean())
            else:
                hr_val = float(np.asarray(hr_pred).mean())
        elif isinstance(out, torch.Tensor):
            hr_val = float(out.cpu().numpy().reshape(-1).mean())
        else:
            hr_val = float(np.asarray(out).mean())
        per_window.append(hr_val)
        hr_list.append(hr_val)
    if len(hr_list) == 0:
        raise RuntimeError("No windows processed")
    avg_hr = float(np.mean(hr_list))
    details = {
        "num_windows": len(per_window),
        "window_size_frames": window_size,
        "stride_frames": stride,
        "per_window_hr": per_window
    }
    logger.info("predict_average_hr_over_windows completed: avg_hr=%.2f", avg_hr)
    return avg_hr, details


"""提取所有个体的所有场景的HR GT，并计算误差"""
import numpy as np
from pathlib import Path
import sys
from tqdm import tqdm
from collections import defaultdict

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.generic_loader import (
    load_sequence_cache, StandardDatasetStructure,
    load_hr_labels, load_waveform_data, load_timestamps
)
# 路径1方案：从gt_HR.csv获取HR标签，不再使用BVP计算
from config import Config
import cv2

def extract_hr_gt_for_all_subjects(config: Config, output_file: Path):
    """提取所有个体的所有场景的HR GT并保存结果"""
    
    # 直接扫描目录结构（因为数据在p*/v*/source4/下）
    base_dir = config.DATA_ROOT_DIR
    
    print("=" * 80)
    print("扫描数据集...")
    
    all_sequences = []
    for subject_dir in sorted(base_dir.iterdir()):
        if not subject_dir.is_dir() or not subject_dir.name.startswith('p'):
            continue
        
        subject = subject_dir.name
        
        for session_dir in sorted(subject_dir.iterdir()):
            if not session_dir.is_dir() or not session_dir.name.startswith('v'):
                continue
            
            session = session_dir.name
            
            # 查找source4目录
            source_dir = session_dir / 'source4'
            if not source_dir.exists():
                continue
            
            # 查找gt_HR.csv
            hr_csv_path = source_dir / 'gt_HR.csv'
            if not hr_csv_path.exists():
                continue
            
            # 查找视频文件
            video_path = None
            for ext in ['.avi', '.mp4', '.mov', '.mkv', '.AVI', '.MP4', '.MOV', '.MKV']:
                video_path = source_dir / f'video{ext}'
                if video_path.exists():
                    break
            
            if video_path is None:
                continue
            
            all_sequences.append({
                'subject': subject,
                'session': session,
                'ir_dir': source_dir,
                'hr_csv_path': hr_csv_path,
                'video_path': video_path
            })
    
    print(f"找到 {len(all_sequences)} 个序列")
    
    # 过滤subjects和versions
    if config.SUBJECTS is not None:
        all_sequences = [s for s in all_sequences if s['subject'] in config.SUBJECTS]
    if config.VERSIONS is not None:
        all_sequences = [s for s in all_sequences if s['session'] in config.VERSIONS]
    
    print(f"最终处理: {len(all_sequences)} 个序列")
    print("=" * 80)
    
    # 结果统计
    results = []
    subject_stats = defaultdict(lambda: {'total': 0, 'success': 0, 'failed': 0, 'errors': []})
    
    # 处理每个序列
    for seq_info in tqdm(all_sequences, desc="处理序列"):
        subject = seq_info['subject']
        session = seq_info['session']
        hr_csv_path = seq_info.get('hr_csv_path')
        
        # 检查是否有gt_HR.csv
        if hr_csv_path is None or not hr_csv_path.exists():
            results.append({
                'subject': subject,
                'session': session,
                'status': 'no_gt_file',
                'error': 'gt_HR.csv not found'
            })
            subject_stats[subject]['total'] += 1
            subject_stats[subject]['failed'] += 1
            continue
        
        # 读取gt_HR.csv
        try:
            gt_hr_data = np.loadtxt(hr_csv_path, skiprows=1, delimiter=',')
            gt_hr_mean = np.mean(gt_hr_data)
        except Exception as e:
            results.append({
                'subject': subject,
                'session': session,
                'status': 'gt_read_error',
                'error': str(e)
            })
            subject_stats[subject]['total'] += 1
            subject_stats[subject]['failed'] += 1
            continue
        
        # 尝试从cache加载，如果不存在则从原始数据加载
        cache_dir = config.CACHE_DIR / subject / session
        cache_files = list(cache_dir.glob('*.npz'))
        
        waveform = None
        timestamps = None
        hr_labels = None
        num_frames = 0
        
        # 优先尝试从cache加载
        if cache_files:
            cache_file = cache_files[0]
            try:
                ir_frames, hr_labels, waveform, timestamps, imu_data, face_bboxes, valid_mask, _ = load_sequence_cache(cache_file)
                num_frames = len(ir_frames) if ir_frames is not None else 0
            except Exception as e:
                # Cache加载失败，尝试从原始数据加载
                pass
        
        # 如果cache不存在或加载失败，从原始数据加载
        if waveform is None or len(waveform) == 0:
            source_dir = seq_info['ir_dir']
            
            # 加载BVP信号
            wave_csv_path = source_dir / 'wave.csv'
            if wave_csv_path.exists():
                try:
                    waveform = load_waveform_data(wave_csv_path)
                except Exception as e:
                    results.append({
                        'subject': subject,
                        'session': session,
                        'status': 'wave_load_error',
                        'error': f'Failed to load wave.csv: {str(e)}'
                    })
                    subject_stats[subject]['total'] += 1
                    subject_stats[subject]['failed'] += 1
                    continue
            else:
                results.append({
                    'subject': subject,
                    'session': session,
                    'status': 'no_waveform',
                    'error': 'wave.csv not found'
                })
                subject_stats[subject]['total'] += 1
                subject_stats[subject]['failed'] += 1
                continue
            
            # 加载时间戳
            time_txt_path = source_dir / 'time.txt'
            if time_txt_path.exists():
                try:
                    timestamps = load_timestamps(time_txt_path)
                except Exception as e:
                    # 时间戳加载失败，使用视频帧数估算
                    timestamps = None
            
            # 如果没有时间戳，尝试从视频获取帧数
            if timestamps is None or len(timestamps) == 0:
                video_path = seq_info.get('video_path')
                if video_path and video_path.exists():
                    try:
                        cap = cv2.VideoCapture(str(video_path))
                        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        cap.release()
                        if num_frames > 0 and fps > 0:
                            timestamps = np.arange(num_frames) / fps
                    except:
                        pass
            
            # 如果还是没有时间戳，使用默认FPS估算
            if timestamps is None or len(timestamps) == 0:
                fps = config.FPS_IR
                # 根据waveform长度估算帧数
                num_frames = len(waveform)
                timestamps = np.arange(num_frames) / fps
            
            # 加载HR标签（如果还没有）
            if hr_labels is None:
                try:
                    hr_labels = load_hr_labels(hr_csv_path)
                except:
                    hr_labels = None
        
        # 计算窗口HR GT
        try:
            # 设置参数
            fps = config.FPS_IR
            
            # 生成时间戳
            if timestamps is not None and len(timestamps) > 0:
                frame_times = timestamps.copy()
                if frame_times.max() > 10000:
                    frame_times = frame_times / 1000.0
            else:
                # 如果没有时间戳，使用waveform长度估算
                seq_len = len(waveform)
                frame_times = np.arange(seq_len) / fps
            
            t_start = frame_times[0]
            t_end = frame_times[-1]
            T_video = t_end - t_start
            
            L = len(waveform)
            fs_eq = (L - 1) / T_video if T_video > 0 else fps
            
            # 计算先验HR值
            hr_prior = None
            if hr_labels is not None:
                if isinstance(hr_labels, (list, np.ndarray)):
                    hr_prior = np.mean(hr_labels)
                else:
                    hr_prior = hr_labels
            
            # ========== 路径1方案：从gt_HR.csv获取窗口级HR标签 ==========
            # 1. 统一时间轴（以time.txt为准）- 已完成，使用frame_times
            # 2. 给gt_HR.csv补一个"伪时间轴"
            hr_values = None
            hr_times = None
            if hr_labels is not None:
                hr_values = hr_labels
                if isinstance(hr_values, (list, np.ndarray)):
                    hr_values = np.array(hr_values)
                    # 构造伪时间轴：hr_times = linspace(t_start, t_end, M)
                    M = len(hr_values)
                    hr_times = np.linspace(t_start, t_end, M)
                else:
                    # 单个值，转换为数组
                    hr_values = np.array([hr_values])
                    hr_times = np.array([(t_start + t_end) / 2])
            
            # 计算窗口HR（路径1方案）
            window_seconds = getattr(config, 'TRAIN_WINDOW_SECONDS', 10.0)
            stride_seconds = getattr(config, 'TRAIN_STRIDE_SECONDS', 5.0)
            
            window_start = t_start
            window_hrs = []
            
            while window_start + window_seconds <= t_end:
                window_end = window_start + window_seconds
                
                # 从gt_HR.csv获取窗口级HR标签
                hr_gt = None
                if hr_values is not None and hr_times is not None:
                    # 取窗口内的HR点：满足hr_times ∈ [ws, we)的那些HR值
                    window_mask = (hr_times >= window_start) & (hr_times < window_end)
                    hr_in_window = hr_values[window_mask]
                    
                    if len(hr_in_window) > 0:
                        # 若窗口内有多个点：用median（更抗异常点）
                        hr_gt = np.median(hr_in_window)
                    else:
                        # 若窗口内没有HR点：用线性插值在窗口中心时刻tc=(ws+we)/2上取一个HR当标签
                        tc = (window_start + window_end) / 2.0
                        hr_gt = np.interp(tc, hr_times, hr_values)
                
                if hr_gt is not None:
                    window_hrs.append(hr_gt)
                
                window_start += stride_seconds
            
            if len(window_hrs) == 0:
                results.append({
                    'subject': subject,
                    'session': session,
                    'status': 'no_windows',
                    'error': 'No valid windows'
                })
                subject_stats[subject]['total'] += 1
                subject_stats[subject]['failed'] += 1
                continue
            
            # 计算统计信息
            computed_hr_mean = np.mean(window_hrs)
            error = abs(computed_hr_mean - gt_hr_mean)
            error_percent = (error / gt_hr_mean * 100) if gt_hr_mean > 0 else 0
            
            results.append({
                'subject': subject,
                'session': session,
                'status': 'success',
                'gt_hr_mean': gt_hr_mean,
                'computed_hr_mean': computed_hr_mean,
                'error': error,
                'error_percent': error_percent,
                'num_windows': len(window_hrs),
                'fs_eq': fs_eq,
                'fs_eq_corrected': fs_eq_corrected,
                'ratio': ratio if hr_prior and hr_wave_global else None,
                'use_bvp_hr': use_bvp_hr
            })
            
            subject_stats[subject]['total'] += 1
            subject_stats[subject]['success'] += 1
            subject_stats[subject]['errors'].append(error)
            
        except Exception as e:
            results.append({
                'subject': subject,
                'session': session,
                'status': 'computation_error',
                'error': str(e)
            })
            subject_stats[subject]['total'] += 1
            subject_stats[subject]['failed'] += 1
    
    # 保存结果到文件
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("HR GT提取结果报告\n")
        f.write("=" * 80 + "\n\n")
        
        # 总体统计
        total_sequences = len(results)
        success_sequences = len([r for r in results if r['status'] == 'success'])
        failed_sequences = total_sequences - success_sequences
        
        f.write(f"总体统计:\n")
        f.write(f"  总序列数: {total_sequences}\n")
        if total_sequences > 0:
            f.write(f"  成功: {success_sequences} ({success_sequences/total_sequences*100:.1f}%)\n")
            f.write(f"  失败: {failed_sequences} ({failed_sequences/total_sequences*100:.1f}%)\n\n")
        else:
            f.write(f"  成功: 0\n")
            f.write(f"  失败: 0\n\n")
        
        # 成功序列的误差统计
        success_results = [r for r in results if r['status'] == 'success']
        if success_results:
            errors = [r['error'] for r in success_results]
            error_percents = [r['error_percent'] for r in success_results]
            
            f.write(f"误差统计 (成功序列):\n")
            f.write(f"  平均误差: {np.mean(errors):.2f} bpm\n")
            f.write(f"  中位数误差: {np.median(errors):.2f} bpm\n")
            f.write(f"  最小误差: {np.min(errors):.2f} bpm\n")
            f.write(f"  最大误差: {np.max(errors):.2f} bpm\n")
            f.write(f"  标准差: {np.std(errors):.2f} bpm\n")
            f.write(f"  平均相对误差: {np.mean(error_percents):.2f}%\n")
            f.write(f"  中位数相对误差: {np.median(error_percents):.2f}%\n\n")
            
            # 误差分布
            f.write(f"误差分布:\n")
            f.write(f"  < 1 bpm: {len([e for e in errors if e < 1])} ({len([e for e in errors if e < 1])/len(errors)*100:.1f}%)\n")
            f.write(f"  1-5 bpm: {len([e for e in errors if 1 <= e < 5])} ({len([e for e in errors if 1 <= e < 5])/len(errors)*100:.1f}%)\n")
            f.write(f"  5-10 bpm: {len([e for e in errors if 5 <= e < 10])} ({len([e for e in errors if 5 <= e < 10])/len(errors)*100:.1f}%)\n")
            f.write(f"  10-20 bpm: {len([e for e in errors if 10 <= e < 20])} ({len([e for e in errors if 10 <= e < 20])/len(errors)*100:.1f}%)\n")
            f.write(f"  >= 20 bpm: {len([e for e in errors if e >= 20])} ({len([e for e in errors if e >= 20])/len(errors)*100:.1f}%)\n\n")
        
        # Subject级别统计
        f.write("=" * 80 + "\n")
        f.write("Subject级别统计:\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Subject':<10} {'Total':<8} {'Success':<8} {'Failed':<8} {'Avg Error':<12} {'Median Error':<12}\n")
        f.write("-" * 80 + "\n")
        
        for subject in sorted(subject_stats.keys()):
            stats = subject_stats[subject]
            if stats['success'] > 0:
                avg_error = np.mean(stats['errors'])
                median_error = np.median(stats['errors'])
                f.write(f"{subject:<10} {stats['total']:<8} {stats['success']:<8} {stats['failed']:<8} {avg_error:<12.2f} {median_error:<12.2f}\n")
            else:
                f.write(f"{subject:<10} {stats['total']:<8} {stats['success']:<8} {stats['failed']:<8} {'N/A':<12} {'N/A':<12}\n")
        
        f.write("\n")
        
        # 详细结果
        f.write("=" * 80 + "\n")
        f.write("详细结果:\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Subject':<10} {'Session':<10} {'Status':<15} {'GT HR':<10} {'Computed HR':<12} {'Error':<10} {'Error %':<10} {'Windows':<8}\n")
        f.write("-" * 80 + "\n")
        
        for r in results:
            if r['status'] == 'success':
                f.write(f"{r['subject']:<10} {r['session']:<10} {r['status']:<15} "
                       f"{r['gt_hr_mean']:<10.2f} {r['computed_hr_mean']:<12.2f} "
                       f"{r['error']:<10.2f} {r['error_percent']:<10.2f} {r['num_windows']:<8}\n")
            else:
                f.write(f"{r['subject']:<10} {r['session']:<10} {r['status']:<15} "
                       f"{'N/A':<10} {'N/A':<12} {'N/A':<10} {'N/A':<10} {'N/A':<8} "
                       f"({r.get('error', 'Unknown')})\n")
        
        # 失败原因统计
        f.write("\n" + "=" * 80 + "\n")
        f.write("失败原因统计:\n")
        f.write("=" * 80 + "\n")
        failure_reasons = defaultdict(int)
        for r in results:
            if r['status'] != 'success':
                failure_reasons[r['status']] += 1
        
        for reason, count in sorted(failure_reasons.items(), key=lambda x: -x[1]):
            f.write(f"  {reason}: {count}\n")
    
    print(f"\n结果已保存到: {output_file}")
    print(f"成功: {success_sequences}/{total_sequences}")
    if success_results:
        print(f"平均误差: {np.mean(errors):.2f} bpm")
        print(f"中位数误差: {np.median(errors):.2f} bpm")


if __name__ == '__main__':
    config = Config()
    output_file = config.PROJECT_ROOT / 'examples' / 'hr_gt_extraction_report.txt'
    
    print("开始提取所有个体的所有场景的HR GT...")
    extract_hr_gt_for_all_subjects(config, output_file)
    print("完成！")


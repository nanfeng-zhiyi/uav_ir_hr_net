"""可视化缓存结果示例脚本

这个脚本展示了如何使用可视化工具来查看预处理缓存的结果。

使用方法:
    python examples/visualize_cache.py --subject p1 --session v1
    python examples/visualize_cache.py --subject p1 --session v1 --output_dir visualizations
    python examples/visualize_cache.py --list  # 列出所有可用的缓存
    python examples/visualize_cache.py --cache_path data/cache/p1/v1/xxx.npz  # 直接指定缓存文件
"""

import argparse
from pathlib import Path
import sys

# 添加项目根目录的父目录到路径，以便导入 uav_ir_hrnet 模块
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root.parent))

from uav_ir_hrnet.data import visualize_preprocessing_results, visualize_sequence_from_cache
from uav_ir_hrnet.config import Config


def list_available_caches(cache_dir: Path):
    """列出所有可用的缓存文件"""
    if not cache_dir.exists():
        print(f"Cache directory not found: {cache_dir}")
        return  
    
    print(f"\nAvailable caches in {cache_dir}:")
    print("=" * 80)
    
    cache_files = list(cache_dir.rglob("*.npz"))
    if len(cache_files) == 0:
        print("No cache files found.")
        return
    
    # 按subject/session组织
    cache_dict = {}
    for cache_file in cache_files:
        # 假设路径结构: cache_dir/subject/session/cache_key.npz
        parts = cache_file.relative_to(cache_dir).parts
        if len(parts) >= 2:
            subject = parts[0]
            session = parts[1]
            cache_key = cache_file.stem
            if subject not in cache_dict:
                cache_dict[subject] = {}
            if session not in cache_dict[subject]:
                cache_dict[subject][session] = []
            cache_dict[subject][session].append(cache_key)
    
    for subject in sorted(cache_dict.keys()):
        print(f"\nSubject: {subject}")
        for session in sorted(cache_dict[subject].keys()):
            print(f"  Session: {session}")
            for cache_key in cache_dict[subject][session]:
                cache_path = cache_dir / subject / session / f"{cache_key}.npz"
                # 获取文件大小
                size_mb = cache_path.stat().st_size / (1024 * 1024)
                print(f"    - {cache_key} ({size_mb:.2f} MB)")
                print(f"      Path: {cache_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize preprocessing cache results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # 可视化指定subject和session的缓存（自动查找第一个缓存文件）
  python examples/visualize_cache.py --subject p1 --session v1
  
  # 指定输出目录保存可视化结果
  python examples/visualize_cache.py --subject p1 --session v1 --output_dir visualizations
  
  # 可视化指定数量的帧
  python examples/visualize_cache.py --subject p1 --session v1 --num_frames 20
  
  # 可视化指定的帧索引
  python examples/visualize_cache.py --subject p1 --session v1 --frame_indices 0 10 20 30 40
  
  # 直接指定缓存文件路径
  python examples/visualize_cache.py --cache_path data/cache/p1/v1/xxx.npz
  
  # 列出所有可用的缓存
  python examples/visualize_cache.py --list
        """
    )
    
    parser.add_argument(
        '--subject',
        type=str,
        help='Subject ID (e.g., p1, p2)'
    )
    parser.add_argument(
        '--session',
        type=str,
        help='Session ID (e.g., v1, v2)'
    )
    parser.add_argument(
        '--cache_key',
        type=str,
        default=None,
        help='Cache key (if None, will use the first cache file found)'
    )
    parser.add_argument(
        '--cache_path',
        type=str,
        default=None,
        help='Direct path to cache file (.npz)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help='Output directory to save visualization images (if None, will display)'
    )
    parser.add_argument(
        '--num_frames',
        type=int,
        default=10,
        help='Number of frames to visualize (default: 10)'
    )
    parser.add_argument(
        '--frame_indices',
        type=int,
        nargs='+',
        default=None,
        help='Specific frame indices to visualize (e.g., 0 10 20 30)'
    )
    parser.add_argument(
        '--list',
        action='store_true',
        help='List all available cache files'
    )
    parser.add_argument(
        '--cache_dir',
        type=str,
        default=None,
        help='Cache directory (default: use Config.CACHE_DIR)'
    )
    
    args = parser.parse_args()
    
    config = Config()
    cache_dir = Path(args.cache_dir) if args.cache_dir else config.CACHE_DIR
    
    # 列出所有缓存
    if args.list:
        list_available_caches(cache_dir)
        return
    
    # 直接指定缓存文件路径
    if args.cache_path:
        cache_path = Path(args.cache_path)
        if not cache_path.exists():
            print(f"Error: Cache file not found: {cache_path}")
            return
        
        output_dir = Path(args.output_dir) if args.output_dir else None
        visualize_preprocessing_results(
            cache_path=cache_path,
            output_dir=output_dir,
            num_frames=args.num_frames,
            frame_indices=args.frame_indices
        )
        return
    
    # 使用subject和session查找缓存
    if args.subject and args.session:
        output_dir = Path(args.output_dir) if args.output_dir else None
        visualize_sequence_from_cache(
            subject=args.subject,
            session=args.session,
            cache_dir=cache_dir,
            cache_key=args.cache_key,
            output_dir=output_dir,
            num_frames=args.num_frames,
            frame_indices=args.frame_indices
        )
    else:
        parser.print_help()
        print("\nError: Either --cache_path or both --subject and --session must be provided.")
        print("Or use --list to see available caches.")


if __name__ == '__main__':
    main()


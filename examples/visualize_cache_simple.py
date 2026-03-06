"""简单的缓存可视化示例

这个脚本展示了如何在Python代码中直接使用可视化工具。
"""

from pathlib import Path
import sys

# 添加项目根目录的父目录到路径，以便导入 uav_ir_hrnet 模块
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root.parent))

from uav_ir_hrnet.data import visualize_preprocessing_results, visualize_sequence_from_cache
from uav_ir_hrnet.config import Config

# 加载配置
config = Config()

# ========== 方法1: 使用subject和session自动查找缓存 ==========
print("方法1: 使用subject和session自动查找缓存")
print("-" * 60)

# 可视化p1/v1的预处理结果
# 这会自动在cache_dir/p1/v1/目录下查找第一个.npz缓存文件
visualize_sequence_from_cache(
    subject='p1',
    session='v1',
    cache_dir=config.CACHE_DIR,
    output_dir=Path('visualizations/p1_v1'),  # 保存图片到指定目录
    num_frames=10  # 可视化10帧
)

# ========== 方法2: 直接指定缓存文件路径 ==========
print("\n方法2: 直接指定缓存文件路径")
print("-" * 60)

# 如果你知道确切的缓存文件路径
cache_path = config.CACHE_DIR / 'p1' / 'v1' / 'some_cache_key.npz'

if cache_path.exists():
    visualize_preprocessing_results(
        cache_path=cache_path,
        output_dir=Path('visualizations/direct'),  # 保存图片
        num_frames=15,  # 可视化15帧
        frame_indices=None  # None表示均匀采样，也可以指定如[0, 10, 20, 30, 40]
    )
else:
    print(f"Cache file not found: {cache_path}")

# ========== 方法3: 可视化特定帧 ==========
print("\n方法3: 可视化特定帧")
print("-" * 60)

# 可视化指定的帧索引
visualize_sequence_from_cache(
    subject='p1',
    session='v1',
    cache_dir=config.CACHE_DIR,
    output_dir=Path('visualizations/specific_frames'),
    frame_indices=[0, 10, 20, 30, 40, 50, 60, 70, 80, 90]  # 指定要可视化的帧
)

# ========== 方法4: 不保存图片，直接显示（需要图形界面） ==========
print("\n方法4: 直接显示（不保存）")
print("-" * 60)

# 如果output_dir为None，会尝试使用plt.show()显示
# 注意：这需要图形界面支持，在服务器上可能无法使用
# visualize_sequence_from_cache(
#     subject='p1',
#     session='v1',
#     cache_dir=config.CACHE_DIR,
#     output_dir=None,  # None表示显示而不是保存
#     num_frames=10
# )

print("\n可视化完成！")
print(f"图片已保存到: {Path('visualizations').absolute()}")


# UAV-IR Heart Rate Estimation

[English](#english) | [中文](#中文)

---

## English

### Project Overview

UAV-IR is a deep learning project for heart rate estimation from infrared (IR) aerial video. The project includes:

- **Unsupervised Baselines**: GREEN, ICA_POH, OMIT, IR_MEAN_FFT, IR_DIFF
- **Supervised Method**: iBVPNet (3D CNN for IR-based rPPG)

### Directory Structure

```
uav_ir_hrnet/
├── baselines/           # All baseline methods
│   ├── unsupervised/   # Signal-processing methods
│   ├── supervised/     # Deep learning methods (iBVPNet)
│   ├── trainer/        # Training utilities
│   ├── loss/           # Loss functions
│   ├── dataset.py      # Dataset loader
│   ├── evaluate.py     # Evaluation utilities
│   ├── run_unsupervised.py   # Unsupervised evaluation
│   ├── run_supervised.py    # Supervised training/testing
│   └── *.sh            # Shell scripts
├── data/               # Raw data & cache
├── models/             # Model architectures
├── scripts/            # Data processing scripts
└── configs/            # Configuration files
```

### Quick Start

#### 1. Build Dataset Cache

```bash
./scripts/build_cache.sh
```

#### 2. Run Unsupervised Baselines

```bash
# Run all methods
./baselines/run_unsupervised.sh

# Run specific method
METHOD=ir_fft ./baselines/run_unsupervised.sh
```

#### 3. Train & Test Supervised Model

```bash
# Train + Test
./baselines/run_supervised.sh

# Train only
MODE=train ./baselines/run_supervised.sh

# Test only
MODE=test TEST_CKPT=checkpoints/ibvpnet/best.pt ./baselines/run_supervised.sh
```

### Configuration

All parameters can be customized via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `CACHE_FILE` | `data/dataset_cache/...npz` | Dataset cache path |
| `METHOD` | `all` | Unsupervised method |
| `FPS` | `30` | Frame rate |
| `FRAMES` | `300` | Temporal window size |
| `BATCH_SIZE` | `8` | Batch size |
| `EPOCHS` | `50` | Training epochs |
| `LR` | `0.001` | Learning rate |
| `OUTPUT_DIR` | `results/` | Output directory |

---

## 中文

### 项目概述

UAV-IR 是一个基于红外（IR）航拍视频进行心率估计的深度学习项目，包括：

- **无监督基线方法**：GREEN、ICA_POH、OMIT、IR_MEAN_FFT、IR_DIFF
- **有监督方法**：iBVPNet（用于 IR-rPPG 的 3D 卷积神经网络）

### 目录结构

```
uav_ir_hrnet/
├── baselines/           # 所有基线方法
│   ├── unsupervised/   # 信号处理方法
│   ├── supervised/     # 深度学习方法 (iBVPNet)
│   ├── trainer/        # 训练工具
│   ├── loss/           # 损失函数
│   ├── dataset.py      # 数据加载器
│   ├── evaluate.py     # 评估工具
│   ├── run_unsupervised.py   # 无监督评估
│   ├── run_supervised.py    # 有监督训练/测试
│   └── *.sh            # Shell 脚本
├── data/               # 原始数据与缓存
├── models/             # 模型架构
├── scripts/            # 数据处理脚本
└── configs/            # 配置文件
```

### 快速开始

#### 1. 构建数据集缓存

```bash
./scripts/build_cache.sh
```

#### 2. 运行无监督基线

```bash
# 运行所有方法
./baselines/run_unsupervised.sh

# 运行指定方法
METHOD=ir_fft ./baselines/run_unsupervised.sh
```

#### 3. 训练与测试有监督模型

```bash
# 训练 + 测试
./baselines/run_supervised.sh

# 仅训练
MODE=train ./baselines/run_supervised.sh

# 仅测试
MODE=test TEST_CKPT=checkpoints/ibvpnet/best.pt ./baselines/run_supervised.sh
```

### 参数配置

所有参数均可通过环境变量自定义：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `CACHE_FILE` | `data/dataset_cache/...npz` | 数据集缓存路径 |
| `METHOD` | `all` | 无监督方法 |
| `FPS` | `30` | 帧率 |
| `FRAMES` | `300` | 时间窗口大小 |
| `BATCH_SIZE` | `8` | 批大小 |
| `EPOCHS` | `50` | 训练轮数 |
| `LR` | `0.001` | 学习率 |
| `OUTPUT_DIR` | `results/` | 输出目录 |

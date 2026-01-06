# AirfoilCNN-AoA

翼型气动性能预测系统 - 基于深度学习的翼型升阻比(Cl/Cd)预测模型，融合翼型几何图像与攻角(AoA)双分支输入

## 概述

本项目实现了一个专业的翼型气动性能预测系统，使用卷积神经网络(CNN)提取翼型几何特征，结合攻角信息，实现对翼型升阻比的精准预测。

### 核心特性

- **双分支架构**: 图像特征提取 + 攻角编码，融合多模态输入
- **大规模数据**: 32,667个训练样本，涵盖1,550个不同翼型
- **宽泛攻角范围**: -5° ~ +20°，适应多种工况
- **模块化设计**: 清晰的代码结构，易于扩展和维护
- **工程化实践**: 完善的日志系统、配置管理、GPU加速支持
- **模型变体**: 提供标准版(~650K参数)和轻量版(~160K参数)

### 技术栈

- **深度学习框架**: PyTorch
- **数据处理**: NumPy, Pillow
- **可视化**: Matplotlib
- **工具**: scikit-learn, tqdm

---

## 目录

- [项目结构](#项目结构)
- [快速开始](#快速开始)
- [模型架构](#模型架构)
- [配置系统](#配置系统)
- [数据集信息](#数据集信息)
- [评估指标](#评估指标)
- [GPU加速](#gpu加速)
- [代码规范](#代码规范)
- [命令行参数](#命令行参数)
- [性能基准](#性能基准)
- [许可证](#许可证)

---

## 项目结构

```
Release/
├── code/                           # 核心代码目录
│   ├── models/                     # 模型定义
│   │   ├── __init__.py
│   │   └── airfoil_cnn.py         # CNN模型(标准版+轻量版)
│   ├── utils/                      # 工具模块
│   │   ├── __init__.py
│   │   └── logger.py              # 日志系统
│   ├── config.py                   # 集中配置管理
│   ├── preprocess.py              # 数据预处理脚本
│   ├── train.py                   # 训练入口(495行)
│   └── evaluate.py                # 评估脚本(344行)
├── data/                           # 数据目录
│   └── raw/figure_128x128/        # 翼型图像数据集(128×128)
├── docs/                           # 文档目录
│   └── CONFIG_GUIDE.md            # 超参数调优指南
├── outputs/                        # 输出目录(自动创建)
│   ├── models/                     # 保存的模型权重
│   ├── figures/                    # 可视化图表
│   ├── logs/                       # 训练日志
│   └── reports/                    # 评估报告
└── README.md                       # 项目说明
```

---

## 快速开始

### 1. 环境安装

```bash
# 创建虚拟环境(推荐)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# 安装依赖
pip install torch numpy pillow matplotlib scikit-learn tqdm
```

### 2. 数据准备

确保数据文件位于正确位置:

```
data/raw/figure_128x128/    # 翼型图像
data/raw/*.csv              # Cl/Cd标签文件
```

运行数据预处理:

```bash
cd code
python preprocess.py
```

输出: `data/processed/airfoil_dataset.npz`

### 3. 训练模型

```bash
# 使用默认配置训练
python train.py

# 使用 优化配置
python train.py --config  OPTIMIZED

# 自定义训练轮数
python train.py --config  OPTIMIZED --epochs 150
```

训练输出:
- `outputs/models/best_model.pth` - 验证集最佳模型
- `outputs/models/final_model.pth` - 训练最终模型
- `outputs/figures/training_history.png` - 训练损失曲线
- `outputs/logs/training_*.log` - 详细训练日志

### 4. 模型评估

```bash
python evaluate.py
```

评估输出:
- `outputs/figures/predictions_scatter.png` - 预测vs真实散点图
- `outputs/figures/predictions_sequence.png` - 预测序列对比
- `outputs/figures/error_distribution.png` - 误差分布直方图
- `outputs/reports/evaluation_report.txt` - 完整评估报告

---

## 模型架构

### 标准版 AirfoilCNN (~650K 参数)

```
输入:
  - 翼型图像: (Batch, 1, 128, 128)
  - 攻角(AoA): (Batch, 1)

图像特征提取分支:
  Conv2d(1→32)   → BatchNorm → ReLU → MaxPool(128→64)
  Conv2d(32→64)  → BatchNorm → ReLU → MaxPool(64→32)
  Conv2d(64→128) → BatchNorm → ReLU → MaxPool(32→16)
  Conv2d(128→256)→ BatchNorm → ReLU → MaxPool(16→8)
  GlobalAvgPool → 256维特征向量

攻角编码分支:
  Linear(1→32) → ReLU → Dropout
  Linear(32→64) → ReLU
  → 64维特征向量

特征融合与回归:
  Concat([256维图像特征, 64维攻角特征]) → 320维
  Linear(320→128) → ReLU → Dropout
  Linear(128→64)  → ReLU → Dropout
  Linear(64→1)

输出:
  - Cl/Cd预测值: (Batch, 1)
```

### 轻量版 AirfoilCNNLite (~160K 参数)

适用于小数据集或快速原型验证:
- 卷积通道减半: 1→16→32→64
- 攻角编码简化: 1→16→32
- 融合维度降低: 96→64→1

---

## 配置系统

### 基础配置 (config.py:Config)

| 参数类别 | 参数名 | 默认值 | 说明 |
|---------|-------|-------|------|
| **数据** | IMAGE_SIZE | 128 | 图像尺寸 |
| | AOA_RANGE | (-10, 20) | 攻角范围(度) |
| | TRAIN/VAL/TEST_RATIO | 0.7/0.15/0.15 | 数据集划分 |
| **训练** | BATCH_SIZE | 128 | 批大小 |
| | LEARNING_RATE | 1e-3 | 初始学习率 |
| | WEIGHT_DECAY | 1e-5 | L2正则化 |
| | EPOCHS | 100 | 最大训练轮数 |
| | PATIENCE | 25 | 早停耐心值 |
| | DROPOUT | 0.2 | Dropout概率 |
| **优化** | SCHEDULER_FACTOR | 0.5 | 学习率衰减因子 |
| | SCHEDULER_PATIENCE | 7 | 调度器耐心值 |
| | GRADIENT_CLIP_NORM | 1.0 | 梯度裁剪阈值 |

### 预设实验配置

详见 [docs/CONFIG_GUIDE.md](docs/CONFIG_GUIDE.md)

| 配置名 | 批大小 | 学习率 | Dropout | AMP | 适用场景 |
|-------|--------|--------|---------|-----|----------|
| REDUCED_REG | 128 | 1e-3 | 0.2 | No | 基准配置 |
|  _OPTIMIZED | 256 | 2e-3 | 0.2 | Yes |   GPU推荐 |
|  _HIGH_PERF | 256 | 3e-3 | 0.15 | Yes | 追求性能 |
|  _DEEP_OPT | 128 | 1.5e-3 | 0.15 | Yes | 防止欠拟合 |

---

## 数据集信息

| 属性 | 值 |
|------|-----|
| 总样本数 | 32,667 |
| 翼型数量 | 1,550 |
| 图像尺寸 | 128×128×1 (灰度图) |
| 攻角范围 | -5° ~ +20° |
| Cl/Cd范围 | -1526.97 ~ 309.00 |
| 负值占比 | 10.4% (失速工况) |

---

## 评估指标

模型评估使用以下指标:

- **MSE** (Mean Squared Error) - 均方误差
- **RMSE** (Root Mean Squared Error) - 均方根误差
- **MAE** (Mean Absolute Error) - 平均绝对误差
- **R²** (R-squared) - 决定系数
- **MAPE** (Mean Absolute Percentage Error) - 平均相对误差
- **Accuracy@X%** - 相对误差在X%以内的样本比例

---

## GPU加速

### 混合精度训练 (AMP)

自动在 配置中启用:

- **速度提升**: 50-100%
- **显存节省**: ~40%
- **使用方式**: `--config OPTIMIZED`

### DataLoader优化

- `pin_memory=True` - 加速CPU到GPU传输
- `num_workers=4` - 多进程数据加载
- `persistent_workers=True` - 保持工作进程

---

## 代码规范

本项目遵循以下工程实践:

- **KISS原则**: 代码简洁直观，避免过度设计
- **DRY原则**: 复用代码逻辑，统一实现方式
- **单一职责**: 每个模块职责明确
- **配置分离**: 超参数集中管理
- **日志完善**: 详细的训练日志记录
- **错误处理**: 健壮的边界检查和异常处理

---

## 命令行参数

### train.py

```bash
python train.py [OPTIONS]

选项:
  --config NAME       使用预设配置 (REDUCED_REG, OPTIMIZED, etc.)
  --epochs N          覆盖训练轮数
  --batch-size N      覆盖批大小
  --lr FLOAT          覆盖学习率
  --dropout FLOAT     覆盖Dropout概率
  --device DEVICE     指定设备 (cuda/cpu)
```

---

## 性能基准

当前基准性能 (REDUCED_REG配置):

```
R² = 0.557
MAE = 10.35
RMSE = 29.44
Accuracy@5% = 11.22%
Accuracy@10% = 22.87%
```

使用 优化配置的预期改进详见 [docs/CONFIG_GUIDE.md](docs/CONFIG_GUIDE.md)

---

## 作者

**LIUXU**

## 更新日志

### 2025-01-06

初始版本
- 实现双分支CNN模型
- 完善数据预处理流程
- 添加  GPU优化配置
- 完整的文档和配置系统

---

## 许可证

本项目仅供学习和研究使用。

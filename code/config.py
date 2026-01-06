"""
配置文件 - 集中管理所有超参数和路径配置
"""

import os
import torch


class Config:
    """基础配置类"""

    # === 路径配置 ===
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    IMAGE_DIR = os.path.join(RAW_DATA_DIR, 'figure_128x128')

    OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
    MODEL_DIR = os.path.join(OUTPUT_DIR, 'models')
    FIGURE_DIR = os.path.join(OUTPUT_DIR, 'figures')
    LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
    REPORT_DIR = os.path.join(OUTPUT_DIR, 'reports')

    # 数据文件路径
    DATASET_PATH = os.path.join(PROCESSED_DATA_DIR, 'airfoil_dataset.npz')
    BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.pth')
    FINAL_MODEL_PATH = os.path.join(MODEL_DIR, 'final_model.pth')

    # === 数据配置 ===
    IMAGE_SIZE = 128
    IMAGE_CHANNELS = 1
    NUM_FOILS = 1550
    AOA_RANGE = (-10.0, 20.0)  # 默认攻角范围（度）
    AOA_EPS = 1e-6  # 攻角范围判断阈值

    # 数据集划分比例
    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15

    # 随机种子
    RANDOM_SEED = 42

    # === 训练配置 ===
    BATCH_SIZE = 128
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-5
    EPOCHS = 100
    PATIENCE = 25
    DROPOUT = 0.2
    GRADIENT_CLIP_NORM = 1.0

    # 学习率调度器配置
    SCHEDULER_MODE = 'min'
    SCHEDULER_FACTOR = 0.5
    SCHEDULER_PATIENCE = 7

    # === 模型配置 ===
    MODEL_TYPE = 'standard'  # 'standard' 或 'lite'
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # === 数据预处理配置 ===
    # 异常值过滤阈值
    LABEL_ABS_MAX = 2000.0

    # 攻角归一化默认范围（当所有攻角相同时使用）
    AOA_NORM_DEFAULT_MIN = -10.0
    AOA_NORM_DEFAULT_MAX = 20.0

    # 图像位深度检测
    IMAGE_NORM_DEFAULT_MAX = 65535.0  # 默认16位
    IMAGE_NORM_SAMPLES = 5  # 检查前N个样本确定位深度

    # === 评估配置 ===
    EVAL_BATCH_SIZE = 128
    EVAL_DROPOUT = 0.2  # 评估时使用相同的 dropout（虽然 eval 模式下不生效）

    # 相对误差阈值（用于计算准确率）
    ERROR_THRESHOLDS = [0.05, 0.10, 0.15, 0.20]

    # === 日志配置 ===
    LOG_LEVEL = 'INFO'  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    LOG_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'


class ExperimentConfigs:
    """预定义的实验配置"""

    # 当前推荐配置（降低正则化）
    REDUCED_REG = {
        'name': 'REDUCED_REG',
        'description': '降低正则化强度，减少过拟合风险',
        'batch_size': 128,
        'learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'dropout': 0.2,
        'patience': 25,
        'use_amp': False,
        'augment': 'none'
    }

    # 更大学习率
    LARGER_LR = {
        'name': 'LARGER_LR',
        'description': '使用更大的学习率加快收敛',
        'batch_size': 128,
        'learning_rate': 2e-3,
        'weight_decay': 1e-5,
        'dropout': 0.2,
        'patience': 25,
        'use_amp': False,
        'augment': 'none'
    }

    # 更小批次
    SMALL_BATCH = {
        'name': 'SMALL_BATCH',
        'description': '使用更小的批次大小，增加梯度更新频率',
        'batch_size': 64,
        'learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'dropout': 0.2,
        'patience': 25,
        'use_amp': False,
        'augment': 'none'
    }

    # 最小正则化
    MINIMAL_REG = {
        'name': 'MINIMAL_REG',
        'description': '使用最小的正则化强度',
        'batch_size': 128,
        'learning_rate': 1e-3,
        'weight_decay': 1e-6,
        'dropout': 0.15,
        'patience': 25,
        'use_amp': False,
        'augment': 'none'
    }

    # 平衡配置
    BALANCED = {
        'name': 'BALANCED',
        'description': '平衡的配置，适用于大多数情况',
        'batch_size': 128,
        'learning_rate': 1.5e-3,
        'weight_decay': 1e-5,
        'dropout': 0.25,
        'patience': 25,
        'use_amp': False,
        'augment': 'none'
    }

    # === NVIDIA   GPU 优化配置 ===

    #   优化配置（推荐）
    OPTIMIZED = {
        'name': ' _OPTIMIZED',
        'description': 'NVIDIA   GPU 优化配置 - 混合精度训练 + 大批次',
        'batch_size': 256,
        'learning_rate': 2e-3,
        'weight_decay': 1e-5,
        'dropout': 0.2,
        'patience': 20,
        'use_amp': True,
        'augment': 'light',
        'grad_clip': 1.0,
        'num_workers': 4
    }

    #   高性能配置
    HIGH_PERF = {
        'name': ' _HIGH_PERF',
        'description': '  高性能配置 - 更大学习率 + 更快调度',
        'batch_size': 256,
        'learning_rate': 3e-3,
        'weight_decay': 1e-5,
        'dropout': 0.15,
        'patience': 15,
        'use_amp': True,
        'augment': 'light',
        'grad_clip': 1.0,
        'num_workers': 4
    }

    #   深度优化配置（低正则化）
    DEEP_OPT = {
        'name': ' _DEEP_OPT',
        'description': '  深度优化 - 小批次 + 更低正则化',
        'batch_size': 128,
        'learning_rate': 1.5e-3,
        'weight_decay': 5e-6,
        'dropout': 0.15,
        'patience': 20,
        'use_amp': True,
        'augment': 'light',
        'grad_clip': 1.5,
        'num_workers': 4
    }


def get_config(config_name='REDUCED_REG'):
    """
    获取预定义的实验配置

    Args:
        config_name: 配置名称

    Returns:
        dict: 配置字典
    """
    configs = ExperimentConfigs()
    if hasattr(configs, config_name):
        return getattr(configs, config_name)
    else:
        print(f"警告: 未找到配置 '{config_name}'，使用默认配置 REDUCED_REG")
        return configs.REDUCED_REG


def update_config_from_dict(base_config, updates):
    """
    用字典更新配置

    Args:
        base_config: 基础配置（Config 类或字典）
        updates: 更新的配置字典

    Returns:
        dict: 更新后的配置
    """
    if isinstance(base_config, type):
        # 如果是 Config 类，转换为字典
        config = {k: v for k, v in vars(base_config).items()
                  if not k.startswith('_') and k.isupper()}
    else:
        config = base_config.copy()

    config.update(updates)
    return config


# 创建默认配置实例
config = Config()

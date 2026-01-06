"""
Training script for airfoil Cl/Cd prediction with AoA input

关键改进：
1. 使用训练集的统计量进行标签归一化，避免信息泄漏
2. 从 config.py 读取配置
3. 改进攻角归一化边界检查
4. 保存归一化参数供评估使用
"""

import os
import sys

# Must set backend BEFORE importing matplotlib
os.environ['MPLBACKEND'] = 'Agg'
# Disable matplotlib config file to avoid corrupted config errors
os.environ['MATPLOTLIBDATA'] = '/dev/null'

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from datetime import datetime
import argparse

# Safe matplotlib import
try:
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
except Exception as e:
    print(f"Warning: matplotlib import failed: {e}")
    plt = None

from models import create_model
from utils import setup_logger, create_output_dirs
from config import config, get_config


class AirfoilDataset(Dataset):
    """
    翼型数据集

    重要：标签现在是原始值（未归一化），归一化将在训练时使用训练集统计量进行
    """

    def __init__(self, data_path, label_min=None, label_max=None, label_mean=None, label_std=None):
        # 加载数据
        data = np.load(data_path)

        self.images = data['images']  # (N, 16384)
        self.labels = data['labels']  # (N, 1) 原始 Cl/Cd 值（未归一化）
        self.aoas = data['aoas']       # (N, 1)
        self.foil_ids = data['foil_ids']  # (N,)

        # 归一化参数（如果提供）
        self.label_min = label_min
        self.label_max = label_max
        self.label_mean = label_mean
        self.label_std = label_std

        # 归一化攻角到 [-1, 1]
        self.aoa_min, self.aoa_max = self.aoas.min(), self.aoas.max()

        # 防止除零错误：当所有攻角相同时，使用默认范围
        if self.aoa_max - self.aoa_min < config.AOA_EPS:
            print(f"警告: 攻角范围过小 [{self.aoa_min}, {self.aoa_max}]，使用默认范围")
            self.aoa_min = config.AOA_NORM_DEFAULT_MIN
            self.aoa_max = config.AOA_NORM_DEFAULT_MAX

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # 图像: (16384,) -> (1, 128, 128)
        img = self.images[idx].reshape(1, 128, 128).astype(np.float32)

        # 攻角: 归一化到 [-1, 1]
        aoa = self.aoas[idx]
        aoa_norm = 2 * (aoa - self.aoa_min) / (self.aoa_max - self.aoa_min) - 1
        # 确保 aoa_norm 是标量并转换为 float32
        aoa_norm = float(aoa_norm.item()) if hasattr(aoa_norm, 'item') else float(aoa_norm)

        # 标签: 如果提供了归一化参数，则归一化到 [-1, 1]
        label = self.labels[idx].astype(np.float32).item()

        if self.label_min is not None and self.label_max is not None:
            # 归一化到 [-1, 1]
            label_range = self.label_max - self.label_min
            if label_range > config.AOA_EPS:
                label_norm = 2 * (label - self.label_min) / label_range - 1
            else:
                label_norm = 0.0  # 如果范围太小，归一化为0
            label = label_norm

        return {
            'image': torch.from_numpy(img),
            'aoa': torch.tensor([aoa_norm], dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.float32),
            'foil_id': int(self.foil_ids[idx])
        }


class Trainer:
    """训练器 - 支持混合精度训练"""

    def __init__(self, model, criterion, optimizer, scheduler, device, logger,
                 use_amp=False, grad_clip=1.0):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.logger = logger
        self.use_amp = use_amp and torch.cuda.is_available()
        self.grad_clip = grad_clip

        # AMP 混合精度训练
        if self.use_amp:
            self.scaler = GradScaler()
            logger.info(f"已启用混合精度训练 (AMP)")
        else:
            self.scaler = None

        self.history = {
            'train_loss': [],
            'val_loss': []
        }

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0

        pbar = tqdm(train_loader, desc="训练")
        for batch in pbar:
            images = batch['image'].to(self.device, non_blocking=True)
            aoas = batch['aoa'].to(self.device, non_blocking=True)
            labels = batch['label'].to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            # 前向传播 - 使用混合精度
            if self.use_amp:
                with autocast():
                    outputs = self.model(images, aoas)
                    loss = self.criterion(outputs, labels.unsqueeze(1))

                # 反向传播 - 混合精度
                self.scaler.scale(loss).backward()

                # 梯度裁剪
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # 标准精度训练
                outputs = self.model(images, aoas)
                loss = self.criterion(outputs, labels.unsqueeze(1))

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
                self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})

        return total_loss / len(train_loader)

    def validate(self, val_loader):
        """验证"""
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(self.device, non_blocking=True)
                aoas = batch['aoa'].to(self.device, non_blocking=True)
                labels = batch['label'].to(self.device, non_blocking=True)

                # 前向传播
                if self.use_amp:
                    with autocast():
                        outputs = self.model(images, aoas)
                        loss = self.criterion(outputs, labels.unsqueeze(1))
                else:
                    outputs = self.model(images, aoas)
                    loss = self.criterion(outputs, labels.unsqueeze(1))

                total_loss += loss.item()

        return total_loss / len(val_loader)

    def train(self, train_loader, val_loader, epochs, patience):
        """完整训练流程"""
        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(epochs):
            self.logger.info(f"\nEpoch {epoch+1}/{epochs}")

            # 训练
            train_loss = self.train_epoch(train_loader)

            # 验证
            val_loss = self.validate(val_loader)

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)

            self.logger.info(f"训练损失: {train_loss:.6f} | 验证损失: {val_loss:.6f}")

            # 学习率调度
            self.scheduler.step(val_loss)

            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.save_checkpoint('best_model.pth', epoch, val_loss)
            else:
                patience_counter += 1
                self.logger.info(f"验证损失未改善 ({patience_counter}/{patience})")

            if patience_counter >= patience:
                self.logger.info(f"早停触发! 验证损失连续 {patience} 轮未改善")
                break

        # 保存最终模型
        self.save_checkpoint('final_model.pth', epoch, val_loss)

        return self.history

    def save_checkpoint(self, filename, epoch, val_loss):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'history': self.history
        }

        save_path = os.path.join(config.MODEL_DIR, filename)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(checkpoint, save_path)
        self.logger.info(f"模型已保存: {save_path} (Val Loss: {val_loss:.6f})")


def plot_history(history, save_path):
    """绘制训练历史"""
    if plt is None:
        print("matplotlib unavailable, skipping plot")
        return

    plt.figure(figsize=(10, 5))
    plt.plot(history['train_loss'], label='训练损失')
    plt.plot(history['val_loss'], label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"训练曲线已保存: {save_path}")
    plt.close()


def save_normalization_params(label_min, label_max, label_mean, label_std, save_path):
    """保存归一化参数供评估使用"""
    params = {
        'label_min': label_min,
        'label_max': label_max,
        'label_mean': label_mean,
        'label_std': label_std
    }
    np.savez(save_path, **params)
    print(f"归一化参数已保存: {save_path}")


def main():
    """
    主函数 - 支持命令行参数

    运行方式：
    python train.py                           # 使用默认配置
    python train.py --config  _OPTIMIZED     # 使用   优化配置
    python train.py --config  _HIGH_PERF --epochs 150  # 自定义训练轮数
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='翼型 Cl/Cd 预测模型训练')
    parser.add_argument('--config', type=str, default='REDUCED_REG',
                       choices=['REDUCED_REG', 'LARGER_LR', 'SMALL_BATCH', 'MINIMAL_REG',
                               'BALANCED', ' _OPTIMIZED', ' _HIGH_PERF', ' _DEEP_OPT'],
                       help='实验配置名称')
    parser.add_argument('--epochs', type=int, default=None,
                       help='训练轮数（覆盖默认值）')
    args = parser.parse_args()

    # === 使用配置文件 ===
    exp_config = get_config(args.config)

    # 覆盖训练轮数（如果指定）
    if args.epochs:
        epochs = args.epochs
    else:
        epochs = config.EPOCHS

    # 创建输出目录
    create_output_dirs(config.OUTPUT_DIR)

    # 设置日志
    logger = setup_logger(log_dir=config.LOG_DIR)
    logger.info("="*60)
    logger.info("翼型Cl/Cd预测模型训练")
    logger.info("="*60)

    # 设备
    device = torch.device(config.DEVICE)
    logger.info(f"使用设备: {device}")

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"GPU: {gpu_name}")
        logger.info(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # === 加载数据 ===
    logger.info("正在加载数据...")
    full_dataset = AirfoilDataset(config.DATASET_PATH)

    # 数据划分: 按翼型ID划分，避免数据泄漏
    unique_foils = np.unique(full_dataset.foil_ids)
    np.random.seed(config.RANDOM_SEED)
    np.random.shuffle(unique_foils)

    n_foils = len(unique_foils)
    train_foils = unique_foils[:int(config.TRAIN_RATIO * n_foils)]
    val_foils = unique_foils[int(config.TRAIN_RATIO * n_foils):int((config.TRAIN_RATIO + config.VAL_RATIO) * n_foils)]
    test_foils = unique_foils[int((config.TRAIN_RATIO + config.VAL_RATIO) * n_foils):]

    # 创建翼型到样本索引的映射
    foil_to_indices = {}
    for idx, foil_id in enumerate(full_dataset.foil_ids):
        if foil_id not in foil_to_indices:
            foil_to_indices[foil_id] = []
        foil_to_indices[foil_id].append(idx)

    # 获取各数据集的样本索引
    train_indices = []
    val_indices = []
    test_indices = []

    for foil in train_foils:
        train_indices.extend(foil_to_indices.get(foil, []))
    for foil in val_foils:
        val_indices.extend(foil_to_indices.get(foil, []))
    for foil in test_foils:
        test_indices.extend(foil_to_indices.get(foil, []))

    # === 关键修复：使用训练集统计量进行标签归一化 ===
    logger.info("\n使用训练集统计量进行标签归一化（避免信息泄漏）...")
    train_labels = full_dataset.labels[train_indices]
    label_min = train_labels.min()
    label_max = train_labels.max()
    label_mean = train_labels.mean()
    label_std = train_labels.std()

    logger.info(f"训练集标签统计:")
    logger.info(f"  最小值: {label_min:.2f}")
    logger.info(f"  最大值: {label_max:.2f}")
    logger.info(f"  均值: {label_mean:.2f}")
    logger.info(f"  标准差: {label_std:.2f}")
    logger.info(f"  范围: {label_max - label_min:.2f}")

    # 使用训练集统计量创建新的数据集实例
    train_dataset_full = AirfoilDataset(
        config.DATASET_PATH,
        label_min=label_min,
        label_max=label_max,
        label_mean=label_mean,
        label_std=label_std
    )

    # 创建子数据集
    train_dataset = torch.utils.data.Subset(train_dataset_full, train_indices)
    val_dataset = torch.utils.data.Subset(train_dataset_full, val_indices)
    test_dataset = torch.utils.data.Subset(train_dataset_full, test_indices)

    # 统计信息
    train_pct = len(train_indices) / len(full_dataset) * 100
    val_pct = len(val_indices) / len(full_dataset) * 100
    test_pct = len(test_indices) / len(full_dataset) * 100

    logger.info(f"\n数据集划分（按翼型ID，避免泄漏）:")
    logger.info(f"  训练集: {len(train_indices)} 样本, {len(train_foils)} 个翼型 ({train_pct:.1f}%)")
    logger.info(f"  验证集: {len(val_indices)} 样本, {len(val_foils)} 个翼型 ({val_pct:.1f}%)")
    logger.info(f"  测试集: {len(test_indices)} 样本, {len(test_foils)} 个翼型 ({test_pct:.1f}%)")

    # 优化的 DataLoader 配置
    num_workers = exp_config.get('num_workers', 2)
    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=exp_config['batch_size'],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=exp_config['batch_size'],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=exp_config['batch_size'],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=num_workers > 0
    )

    # 保存归一化参数供评估使用
    norm_params_path = os.path.join(config.MODEL_DIR, 'normalization_params.npz')
    save_normalization_params(label_min, label_max, label_mean, label_std, norm_params_path)

    # === 创建模型 ===
    logger.info("\n正在创建模型...")
    model = create_model(model_type=config.MODEL_TYPE, dropout=exp_config['dropout'], device=device)
    params = model.get_num_params()
    logger.info(f"模型参数: {params['trainable']:,} (可训练)")

    # 记录配置
    logger.info(f"\n训练配置: {exp_config['name']}")
    logger.info(f"  描述: {exp_config['description']}")
    logger.info(f"  批大小: {exp_config['batch_size']}")
    logger.info(f"  学习率: {exp_config['learning_rate']}")
    logger.info(f"  权重衰减: {exp_config['weight_decay']}")
    logger.info(f"  Dropout: {exp_config['dropout']}")
    logger.info(f"  最大轮数: {epochs}")
    logger.info(f"  早停耐心: {exp_config['patience']}")
    if exp_config.get('use_amp'):
        logger.info(f"  混合精度: 启用")

    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=exp_config['learning_rate'],
                            weight_decay=exp_config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=config.SCHEDULER_MODE,
        factor=config.SCHEDULER_FACTOR,
        patience=config.SCHEDULER_PATIENCE
    )

    # === 训练 ===
    logger.info("\n" + "="*60)
    logger.info("开始训练")
    logger.info("="*60)

    trainer = Trainer(
        model,
        criterion,
        optimizer,
        scheduler,
        device,
        logger,
        use_amp=exp_config.get('use_amp', False),
        grad_clip=exp_config.get('grad_clip', config.GRADIENT_CLIP_NORM)
    )
    history = trainer.train(train_loader, val_loader, epochs, exp_config['patience'])

    # === 保存结果 ===
    # 绘制训练曲线
    plot_history(history, os.path.join(config.FIGURE_DIR, 'training_history.png'))

    logger.info("\n训练完成!")
    logger.info(f"最佳验证损失: {min(history['val_loss']):.6f}")
    logger.info(f"最终训练损失: {history['train_loss'][-1]:.6f}")
    logger.info(f"最终验证损失: {history['val_loss'][-1]:.6f}")


if __name__ == "__main__":
    main()

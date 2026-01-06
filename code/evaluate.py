"""
Evaluation script for trained model

关键改进：
1. 使用 config.py 配置
2. 修复 norm_factor 参数问题
3. 从归一化参数文件加载统计量
4. 与训练脚本保持一致的数据集划分
"""

import os
import sys

# Must set environment variables BEFORE any matplotlib import
os.environ['MPLBACKEND'] = 'Agg'
os.environ['MATPLOTLIBDATA'] = '/dev/null'

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Safe matplotlib import
try:
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
except Exception as e:
    print(f"Warning: matplotlib import failed: {e}")
    plt = None

from models import create_model
from train import AirfoilDataset
from config import config


def r2_score_torch(targets, predictions):
    """Calculate R² score (pure NumPy implementation)"""
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - targets.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0


def mean_absolute_error_torch(targets, predictions):
    """Calculate MAE (pure NumPy implementation)"""
    return np.mean(np.abs(targets - predictions))


def mean_squared_error_torch(targets, predictions):
    """Calculate MSE (pure NumPy implementation)"""
    return np.mean((targets - predictions) ** 2)


def evaluate_model(model, test_loader, device, label_min, label_max):
    """
    评估模型

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        device: 设备
        label_min: 训练集标签最小值（用于反归一化）
        label_max: 训练集标签最大值（用于反归一化）

    Returns:
        metrics: 评估指标字典
    """
    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device)
            aoas = batch['aoa'].to(device)
            labels = batch['label'].to(device)

            # 前向传播 (aoas 已经是 (B, 1) 形状，不需要 unsqueeze)
            outputs = model(images, aoas)

            predictions.extend(outputs.cpu().numpy().flatten())
            targets.extend(labels.cpu().numpy().flatten())

    # 转换为numpy数组
    predictions = np.array(predictions)
    targets = np.array(targets)

    # 反归一化（从 [-1, 1] 恢复到原始值范围）
    # 训练时的归一化公式: labels_norm = 2 * (labels - label_min) / label_range - 1
    # 反归一化公式: labels_real = (labels_norm + 1) / 2 * label_range + label_min
    label_range = label_max - label_min

    predictions_real = (predictions + 1) / 2 * label_range + label_min
    targets_real = (targets + 1) / 2 * label_range + label_min

    # 计算指标
    mse = mean_squared_error_torch(targets_real, predictions_real)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error_torch(targets_real, predictions_real)
    r2 = r2_score_torch(targets_real, predictions_real)

    # 相对误差
    rel_errors = np.abs(predictions_real - targets_real) / (np.abs(targets_real) + 1e-6)
    mape = np.mean(rel_errors) * 100
    median_ape = np.median(rel_errors) * 100

    # 准确率
    acc_5 = np.mean(rel_errors < 0.05) * 100
    acc_10 = np.mean(rel_errors < 0.10) * 100
    acc_15 = np.mean(rel_errors < 0.15) * 100
    acc_20 = np.mean(rel_errors < 0.20) * 100

    metrics = {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape,
        'median_ape': median_ape,
        'acc_5': acc_5,
        'acc_10': acc_10,
        'acc_15': acc_15,
        'acc_20': acc_20,
        'predictions': predictions_real,
        'targets': targets_real
    }

    return metrics


def plot_results(metrics, save_dir):
    """绘制评估结果"""
    if plt is None:
        print("Warning: matplotlib not available, skipping plots")
        return

    os.makedirs(save_dir, exist_ok=True)

    predictions = metrics['predictions']
    targets = metrics['targets']

    # 1. 预测 vs 真值散点图
    plt.figure(figsize=(10, 10))
    plt.scatter(targets, predictions, s=1, alpha=0.5)
    min_val = min(targets.min(), predictions.min())
    max_val = max(targets.max(), predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='理想预测')
    plt.xlabel('真实值 Cl/Cd')
    plt.ylabel('预测值 Cl/Cd')
    plt.title(f'预测值 vs 真实值 (R²={metrics["r2"]:.4f})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.savefig(os.path.join(save_dir, 'predictions_scatter.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 2. 预测序列图
    plt.figure(figsize=(15, 5))
    sample_size = min(500, len(predictions))
    plt.plot(range(sample_size), targets[:sample_size], 'b-', alpha=0.7, label='真实值')
    plt.plot(range(sample_size), predictions[:sample_size], 'r-', alpha=0.7, label='预测值')
    plt.xlabel('样本索引')
    plt.ylabel('Cl/Cd')
    plt.title('预测序列对比 (前500个样本)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'predictions_sequence.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 3. 相对误差分布
    rel_errors = np.abs(predictions - targets) / (np.abs(targets) + 1e-6) * 100
    plt.figure(figsize=(10, 6))
    plt.hist(rel_errors, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=5, color='r', linestyle='--', label='5% 误差线')
    plt.axvline(x=10, color='orange', linestyle='--', label='10% 误差线')
    plt.xlabel('相对误差 (%)')
    plt.ylabel('频数')
    plt.title(f'相对误差分布 (中位数: {np.median(rel_errors):.2f}%)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, 'error_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()


def print_metrics(metrics):
    """打印评估指标"""
    print("\n" + "="*60)
    print("评估结果")
    print("="*60)

    print("\n回归指标:")
    print(f"  MSE:  {metrics['mse']:.6f}")
    print(f"  RMSE: {metrics['rmse']:.6f}")
    print(f"  MAE:  {metrics['mae']:.6f}")
    print(f"  R²:   {metrics['r2']:.6f}")

    print("\n相对误差:")
    print(f"  平均相对误差 (MAPE):  {metrics['mape']:.2f}%")
    print(f"  中位相对误差:        {metrics['median_ape']:.2f}%")

    print("\n准确率:")
    print(f"  准确率@5%:  {metrics['acc_5']:.2f}%")
    print(f"  准确率@10%: {metrics['acc_10']:.2f}%")
    print(f"  准确率@15%: {metrics['acc_15']:.2f}%")
    print(f"  准确率@20%: {metrics['acc_20']:.2f}%")

    print("\n" + "="*60 + "\n")


def save_report(metrics, save_path):
    """保存评估报告"""
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("翼型Cl/Cd预测模型评估报告\n")
        f.write("="*60 + "\n\n")

        f.write("回归指标:\n")
        f.write(f"  MSE:  {metrics['mse']:.6f}\n")
        f.write(f"  RMSE: {metrics['rmse']:.6f}\n")
        f.write(f"  MAE:  {metrics['mae']:.6f}\n")
        f.write(f"  R²:   {metrics['r2']:.6f}\n\n")

        f.write("相对误差:\n")
        f.write(f"  平均相对误差 (MAPE):  {metrics['mape']:.2f}%\n")
        f.write(f"  中位相对误差:        {metrics['median_ape']:.2f}%\n\n")

        f.write("准确率:\n")
        f.write(f"  准确率@5%:  {metrics['acc_5']:.2f}%\n")
        f.write(f"  准确率@10%: {metrics['acc_10']:.2f}%\n")
        f.write(f"  准确率@15%: {metrics['acc_15']:.2f}%\n")
        f.write(f"  准确率@20%: {metrics['acc_20']:.2f}%\n")

    print(f"评估报告已保存: {save_path}")


def main():
    # === 使用配置文件 ===
    device = torch.device(config.DEVICE)
    print(f"使用设备: {device}")

    # === 加载归一化参数 ===
    norm_params_path = os.path.join(config.MODEL_DIR, 'normalization_params.npz')
    if os.path.exists(norm_params_path):
        norm_data = np.load(norm_params_path)
        label_min = float(norm_data['label_min'])
        label_max = float(norm_data['label_max'])
        label_mean = float(norm_data['label_mean'])
        label_std = float(norm_data['label_std'])
        print(f"\n从文件加载归一化参数: {norm_params_path}")
        print(f"  标签范围: [{label_min:.2f}, {label_max:.2f}]")
        print(f"  标签均值: {label_mean:.2f} ± {label_std:.2f}")
    else:
        print(f"\n警告: 未找到归一化参数文件 {norm_params_path}")
        print("使用数据集中的统计信息...")
        data = np.load(config.DATASET_PATH)
        label_min = float(data['stat_min'])
        label_max = float(data['stat_max'])
        label_mean = float(data['stat_mean'])
        label_std = float(data['stat_std'])
        print(f"  标签范围: [{label_min:.2f}, {label_max:.2f}]")
        print(f"  标签均值: {label_mean:.2f} ± {label_std:.2f}")
        print("\n注意: 这可能导致评估结果不准确，因为使用了全局统计量")

    # === 加载数据 ===
    print("\n正在加载数据...")
    # 使用与训练时相同的归一化参数
    full_dataset = AirfoilDataset(
        config.DATASET_PATH,
        label_min=label_min,
        label_max=label_max,
        label_mean=label_mean,
        label_std=label_std
    )

    # 数据划分: 与训练脚本保持一致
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

    # 获取测试集的样本索引
    test_indices = []
    for foil in test_foils:
        test_indices.extend(foil_to_indices.get(foil, []))

    # 创建测试数据集
    test_dataset = torch.utils.data.Subset(full_dataset, test_indices)

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )

    # 显示实际占比
    test_pct = len(test_indices) / len(full_dataset) * 100
    print(f"测试集: {len(test_indices)} 样本, {len(test_foils)} 个翼型 ({test_pct:.1f}%)")

    # === 加载模型 ===
    print(f"\n正在加载模型: {config.BEST_MODEL_PATH}...")
    model = create_model(
        model_type=config.MODEL_TYPE,
        dropout=config.EVAL_DROPOUT,
        device=device
    )

    checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"模型已加载")
    print(f"  (Epoch {checkpoint['epoch']}, Val Loss: {checkpoint['val_loss']:.6f})")

    # === 评估 ===
    print("\n正在评估模型...")
    metrics = evaluate_model(model, test_loader, device, label_min, label_max)

    # 打印结果
    print_metrics(metrics)

    # 绘制结果
    plot_results(metrics, config.FIGURE_DIR)

    # 保存报告
    report_path = os.path.join(config.REPORT_DIR, 'evaluation_report.txt')
    save_report(metrics, report_path)

    print("评估完成!")


if __name__ == "__main__":
    main()

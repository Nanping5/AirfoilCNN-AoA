#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data preprocessing script - Generate dataset with AoA information from raw data

Process:
1. Read Cl/Cd labels and AoA from CSV files
2. Read airfoil images from image files
3. Match labels, images and AoA
4. Save as .npz format (images, labels, AoA)
"""

import os
import glob
import numpy as np
from PIL import Image
from tqdm import tqdm
from config import config


def parse_aoa_from_filename(filename):
    """
    从文件名解析攻角

    Args:
        filename: 如 '1_n5_data.png' 或 '1_p10_data.png'

    Returns:
        int: 攻角值，如 -5 或 10
    """
    name = filename.replace('_data.png', '')
    parts = name.split('_')

    if len(parts) == 2:
        foil_id, aoa_str = parts
        if aoa_str == '0':
            return 0
        elif aoa_str.startswith('n'):
            return -int(aoa_str[1:])
        elif aoa_str.startswith('p'):
            return int(aoa_str[1:])
        else:
            try:
                return int(float(aoa_str))
            except:
                return None
    return None


def load_csv_labels(csv_dir):
    """
    从CSV文件加载标签数据

    CSV格式说明:
    - 每个翼型占3列: Alpha(攻角), Cl/Cd值, 空列
    - 第一行是表头，后续是数据行
    - 文件名如 "1_100.csv" 表示翼型编号 1-100

    Args:
        csv_dir: CSV文件所在目录

    Returns:
        dict: {(foil_id, aoa): cl_cd_value}
    """
    print("正在加载CSV标签数据...")

    csv_files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
    label_dict = {}
    skipped_non_integer = 0  # 记录跳过的非整度攻角数量

    for csv_file in tqdm(csv_files, desc="处理CSV文件"):
        # 解析翼型编号范围
        basename = os.path.basename(csv_file).replace('.csv', '')
        try:
            start, end = map(int, basename.split('_'))
        except:
            print(f"跳过无法解析的文件名: {basename}")
            continue

        # 读取所有行
        with open(csv_file, 'r') as f:
            lines = f.readlines()

        if len(lines) < 2:
            continue

        # 第一行是表头，获取列数
        header = lines[0].strip().split(',')

        # 计算翼型数量 (每个翼型占3列)
        num_foils = (len(header) // 3)

        # 处理每一行数据
        for line in lines[1:]:
            values = line.strip().split(',')

            # 遍历每个翼型
            for foil_idx in range(num_foils):
                foil_id = start + foil_idx

                # 每个翼型占3列: Alpha, Value, Empty
                alpha_idx = foil_idx * 3
                value_idx = foil_idx * 3 + 1

                if value_idx >= len(values):
                    break

                try:
                    # 解析攻角
                    alpha_str = values[alpha_idx].strip()
                    if not alpha_str or alpha_str == 'Alpha':
                        continue

                    aoa = float(alpha_str)

                    # 只处理整度攻角
                    if aoa % 1 != 0:
                        skipped_non_integer += 1
                        continue

                    # 解析Cl/Cd值
                    value_str = values[value_idx].strip()
                    if not value_str:
                        continue

                    cl_cd = float(value_str)

                    # 过滤异常值
                    if abs(cl_cd) > config.LABEL_ABS_MAX:
                        continue

                    label_dict[(foil_id, int(aoa))] = cl_cd

                except (ValueError, IndexError) as e:
                    continue

    print(f"共加载 {len(label_dict)} 条标签记录")
    if skipped_non_integer > 0:
        print(f"注意: {skipped_non_integer} 条非整度攻角数据已被过滤")
    return label_dict


def load_images_and_match_labels(image_dir, label_dict):
    """
    加载图像并匹配标签

    Args:
        image_dir: 图像文件目录
        label_dict: 标签字典

    Returns:
        tuple: (images, labels, aoas, foil_ids)
    """
    print("正在加载图像并匹配标签...")

    images = []
    labels = []
    aoas = []
    foil_ids = []
    missing_labels = []

    # 检测图像数据类型用于归一化 - 检查多个样本确保一致性
    sample_imgs = []
    foil_folders = sorted([f for f in os.listdir(image_dir)
                          if os.path.isdir(os.path.join(image_dir, f))],
                          key=int)

    # 检查前 N 个翼型文件夹的图像
    check_count = min(config.IMAGE_NORM_SAMPLES, len(foil_folders))
    for foil_folder in foil_folders[:check_count]:
        folder_path = os.path.join(image_dir, foil_folder)
        image_files = glob.glob(os.path.join(folder_path, "*.png"))
        if image_files:
            sample_img = np.array(Image.open(image_files[0]))
            sample_imgs.append(sample_img)

    # 动态确定归一化最大值
    if sample_imgs:
        # 使用所有样本的最大值，确保一致性
        max_values = [img.max() for img in sample_imgs]
        norm_max = max(max(max_values), 1.0)
        print(f"检测到图像位深度（检查了 {len(sample_imgs)} 个样本）: {norm_max}")
        # 检查一致性
        if len(set(max_values)) > 1:
            print(f"警告: 检测到不同的位深度 {set(max_values)}，使用最大值 {norm_max}")
    else:
        norm_max = config.IMAGE_NORM_DEFAULT_MAX
        print(f"无法检测图像位深度，使用默认归一化最大值: {norm_max}")

    for foil_folder in tqdm(foil_folders, desc="处理翼型"):
        foil_id = int(foil_folder)
        folder_path = os.path.join(image_dir, foil_folder)

        # 遍历该翼型的所有图像
        image_files = glob.glob(os.path.join(folder_path, "*.png"))

        for img_file in image_files:
            filename = os.path.basename(img_file)
            aoa = parse_aoa_from_filename(filename)

            if aoa is None:
                continue

            # 查找对应的标签
            key = (foil_id, aoa)
            if key in label_dict:
                # 读取图像
                img = Image.open(img_file)
                img_array = np.array(img, dtype=np.float32)

                # 动态归一化到 [0, 1]
                img_array = img_array / norm_max

                # 展平
                img_flat = img_array.reshape(-1)

                images.append(img_flat)
                labels.append(label_dict[key])
                aoas.append(aoa)
                foil_ids.append(foil_id)
            else:
                missing_labels.append(key)

    print(f"成功匹配 {len(images)} 个样本")
    if missing_labels:
        print(f"警告: {len(missing_labels)} 个图像没有匹配到标签")
        print(f"缺失示例（前5个）: {missing_labels[:5]}")

    return (
        np.array(images),
        np.array(labels).reshape(-1, 1),
        np.array(aoas).reshape(-1, 1),
        np.array(foil_ids)
    )


def save_dataset(images, labels, aoas, foil_ids, output_path):
    """
    保存数据集

    重要：标签不进行归一化，保留原始 Cl/Cd 值
    归一化将在训练阶段使用训练集的统计量进行，避免信息泄漏

    Args:
        images: 图像数据 (N, 16384)
        labels: Cl/Cd标签 (N, 1) - 原始值，未归一化
        aoas: 攻角 (N, 1)
        foil_ids: 翼型编号 (N,)
        output_path: 输出文件路径
    """
    print(f"正在保存数据集到 {output_path}...")

    # 计算标签统计信息（用于参考，不进行归一化）
    y_min = labels.min()
    y_max = labels.max()
    y_mean = labels.mean()
    y_std = labels.std()

    # 保存原始数据（不归一化标签）
    np.savez(
        output_path,
        images=images,                    # (N, 16384) 图像数据
        labels=labels,                    # (N, 1) 原始 Cl/Cd 值（未归一化）
        aoas=aoas,                        # (N, 1) 攻角（度）
        foil_ids=foil_ids,               # (N,) 翼型编号
        # 保存统计信息供参考
        stat_min=y_min,
        stat_max=y_max,
        stat_mean=y_mean,
        stat_std=y_std
    )

    print(f"数据集保存成功!")
    print(f"  - 样本数: {len(images)}")
    print(f"  - 图像维度: {images.shape}")
    print(f"  - 标签范围: [{y_min:.2f}, {y_max:.2f}]")
    print(f"  - 标签均值: {y_mean:.2f} ± {y_std:.2f}")
    print(f"  - 攻角范围: [{aoas.min():.0f}°, {aoas.max():.0f}°]")
    print(f"\n注意: 标签未进行归一化。归一化将在训练时使用训练集统计量进行。")


def print_dataset_statistics(images, labels, aoas, foil_ids):
    """打印数据集统计信息"""
    print("\n" + "="*60)
    print("数据集统计信息")
    print("="*60)

    print(f"\n样本数量: {len(images)}")
    print(f"图像尺寸: {int(np.sqrt(images.shape[1]))}x{int(np.sqrt(images.shape[1]))}")

    print(f"\n翼型数量: {len(np.unique(foil_ids))}")
    print(f"翼型编号范围: #{foil_ids.min()} ~ #{foil_ids.max()}")

    print(f"\n攻角范围: {aoas.min():.0f}° ~ {aoas.max():.0f}°")
    print(f"唯一攻角数: {len(np.unique(aoas))}")
    print(f"攻角分布: {sorted(np.unique(aoas))}")

    print(f"\nCl/Cd统计:")
    print(f"  最小值: {labels.min():.2f}")
    print(f"  最大值: {labels.max():.2f}")
    print(f"  均值: {labels.mean():.2f}")
    print(f"  标准差: {labels.std():.2f}")
    print(f"  中位数: {np.median(labels):.2f}")

    # 负值统计
    neg_count = (labels < 0).sum()
    print(f"  负值数量: {neg_count} ({neg_count/len(labels)*100:.1f}%)")

    print("\n" + "="*60 + "\n")


def main():
    data_dir = './data/raw'
    output_dir = './data/processed'
    output_name = 'airfoil_dataset.npz'

    # 路径设置
    csv_dir = data_dir
    image_dir = os.path.join(data_dir, 'figure_128x128')
    output_path = os.path.join(output_dir, output_name)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    print("="*60)
    print("翼型数据预处理脚本")
    print("="*60)
    print(f"CSV目录: {csv_dir}")
    print(f"图像目录: {image_dir}")
    print(f"输出路径: {output_path}")
    print()

    # 1. 加载CSV标签
    label_dict = load_csv_labels(csv_dir)

    # 2. 加载图像并匹配标签
    images, labels, aoas, foil_ids = load_images_and_match_labels(
        image_dir, label_dict
    )

    # 3. 打印统计信息
    print_dataset_statistics(images, labels, aoas, foil_ids)

    # 4. 保存数据集
    save_dataset(images, labels, aoas, foil_ids, output_path)

    print("预处理完成!")


if __name__ == "__main__":
    main()

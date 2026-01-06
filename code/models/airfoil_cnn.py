"""
Airfoil Cl/Cd prediction CNN model with AoA input
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AirfoilCNN(nn.Module):
    """
    带攻角输入的翼型Cl/Cd预测模型

    架构:
        图像(1x128x128) → CNN特征提取 → 256维特征
        攻角(标量)      → MLP编码器   → 64维特征
                              ↓ 拼接
                         回归头 → Cl/Cd预测
    """

    def __init__(self, dropout=0.3):
        super(AirfoilCNN, self).__init__()

        # === 图像特征提取器 ===
        # 4层卷积，逐步增加通道数，减小空间尺寸
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # 128 -> 64
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # 64 -> 32
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # 32 -> 16
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)  # 16 -> 8
        )

        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # (B, 256, 8, 8) -> (B, 256, 1, 1)

        # === 攻角编码器 ===
        self.aoa_encoder = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, 64),
            nn.ReLU(inplace=True)
        )

        # === 回归头 ===
        # 图像特征(256) + 攻角特征(64) = 320
        self.regressor = nn.Sequential(
            nn.Linear(320, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, img, aoa):
        """
        前向传播

        Args:
            img: (B, 1, 128, 128) 翼型图像
            aoa: (B, 1) 攻角（度）

        Returns:
            (B, 1) Cl/Cd预测值
        """
        # 图像特征提取
        x = self.conv1(img)   # (B, 32, 64, 64)
        x = self.conv2(x)     # (B, 64, 32, 32)
        x = self.conv3(x)     # (B, 128, 16, 16)
        x = self.conv4(x)     # (B, 256, 8, 8)
        x = self.global_pool(x)  # (B, 256, 1, 1)
        img_feat = x.view(x.size(0), -1)  # (B, 256)

        # 攻角编码
        aoa_feat = self.aoa_encoder(aoa)  # (B, 64)

        # 特征融合
        combined = torch.cat([img_feat, aoa_feat], dim=1)  # (B, 320)

        # 回归预测
        output = self.regressor(combined)  # (B, 1)

        return output

    def get_num_params(self):
        """获取参数数量"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}


class AirfoilCNNLite(nn.Module):
    """
    轻量级版本 - 参数更少，适合小数据集
    """

    def __init__(self, dropout=0.2):
        super(AirfoilCNNLite, self).__init__()

        # 更轻量的卷积结构
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # 攻角编码器
        self.aoa_encoder = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 32)
        )

        # 回归头
        self.regressor = nn.Sequential(
            nn.Linear(96, 64),  # 64 + 32
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, img, aoa):
        x = self.conv1(img)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.global_pool(x)
        img_feat = x.view(x.size(0), -1)

        aoa_feat = self.aoa_encoder(aoa)
        combined = torch.cat([img_feat, aoa_feat], dim=1)

        return self.regressor(combined)

    def get_num_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'total': total, 'trainable': trainable}


def create_model(model_type='standard', dropout=0.3, device='cpu'):
    """
    创建模型

    Args:
        model_type: 'standard' 或 'lite'
        dropout: Dropout概率
        device: 设备

    Returns:
        模型实例
    """
    if model_type == 'lite':
        model = AirfoilCNNLite(dropout=dropout)
    else:
        model = AirfoilCNN(dropout=dropout)

    return model.to(device)


if __name__ == "__main__":
    # 测试模型
    print("测试 AirfoilCNN (标准版):")
    model = AirfoilCNN(dropout=0.3)
    params = model.get_num_params()
    print(f"  总参数: {params['total']:,}")
    print(f"  可训练: {params['trainable']:,}")

    # 前向传播测试
    img = torch.randn(4, 1, 128, 128)
    aoa = torch.randn(4, 1)
    out = model(img, aoa)
    print(f"  输出形状: {out.shape}")

    print("\n测试 AirfoilCNNLite (轻量版):")
    model_lite = AirfoilCNNLite(dropout=0.2)
    params_lite = model_lite.get_num_params()
    print(f"  总参数: {params_lite['total']:,}")
    print(f"  可训练: {params_lite['trainable']:,}")

    out_lite = model_lite(img, aoa)
    print(f"  输出形状: {out_lite.shape}")

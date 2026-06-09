"""
MobileNetV3-Large 人脸关键点检测模型

基于 MobileNetV3-Large backbone, 支持 5点/98点 关键点检测。
适用于 WFLW 数据集训练, 输出归一化坐标 [0,1]。

架构:
    MobileNetV3-Large backbone
        → Conv1x1 降维
        → DeConv 上采样 (恢复空间分辨率)
        → Conv 产出 heatmap / 坐标
        → NME Loss (Normalized Mean Error)

训练: WFLW 98点 或 5点关键点
推理: SCRFD检测 → 对齐裁剪 → MobileNetV3 关键点检测
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

from models.mobilenetv3_arcface import MobileNetV3Large, _make_divisible


# ─── 关键点检测 Head ─────────────────────────────────────────────────────────

class KeypointHead(nn.Module):
    """
    关键点检测头

    支持 heatmap 模式和坐标回归模式:
    - heatmap: 输出 (B, num_keypoints, H, W) 的热力图, soft-argmax 得坐标
    - regression: 输出 (B, num_keypoints*2) 的归一化坐标

    heatmap 模式精度更高, 但推理稍慢; regression 模式简单直接, 适合部署。
    """

    def __init__(
        self,
        in_channels: int = 960,
        num_keypoints: int = 98,
        head_mode: str = 'heatmap',
        heatmap_size: int = 64,
        width_mult: float = 1.0,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.head_mode = head_mode
        self.heatmap_size = heatmap_size

        deconv_channels = _make_divisible(256 * width_mult)

        if head_mode == 'heatmap':
            # DeConv 上采样: 4→8→16→32→64 (4层, 输出64×64 heatmap)
            # 112×112 输入 → backbone 输出 4×4 → 4次 stride-2 上采样 → 64×64
            self.deconv_layers = nn.Sequential(
                # 4×4 → 8×8
                nn.ConvTranspose2d(in_channels, deconv_channels, 4, 2, 1, bias=False),
                nn.BatchNorm2d(deconv_channels),
                nn.ReLU(inplace=True),
                # 8×8 → 16×16
                nn.ConvTranspose2d(deconv_channels, deconv_channels, 4, 2, 1, bias=False),
                nn.BatchNorm2d(deconv_channels),
                nn.ReLU(inplace=True),
                # 16×16 → 32×32
                nn.ConvTranspose2d(deconv_channels, deconv_channels, 4, 2, 1, bias=False),
                nn.BatchNorm2d(deconv_channels),
                nn.ReLU(inplace=True),
                # 32×32 → 64×64
                nn.ConvTranspose2d(deconv_channels, deconv_channels, 4, 2, 1, bias=False),
                nn.BatchNorm2d(deconv_channels),
                nn.ReLU(inplace=True),
            )
            # Heatmap 预测 (带残差卷积块)
            self.heatmap_conv = nn.Sequential(
                nn.Conv2d(deconv_channels, deconv_channels, 3, 1, 1, bias=False),
                nn.BatchNorm2d(deconv_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(deconv_channels, num_keypoints, 1, 1, 0),
            )
        else:
            # 坐标回归模式
            mid_channels = _make_divisible(512 * width_mult)
            self.regress = nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, 1, 1, 0, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(mid_channels, num_keypoints * 2),
                nn.Sigmoid(),  # 归一化到 [0, 1]
            )

    def forward(self, x: torch.Tensor, return_heatmap: bool = False):
        """
        Args:
            x: backbone 输出 (B, C, H', W'), H'=W'=input_size/32
            return_heatmap: 是否同时返回 heatmap (训练时用于 heatmap supervision)
        Returns:
            坐标 (B, num_keypoints, 2), 归一化到 [0,1]
            若 return_heatmap=True, 额外返回 heatmap (B, K, H, W)
        """
        if self.head_mode == 'heatmap':
            x = self.deconv_layers(x)
            heatmap = self.heatmap_conv(x)  # (B, K, H, W)
            # soft-argmax: 从 heatmap 提取坐标
            coords = self._heatmap_to_coord(heatmap)
            if return_heatmap:
                return coords, heatmap
            return coords
        else:
            coords = self.regress(x)  # (B, K*2)
            coords = coords.view(-1, self.num_keypoints, 2)
            if return_heatmap:
                return coords, None
            return coords

    def _heatmap_to_coord(self, heatmap: torch.Tensor) -> torch.Tensor:
        """Soft-argmax: 从 heatmap 提取归一化坐标"""
        B, K, H, W = heatmap.shape
        # softmax over spatial dims
        heatmap = heatmap.view(B, K, -1)
        heatmap = F.softmax(heatmap, dim=2)
        heatmap = heatmap.view(B, K, H, W)

        # 构建 x, y 坐标网格, 归一化到 [0,1]
        x_grid = torch.arange(W, device=heatmap.device, dtype=heatmap.dtype).view(1, 1, 1, W)
        y_grid = torch.arange(H, device=heatmap.device, dtype=heatmap.dtype).view(1, 1, H, 1)

        x_coord = (heatmap * x_grid).sum(dim=(2, 3)) / (W - 1)  # (B, K)
        y_coord = (heatmap * y_grid).sum(dim=(2, 3)) / (H - 1)  # (B, K)

        coords = torch.stack([x_coord, y_coord], dim=2)  # (B, K, 2)
        return coords

    def get_heatmap(self, x: torch.Tensor) -> torch.Tensor:
        """获取 heatmap (可视化用)"""
        if self.head_mode == 'heatmap':
            x = self.deconv_layers(x)
            return self.heatmap_conv(x)
        return None


# ─── 完整模型 ─────────────────────────────────────────────────────────────────

class MobileNetV3Keypoint(nn.Module):
    """
    MobileNetV3-Large 人脸关键点检测模型

    输入: (B, 3, 112, 112) 对齐后的人脸
    输出: (B, num_keypoints, 2) 归一化坐标 [0,1]
    """

    def __init__(
        self,
        num_keypoints: int = 98,
        input_size: int = 112,
        width_mult: float = 1.0,
        head_mode: str = 'heatmap',
        heatmap_size: int = 56,
        pretrained_backbone: bool = False,
        freeze_backbone: bool = False,
    ):
        """
        Args:
            num_keypoints: 关键点数量 (5 或 98)
            input_size: 输入图像尺寸
            width_mult: 宽度乘子
            head_mode: 'heatmap' (热力图) 或 'regression' (坐标回归)
            heatmap_size: heatmap 尺寸 (仅 heatmap 模式)
            pretrained_backbone: 加载 ImageNet 预训练权重
            freeze_backbone: 冻结 backbone
        """
        super().__init__()
        self.num_keypoints = num_keypoints
        self.input_size = input_size
        self.head_mode = head_mode

        # Backbone
        self.backbone = MobileNetV3Large(input_size=input_size, width_mult=width_mult)

        # Keypoint Head
        self.head = KeypointHead(
            in_channels=self.backbone.last_channel,
            num_keypoints=num_keypoints,
            head_mode=head_mode,
            heatmap_size=heatmap_size,
            width_mult=width_mult,
        )

        if pretrained_backbone:
            self.backbone.load_pretrained_imagenet()

        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen, only head will be trained")

    def _unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone unfrozen, all parameters will be trained")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) 输入图像
        Returns:
            coords: (B, num_keypoints, 2) 归一化坐标
        """
        feat = self.backbone(x)
        coords = self.head(feat)
        return coords

    def forward_train(self, x: torch.Tensor):
        """训练前向, 同时返回 heatmap 用于 heatmap supervision"""
        feat = self.backbone(x)
        coords, heatmap = self.head(feat, return_heatmap=True)
        return coords, heatmap

    def get_heatmap(self, x: torch.Tensor) -> torch.Tensor:
        """获取 heatmap 可视化"""
        feat = self.backbone(x)
        return self.head.get_heatmap(feat)

    def get_info(self) -> dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())

        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'backbone_params': backbone_params,
            'head_params': head_params,
            'total_params_M': total_params / 1e6,
            'model_size_MB': total_params * 4 / 1e6,
        }


# ─── 工厂函数 ─────────────────────────────────────────────────────────────────

def build_mobilenetv3_keypoint(
    num_keypoints: int = 98,
    input_size: int = 112,
    width_mult: float = 1.0,
    head_mode: str = 'heatmap',
    pretrained: bool = False,
    freeze_backbone: bool = False,
) -> MobileNetV3Keypoint:
    return MobileNetV3Keypoint(
        num_keypoints=num_keypoints,
        input_size=input_size,
        width_mult=width_mult,
        head_mode=head_mode,
        pretrained_backbone=pretrained,
        freeze_backbone=freeze_backbone,
    )


# ─── 测试 ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    configs = [
        {'num_keypoints': 98, 'head_mode': 'heatmap',   'desc': 'WFLW 98点 (heatmap)'},
        {'num_keypoints': 98, 'head_mode': 'regression', 'desc': 'WFLW 98点 (regression)'},
        {'num_keypoints': 5,  'head_mode': 'heatmap',   'desc': '5点 (heatmap)'},
    ]

    print(f"{'='*70}")
    print(f"{'Config':<30} {'Params':>8} {'Size(MB)':>10} {'Output':>20}")
    print(f"{'='*70}")

    for cfg in configs:
        model = MobileNetV3Keypoint(
            num_keypoints=cfg['num_keypoints'],
            head_mode=cfg['head_mode'],
        )
        info = model.get_info()

        x = torch.randn(2, 3, 112, 112)
        coords = model(x)

        assert coords.shape == (2, cfg['num_keypoints'], 2)
        assert coords.min() >= 0 and coords.max() <= 1

        name = cfg['desc']
        print(f"{name:<30} {info['total_params_M']:>7.2f}M {info['model_size_MB']:>9.2f} {str(list(coords.shape)):>20}")

    print(f"{'='*70}")
    print("All tests passed!")

"""
MobileNetV3-Large 人脸关键点检测训练脚本 (WFLW 数据集)

训练 MobileNetV3-Large + KeypointHead, 使用 WFLW 数据集。
支持 98点/5点 关键点检测, heatmap / regression 两种 head。

════════════════════════════════════════════════════════════════════════
WFLW 数据集目录结构
════════════════════════════════════════════════════════════════════════

数据集下载:
  WFLW: https://wywu.github.io/projects/LAB/LAB.html

放置位置 (默认):
  /home/wangshuo/download/WFLW/
      WFLW_images/                          ← 图片目录
          0--Parade/
              0_Parade_xxx.jpg
          1--Handshaking/
              ...
      WFLW_annotations/
          list_98pt_rect_attr_train_test/    ← 标注目录
              list_98pt_rect_attr_train.txt  ← 训练集标注
              list_98pt_rect_attr_test.txt   ← 测试集标注

标注格式 (每行):
  x1 y1 x2 y2 ... x98 y98 x1_bbx y1_bbx x2_bbx y2_bbx attr1..attr6 image_path
  共 207 列:
    1-196:  98个关键点坐标 (x1,y1,...,x98,y98)
    197-200: bbox (x1,y1,x2,y2)
    201-206: 6个属性 (pose,expression,illumination,makeup,occlusion,blur)
    207:    图片路径 (如 51--Dresses/51_Dresses_wearingdress_51_377.jpg)

图片要求:
  - 格式: jpg
  - 包含人脸 bbox 区域, 标注了 98 个关键点
  - 训练时自动裁剪+对齐到 112x112

模型保存规则:
  work_dirs/keypoint_{num_kpts}pt_{head_mode}/
      epoch_10.pth           ← 每10个epoch保存
      epoch_20.pth
      ...
      best_model.pth         ← NME 最低的模型
      train.log

════════════════════════════════════════════════════════════════════════

用法:
    # WFLW 98点 heatmap 模式 (推荐, 精度高)
    python tools/train_keypoint.py \
        --wflw_root /home/wangshuo/download/WFLW \
        --num_keypoints 98 \
        --head_mode heatmap \
        --pretrained_backbone

    # WFLW 98点 regression 模式 (部署友好)
    python tools/train_keypoint.py \
        --wflw_root /home/wangshuo/download/WFLW \
        --num_keypoints 98 \
        --head_mode regression \
        --pretrained_backbone

    # 5点关键点 (适配 SCRFD 检测后对齐)
    python tools/train_keypoint.py \
        --wflw_root /home/wangshuo/download/WFLW \
        --num_keypoints 5 \
        --head_mode heatmap \
        --pretrained_backbone

    # 两阶段训练
    python tools/train_keypoint.py \
        --wflw_root /home/wangshuo/download/WFLW \
        --pretrained_backbone --two_stage \
        --cpu_percent 80
"""

import os
import sys
import argparse
import logging
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.mobilenetv3_keypoint import build_mobilenetv3_keypoint


# ─── CPU 限制 ─────────────────────────────────────────────────────────────────

def limit_cpu_usage(cpu_percent: int = 80):
    """限制 CPU 使用率, 返回建议的 num_workers"""
    total_cpus = os.cpu_count() or 4
    allowed_cpus = max(1, int(total_cpus * cpu_percent / 100))
    num_workers = max(1, allowed_cpus - 2)

    if hasattr(os, 'sched_setaffinity'):
        try:
            cpu_set = list(range(allowed_cpus))
            os.sched_setaffinity(0, cpu_set)
            print(f"[CPU] Limited to {allowed_cpus}/{total_cpus} cores (affinity: {cpu_set})")
        except (OSError, PermissionError) as e:
            print(f"[CPU] Failed to set affinity: {e}, using num_workers control only")

    print(f"[CPU] num_workers={num_workers} (total_cpus={total_cpus}, limit={cpu_percent}%)")
    return num_workers


# ─── 对齐工具 ─────────────────────────────────────────────────────────────────

# ArcFace 5点对齐模板 (112x112)
ARCFACE_SRC = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def landmarks_98_to_5(lm98: np.ndarray) -> np.ndarray:
    """WFLW 98点 → 5点 (左眼, 右眼, 鼻尖, 左嘴角, 右嘴角)"""
    left_eye = lm98[49:59].mean(axis=0)
    right_eye = lm98[59:69].mean(axis=0)
    nose = lm98[75]
    left_mouth = lm98[79]
    right_mouth = lm98[87]
    return np.array([left_eye, right_eye, nose, left_mouth, right_mouth], dtype=np.float32)


def estimate_5pt_from_bbox(x1, y1, x2, y2):
    """从 bbox 估计 5点"""
    w, h = x2 - x1, y2 - y1
    return np.array([
        [x1 + w * 0.30, y1 + h * 0.38],
        [x1 + w * 0.70, y1 + h * 0.38],
        [x1 + w * 0.50, y1 + h * 0.58],
        [x1 + w * 0.35, y1 + h * 0.78],
        [x1 + w * 0.65, y1 + h * 0.78],
    ], dtype=np.float32)


def get_align_transform(lm5: np.ndarray, output_size: int = 112):
    """计算仿射对齐变换矩阵"""
    dst = ARCFACE_SRC * (output_size / 112.0)
    tform = cv2.estimateAffinePartial2D(lm5, dst, method=cv2.LMEDS)[0]
    return tform


def transform_points(pts: np.ndarray, tform: np.ndarray) -> np.ndarray:
    """对关键点应用仿射变换"""
    pts_h = np.hstack([pts, np.ones((len(pts), 1))])
    pts_t = pts_h @ tform.T
    return pts_t[:, :2]


# ─── 数据集 ───────────────────────────────────────────────────────────────────

class WFLWDataset(Dataset):
    """
    WFLW 人脸关键点数据集

    自动完成:
    1. 读取 WFLW 标注
    2. 用 5点仿射对齐裁剪人脸
    3. 变换关键点坐标到对齐后空间
    4. 归一化坐标到 [0, 1]
    """

    def __init__(
        self,
        wflw_root: str,
        split: str = 'train',
        input_size: int = 112,
        num_keypoints: int = 98,
        is_train: bool = True,
        min_face_size: int = 30,
    ):
        self.wflw_root = wflw_root
        self.input_size = input_size
        self.num_keypoints = num_keypoints
        self.is_train = is_train
        self.min_face_size = min_face_size
        self.samples = []

        self._load_annotations(split)
        print(f"[WFLW] Loaded {len(self.samples)} samples from {split}")

    def _load_annotations(self, split: str):
        list_file = os.path.join(
            self.wflw_root, 'WFLW_annotations',
            'list_98pt_rect_attr_train_test',
            f'list_98pt_rect_attr_{split}.txt'
        )
        if not os.path.exists(list_file):
            raise FileNotFoundError(f"WFLW annotation not found: {list_file}")

        img_root = os.path.join(self.wflw_root, 'WFLW_images')

        with open(list_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 207:
                    continue

                # 98 个关键点
                lm98 = np.array([float(x) for x in parts[:196]], dtype=np.float32).reshape(98, 2)

                # bbox
                x1, y1, x2, y2 = [int(float(x)) for x in parts[196:200]]
                if x2 - x1 < self.min_face_size or y2 - y1 < self.min_face_size:
                    continue

                # 属性
                attrs = [int(x) for x in parts[200:206]]

                # 图片路径
                img_rel = parts[206]
                img_path = os.path.join(img_root, img_rel)
                if not os.path.exists(img_path):
                    continue

                self.samples.append({
                    'img_path': img_path,
                    'lm98': lm98,
                    'bbox': [x1, y1, x2, y2],
                    'attrs': attrs,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img = cv2.imread(sample['img_path'])
        if img is None:
            return self.__getitem__(np.random.randint(0, len(self)))

        lm98 = sample['lm98'].copy()
        lm5 = landmarks_98_to_5(lm98)

        # 仿射对齐
        tform = get_align_transform(lm5, self.input_size)
        aligned = cv2.warpAffine(img, tform, (self.input_size, self.input_size), borderValue=0.0)

        # 变换关键点
        lm98_aligned = transform_points(lm98, tform)
        # 归一化到 [0, 1]
        lm98_norm = lm98_aligned / self.input_size

        # 选择关键点数量
        if self.num_keypoints == 98:
            coords = lm98_norm
        elif self.num_keypoints == 5:
            lm5_aligned = transform_points(lm5, tform)
            coords = lm5_aligned / self.input_size
        else:
            raise ValueError(f"Unsupported num_keypoints: {self.num_keypoints}")

        # 数据增强
        if self.is_train:
            aligned, coords = self._augment(aligned, coords)

        # 裁剪超出边界的坐标
        coords = np.clip(coords, 0.0, 1.0)

        # 归一化图像
        img_out = aligned[:, :, ::-1].astype(np.float32)
        img_out = (img_out - 127.5) / 128.0
        img_out = img_out.transpose(2, 0, 1)

        return torch.from_numpy(img_out), torch.from_numpy(coords.astype(np.float32))

    def _augment(self, img: np.ndarray, coords: np.ndarray):
        """数据增强: 水平翻转 + 缩放 + 旋转 + 亮度/对比度"""
        h, w = img.shape[:2]

        # 随机缩放 (0.9~1.1)
        if np.random.random() > 0.5:
            scale = np.random.uniform(0.9, 1.1)
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))
            coords = coords * np.array([new_w / w, new_h / h], dtype=np.float32)
            # 裁剪回原尺寸 (中心裁剪)
            if new_h > h and new_w > w:
                start_y = (new_h - h) // 2
                start_x = (new_w - w) // 2
                img = img[start_y:start_y+h, start_x:start_x+w]
                coords[:, 0] -= start_x / w
                coords[:, 1] -= start_y / h
            elif new_h < h or new_w < w:
                img = cv2.resize(img, (w, h))
                coords = coords * np.array([w / new_w, h / new_h], dtype=np.float32)

        # 随机旋转 (±15°)
        if np.random.random() > 0.5:
            angle = np.random.uniform(-15, 15)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            cos_val, sin_val = np.abs(M[0, 0]), np.abs(M[0, 1])
            new_w_rot = int((h * sin_val) + (w * cos_val))
            new_h_rot = int((h * cos_val) + (w * sin_val))
            M[0, 2] += (new_w_rot - w) / 2
            M[1, 2] += (new_h_rot - h) / 2
            img = cv2.warpAffine(img, M, (w, h), borderValue=0.0)
            # 变换关键点
            coords_h = np.hstack([coords * np.array([w, h], dtype=np.float32), np.ones((len(coords), 1))])
            coords_rot = coords_h @ M.T
            coords = coords_rot / np.array([w, h], dtype=np.float32)

        # 水平翻转
        if np.random.random() > 0.5:
            img = img[:, ::-1, :].copy()
            coords = coords.copy()
            coords[:, 0] = 1.0 - coords[:, 0]
            # 交换左右对称点 (98点模式下)
            if self.num_keypoints == 98:
                # WFLW 98点索引: 0-based
                # 面部轮廓: 左1-16 ↔ 右17-33 (对称映射)
                # 简化处理: 交换主要对称区域
                # 左眉(34-41, idx 33:41) ↔ 右眉(42-49, idx 41:49)
                coords[33:41], coords[41:49] = coords[41:49].copy(), coords[33:41].copy()
                # 左眼(50-59, idx 49:59) ↔ 右眼(60-69, idx 59:69)
                coords[49:59], coords[59:69] = coords[59:69].copy(), coords[49:59].copy()
                # 面部轮廓左(1-16) ↔ 右(17-33): 逐对交换
                # idx 0:16 ↔ idx 16:32 (反转后交换)
                left_contour = coords[0:16].copy()
                right_contour = coords[16:32].copy()
                coords[0:16] = right_contour[::-1]
                coords[16:32] = left_contour[::-1]
                # 上唇左(80-83, idx 79:83) ↔ 上唇右(84-87, idx 83:87)
                coords[79:83], coords[83:87] = coords[83:87].copy(), coords[79:83].copy()
                # 下唇左(88-91, idx 87:91) ↔ 下唇右(92-95, idx 91:95)
                coords[87:91], coords[91:95] = coords[91:95].copy(), coords[87:91].copy()

        # 亮度/对比度
        if np.random.random() > 0.5:
            alpha = np.random.uniform(0.7, 1.3)
            beta = np.random.uniform(-15, 15)
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)

        # 高斯噪声
        if np.random.random() > 0.8:
            noise = np.random.normal(0, np.random.uniform(1, 5), img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        return img, coords


# ─── Loss ─────────────────────────────────────────────────────────────────────

class WingLoss(nn.Module):
    """
    Wing Loss for Robust Facial Landmark Localisation
    对关键点检测效果优于 L1/L2, 对小误差更敏感
    """

    def __init__(self, omega: float = 10.0, epsilon: float = 2.0):
        super().__init__()
        self.omega = omega
        self.epsilon = epsilon
        self.C = self.omega - self.omega * np.log(1 + self.omega / self.epsilon)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, K, 2)
            target: (B, K, 2)
        """
        diff = torch.abs(pred - target)
        # 归一化坐标, 乘以输入尺寸换算成像素误差
        diff = diff * 112.0

        loss = torch.where(
            diff < self.omega,
            self.omega * torch.log(1 + diff / self.epsilon),
            diff - self.C
        )
        return loss.mean()


class HeatmapMSELoss(nn.Module):
    """
    Heatmap MSE Loss: 对 heatmap 直接施加高斯监督
    这是 heatmap-based 关键点检测的关键损失, 直接指导模型学习空间响应分布,
    比仅通过 soft-argmax 反向传播的 WingLoss 提供更强的梯度信号。
    """

    def __init__(self, heatmap_size: int = 64, sigma: float = 2.0):
        super().__init__()
        self.heatmap_size = heatmap_size
        self.sigma = sigma

    def forward(self, pred_heatmap: torch.Tensor, target_coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_heatmap: (B, K, H, W) 模型预测的 heatmap
            target_coords: (B, K, 2) 归一化坐标 [0, 1]
        Returns:
            MSE loss between pred_heatmap and Gaussian target heatmap
        """
        target_hm = self._generate_gaussian_heatmap(target_coords, pred_heatmap.shape)
        loss = F.mse_loss(pred_heatmap, target_hm)
        return loss

    def _generate_gaussian_heatmap(self, coords: torch.Tensor, shape: tuple) -> torch.Tensor:
        """
        从归一化坐标生成 Gaussian heatmap
        Args:
            coords: (B, K, 2) 归一化坐标 [0, 1]
            shape: (B, K, H, W)
        Returns:
            (B, K, H, W) Gaussian heatmap
        """
        B, K, H, W = shape
        device = coords.device
        dtype = coords.dtype

        # 坐标转到 heatmap 像素空间
        x = coords[:, :, 0] * (W - 1)  # (B, K)
        y = coords[:, :, 1] * (H - 1)  # (B, K)

        # 构建 meshgrid
        xx = torch.arange(W, device=device, dtype=dtype).view(1, 1, 1, W)
        yy = torch.arange(H, device=device, dtype=dtype).view(1, 1, H, 1)

        x = x.view(B, K, 1, 1)
        y = y.view(B, K, 1, 1)

        # 2D Gaussian
        heatmap = torch.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * self.sigma ** 2))
        return heatmap


class NMELoss(nn.Module):
    """Normalized Mean Error (NME), 标准评估指标"""

    def __init__(self, normalize_by: str = 'inter_ocular'):
        super().__init__()
        self.normalize_by = normalize_by

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, K, 2) 归一化坐标 [0,1]
            target: (B, K, 2) 归一化坐标 [0,1]
        """
        # 像素误差
        diff = (pred - target) * 112.0  # (B, K, 2)
        dist = torch.sqrt((diff ** 2).sum(dim=2))  # (B, K)

        if self.normalize_by == 'inter_ocular':
            # 双眼间距归一化 (WFLW 98点: 左眼中心=mean(50-59), 右眼中心=mean(60-69))
            # pred 和 target 都是 (B, 98, 2)
            left_eye = target[:, 49:59, :].mean(dim=1)   # (B, 2)
            right_eye = target[:, 59:69, :].mean(dim=1)  # (B, 2)
            inter_ocular = torch.sqrt(((left_eye - right_eye) ** 2).sum(dim=1)) * 112.0  # (B,)
            inter_ocular = inter_ocular.clamp(min=1.0)
            nme = dist.mean(dim=1) / inter_ocular  # (B,)
        else:
            nme = dist.mean(dim=1) / 112.0

        return nme.mean()


# ─── 训练器 ───────────────────────────────────────────────────────────────────

class KeypointTrainer:
    """MobileNetV3-Large 关键点检测训练器"""

    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.best_nme = float('inf')

        # CPU 限制
        auto_workers = limit_cpu_usage(args.cpu_percent)
        if args.num_workers <= 0:
            args.num_workers = auto_workers

        self._setup_logging()

        # 数据集
        self.train_loader = self._build_dataloader('train')
        self.val_loader = self._build_dataloader('test')

        # 模型
        self.model = build_mobilenetv3_keypoint(
            num_keypoints=args.num_keypoints,
            input_size=args.input_size,
            width_mult=args.width_mult,
            head_mode=args.head_mode,
            pretrained=args.pretrained_backbone,
            freeze_backbone=args.freeze_backbone,
        ).to(self.device)

        info = self.model.get_info()
        self.logger.info(f"Model: MobileNetV3-Large-{args.width_mult}x-{args.num_keypoints}pt-{args.head_mode}")
        self.logger.info(f"Total params: {info['total_params_M']:.2f}M")
        self.logger.info(f"Model size: {info['model_size_MB']:.2f}MB (FP32)")
        self.logger.info(f"Device: {self.device}")

        # Loss
        self.train_loss = WingLoss(omega=10.0, epsilon=2.0)
        self.nme_loss = NMELoss(normalize_by='inter_ocular')
        self.heatmap_loss = HeatmapMSELoss(heatmap_size=64, sigma=2.0) if args.head_mode == 'heatmap' else None
        self.hm_loss_weight = args.hm_loss_weight

        # Optimizer
        self.optimizer = self._build_optimizer()
        if args.lr_schedule == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
            )
        else:
            self.scheduler = optim.lr_scheduler.MultiStepLR(
                self.optimizer, milestones=args.lr_steps, gamma=0.1
            )
        self.scaler = GradScaler() if args.fp16 else None

        # 从checkpoint恢复
        self.start_epoch = 0
        if args.resume:
            self._load_checkpoint(args.resume)

    def _setup_logging(self):
        os.makedirs(self.args.work_dir, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s %(levelname)s %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(os.path.join(self.args.work_dir, 'train.log')),
            ]
        )
        self.logger = logging.getLogger(__name__)

    def _build_optimizer(self):
        param_groups = [
            {'params': self.model.backbone.parameters(), 'lr': self.args.lr * 0.1},
            {'params': self.model.head.parameters(), 'lr': self.args.lr},
        ]
        return optim.SGD(
            param_groups,
            momentum=self.args.momentum,
            weight_decay=self.args.weight_decay,
        )

    def _build_dataloader(self, split: str):
        is_train = (split == 'train')
        dataset = WFLWDataset(
            wflw_root=self.args.wflw_root,
            split=split,
            input_size=self.args.input_size,
            num_keypoints=self.args.num_keypoints,
            is_train=is_train,
        )
        return DataLoader(
            dataset,
            batch_size=self.args.batch_size if is_train else self.args.batch_size * 2,
            shuffle=is_train,
            num_workers=self.args.num_workers,
            pin_memory=True,
            drop_last=is_train,
        )

    def _load_checkpoint(self, path: str):
        """从checkpoint恢复训练状态"""
        if not os.path.isfile(path):
            # 尝试从work_dir中查找
            full_path = os.path.join(self.args.work_dir, path) if self.args.work_dir else path
            if not os.path.isfile(full_path):
                raise FileNotFoundError(f"Checkpoint not found: {path}")
            path = full_path

        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.start_epoch = ckpt.get('epoch', 0) + 1  # 从下一个epoch继续
        self.best_nme = ckpt.get('best_nme', float('inf'))

        # 恢复scheduler到对应epoch
        for _ in range(self.start_epoch):
            self.scheduler.step()

        self.logger.info(f"Resumed from {path} (epoch {self.start_epoch}, best_nme={self.best_nme:.4f})")

    def train(self):
        self.logger.info(f"Starting training for {self.args.epochs} epochs")
        self.logger.info(f"Training samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"Val samples: {len(self.val_loader.dataset)}")

        for epoch in range(self.start_epoch, self.args.epochs):
            # 两阶段训练: 冻结 → 解冻
            if self.args.two_stage and epoch == self.args.warmup_epochs:
                self.model._unfreeze_backbone()
                self.optimizer = self._build_optimizer()
                if self.args.lr_schedule == 'cosine':
                    remaining = self.args.epochs - epoch
                    self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                        self.optimizer, T_max=remaining, eta_min=self.args.lr * 0.01
                    )
                else:
                    self.scheduler = optim.lr_scheduler.MultiStepLR(
                        self.optimizer, milestones=self.args.lr_steps, gamma=0.1
                    )
                self.logger.info(f"Unfreezing backbone at epoch {epoch}")

            train_loss, train_nme = self._train_epoch(epoch)
            self.scheduler.step()

            self.logger.info(
                f"Epoch [{epoch+1}/{self.args.epochs}] "
                f"Train Loss: {train_loss:.4f} NME: {train_nme:.4f} "
                f"LR: {self.scheduler.get_last_lr()[0]:.6f}"
            )

            # 验证
            if (epoch + 1) % self.args.val_interval == 0:
                val_nme = self._validate()
                if val_nme < self.best_nme:
                    self.best_nme = val_nme
                    self._save_checkpoint(epoch, is_best=True)
                    self.logger.info(f"New best NME: {val_nme:.4f}")

            # 定期保存
            if (epoch + 1) % self.args.save_interval == 0:
                self._save_checkpoint(epoch)

        self.logger.info(f"Training complete! Best NME: {self.best_nme:.4f}")

    def _train_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        total_nme = 0.0
        total_hm_loss = 0.0
        count = 0

        for batch_idx, (images, coords) in enumerate(self.train_loader):
            images = images.to(self.device)
            coords = coords.to(self.device)
            self.optimizer.zero_grad()

            if self.scaler is not None:
                with autocast():
                    if self.heatmap_loss is not None:
                        pred, heatmap = self.model.forward_train(images)
                        wing_loss = self.train_loss(pred, coords)
                        hm_loss = self.heatmap_loss(heatmap, coords)
                        loss = wing_loss + self.hm_loss_weight * hm_loss
                    else:
                        pred = self.model(images)
                        loss = self.train_loss(pred, coords)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.heatmap_loss is not None:
                    pred, heatmap = self.model.forward_train(images)
                    wing_loss = self.train_loss(pred, coords)
                    hm_loss = self.heatmap_loss(heatmap, coords)
                    loss = wing_loss + self.hm_loss_weight * hm_loss
                else:
                    pred = self.model(images)
                    loss = self.train_loss(pred, coords)
                loss.backward()
                self.optimizer.step()

            with torch.no_grad():
                nme = self.nme_loss(pred, coords)

            total_loss += loss.item()
            total_nme += nme.item()
            if self.heatmap_loss is not None:
                total_hm_loss += hm_loss.item()
            count += 1

            if (batch_idx + 1) % self.args.log_interval == 0:
                avg_loss = total_loss / count
                avg_nme = total_nme / count
                msg = (
                    f"Epoch [{epoch+1}] Batch [{batch_idx+1}/{len(self.train_loader)}] "
                    f"Loss: {avg_loss:.4f} NME: {avg_nme:.4f}"
                )
                if self.heatmap_loss is not None:
                    msg += f" HM_Loss: {total_hm_loss / count:.4f}"
                self.logger.info(msg)

        return total_loss / count, total_nme / count

    @torch.no_grad()
    def _validate(self):
        self.model.eval()
        total_nme = 0.0
        count = 0

        for images, coords in self.val_loader:
            images = images.to(self.device)
            coords = coords.to(self.device)
            pred = self.model(images)
            nme = self.nme_loss(pred, coords)
            total_nme += nme.item()
            count += 1

        avg_nme = total_nme / count
        self.logger.info(f"Validation NME: {avg_nme:.4f}")
        self.model.train()
        return avg_nme

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        state = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'best_nme': self.best_nme,
            'optimizer': self.optimizer.state_dict(),
            'num_keypoints': self.args.num_keypoints,
            'head_mode': self.args.head_mode,
            'width_mult': self.args.width_mult,
            'input_size': self.args.input_size,
        }

        if is_best:
            path = os.path.join(self.args.work_dir, 'best_model.pth')
        else:
            path = os.path.join(self.args.work_dir, f'epoch_{epoch + 1}.pth')

        torch.save(state, path)
        self.logger.info(f"Checkpoint saved to {path}")


# ─── 参数解析 ─────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='MobileNetV3-Large Keypoint Training (WFLW)')

    # 数据
    parser.add_argument('--wflw_root', type=str, default='/home/wangshuo/download/WFLW',
                        help='WFLW 数据集根目录')

    # 模型
    parser.add_argument('--num_keypoints', type=int, default=98,
                        choices=[5, 98],
                        help='关键点数量')
    parser.add_argument('--head_mode', type=str, default='heatmap',
                        choices=['heatmap', 'regression'],
                        help='检测头模式: heatmap (高精度) / regression (部署友好)')
    parser.add_argument('--input_size', type=int, default=112,
                        help='输入图像尺寸')
    parser.add_argument('--width_mult', type=float, default=1.0,
                        help='宽度乘子 (0.5/0.75/1.0)')
    parser.add_argument('--pretrained_backbone', action='store_true',
                        help='使用 ImageNet 预训练权重')
    parser.add_argument('--freeze_backbone', action='store_true',
                        help='冻结 backbone 参数')

    # 训练
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批大小')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='初始学习率')
    parser.add_argument('--lr_schedule', type=str, default='cosine',
                        choices=['cosine', 'multistep'],
                        help='学习率调度: cosine (平滑衰减) / multistep (阶梯衰减)')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD 动量')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='权重衰减')
    parser.add_argument('--lr_steps', type=int, nargs='+', default=[30, 40],
                        help='学习率衰减 epoch (仅 multistep 模式)')
    parser.add_argument('--fp16', action='store_true',
                        help='使用混合精度训练')
    parser.add_argument('--hm_loss_weight', type=float, default=1.0,
                        help='Heatmap MSE Loss 权重 (0=不使用, 推荐1.0~5.0)')

    # 两阶段训练
    parser.add_argument('--two_stage', action='store_true',
                        help='启用两阶段训练 (先冻结backbone, 再全量微调)')
    parser.add_argument('--warmup_epochs', type=int, default=10,
                        help='两阶段训练中第一阶段 epoch 数')

    # 其他
    parser.add_argument('--work_dir', type=str, default=None,
                        help='工作目录')
    parser.add_argument('--resume', type=str, default=None,
                        help='从checkpoint恢复训练 (如 best_model.pth 或 epoch_20.pth)')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='数据加载线程数 (0=根据cpu_percent自动计算)')
    parser.add_argument('--cpu_percent', type=int, default=80,
                        help='CPU使用率上限%% (默认80)')
    parser.add_argument('--log_interval', type=int, default=50,
                        help='日志打印间隔')
    parser.add_argument('--val_interval', type=int, default=1,
                        help='验证间隔')
    parser.add_argument('--save_interval', type=int, default=5,
                        help='模型保存间隔 (epoch数, 默认10)')

    args = parser.parse_args()
    if args.work_dir is None:
        args.work_dir = f"work_dirs/keypoint_{args.num_keypoints}pt_{args.head_mode}"
    return args


if __name__ == '__main__':
    args = parse_args()
    trainer = KeypointTrainer(args)
    trainer.train()

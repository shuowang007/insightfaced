"""
MobileNetV3-Large + ArcFace 人脸特征提取训练脚本

支持:
- 从已有数据集 (如 MS1M / LFW) 训练
- 从自定义数据集训练
- 两阶段训练: 先冻结backbone训练head, 再全量微调
- 训练日志 + 模型保存 + ONNX 导出

════════════════════════════════════════════════════════════════════════
数据集要求与目录结构
════════════════════════════════════════════════════════════════════════

推荐数据集:
  1. MS1M (MS-Celeb-1M):   ~10M 图像, ~100K 身份, 最常用的人脸识别训练集
  2. Glint360K:             ~17M 图像, ~360K 身份, 当前最大开源人脸数据集
  3. CASIA-WebFace:         ~0.5M 图像, ~10K 身份, 小规模入门数据集
  4. VGGFace2:              ~3.3M 图像, ~9K 身份, 质量较高
  5. LFW:                   仅用于测试/验证, 不用于训练

目录结构 (方式一: 按文件夹, 推荐):
    data_root/
        person_001/          ← 每个子文件夹 = 一个身份
            img001.jpg       ← 该身份的人脸图片
            img002.jpg
            ...
        person_002/
            img001.jpg
            img002.jpg
            ...
        ...

    图片要求:
    - 格式: jpg / jpeg / png / bmp
    - 内容: 已经对齐裁剪好的人脸 (112x112), 未对齐的需要先用 SCRFD 检测+对齐
    - 数量: 每个身份建议 ≥ 15 张, 越多越好
    - num_classes = 身份文件夹数量 (程序自动从目录计算, 也可手动指定)

目录结构 (方式二: 标注文件):
    data_root/
        train.txt            ← 每行: "图片路径 标签编号"
        val.txt              ← 验证集 (可选)
        images/              ← 图片存放目录
            ...

    train.txt 示例:
        images/person_001/001.jpg 0
        images/person_001/002.jpg 0
        images/person_002/001.jpg 1
        ...

模型保存规则:
    work_dirs/mobilenetv3_{width_mult}x_{emb}d/
        epoch_10.pth          ← 每10个epoch保存一个检查点
        epoch_20.pth
        ...
        best_model.pth        ← 验证精度最高的模型
        train.log             ← 训练日志

════════════════════════════════════════════════════════════════════════

用法:
    # 标准训练 (推荐, 适配QCS6125)
    python tools/train_arcface.py \
        --data_root /path/to/face_dataset \
        --num_classes 10000 \
        --embedding_size 512 \
        --pretrained_backbone

    # 均衡配置 (推荐部署QCS6125)
    python tools/train_arcface.py \
        --data_root /path/to/face_dataset \
        --num_classes 10000 \
        --embedding_size 256 \
        --width_mult 0.75 \
        --pretrained_backbone

    # 两阶段训练 (推荐)
    python tools/train_arcface.py \
        --data_root /path/to/face_dataset \
        --num_classes 10000 \
        --two_stage \
        --warmup_epochs 5 \
        --pretrained_backbone

    # 使用标注文件训练
    python tools/train_arcface.py \
        --data_root /path/to/data \
        --train_list train.txt \
        --val_list val.txt \
        --num_classes 85742

    # 使用 MS1M 数据集 (典型配置)
    python tools/train_arcface.py \
        --data_root /path/to/ms1m \
        --num_classes 85742 \
        --embedding_size 512 \
        --pretrained_backbone \
        --two_stage \
        --warmup_epochs 5 \
        --epochs 25 \
        --batch_size 256 \
        --fp16

    # 使用 WIDERFace 预处理数据 (流程验证, 非真正人脸识别训练)
    # 先运行: python tools/prepare_widerface_data.py
    python tools/train_arcface.py \
        --data_root data/widerface_aligned \
        --train_list train.txt \
        --val_list val.txt \
        --pretrained_backbone --two_stage --fp16 \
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
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.mobilenetv3_arcface import build_mobilenetv3_arcface


def limit_cpu_usage(cpu_percent: int = 80):
    """
    限制 CPU 使用率

    方法:
    1. 计算 cpu_count * cpu_percent / 100 个核心
    2. 通过 os.sched_setaffinity 绑定到指定核心 (Linux)
    3. 返回合适的 num_workers 数
    """
    total_cpus = os.cpu_count() or 4
    allowed_cpus = max(1, int(total_cpus * cpu_percent / 100))
    num_workers = max(1, allowed_cpus - 2)  # 留2核给主进程和系统

    # Linux: 设置 CPU 亲和性
    if hasattr(os, 'sched_setaffinity'):
        try:
            cpu_set = list(range(allowed_cpus))
            os.sched_setaffinity(0, cpu_set)
            print(f"[CPU] Limited to {allowed_cpus}/{total_cpus} cores (affinity: {cpu_set})")
        except (OSError, PermissionError) as e:
            print(f"[CPU] Failed to set affinity: {e}, using num_workers control only")

    print(f"[CPU] num_workers={num_workers} (total_cpus={total_cpus}, limit={cpu_percent}%)")
    return num_workers


# ─── 数据集 ───────────────────────────────────────────────────────────────────

class FaceDataset(Dataset):
    """
    人脸数据集

    目录结构:
        data_root/
            person_001/
                img1.jpg
                img2.jpg
                ...
            person_002/
                img1.jpg
                ...

    或使用标注文件:
        train.txt 格式:  image_path label
    """

    def __init__(self, data_root: str, train_list: str = None, input_size: int = 112,
                 is_train: bool = True):
        self.data_root = data_root
        self.input_size = input_size
        self.is_train = is_train
        self.samples = []
        self.label_map = {}

        if train_list and os.path.exists(train_list):
            self._load_from_list(train_list)
        else:
            self._load_from_folder()

        self.num_identities = len(self.label_map)
        print(f"Loaded {len(self.samples)} samples, {self.num_identities} identities")

    def _load_from_folder(self):
        label_idx = 0
        for person_name in sorted(os.listdir(self.data_root)):
            person_dir = os.path.join(self.data_root, person_name)
            if not os.path.isdir(person_dir):
                continue
            self.label_map[label_idx] = person_name
            for img_name in os.listdir(person_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((os.path.join(person_dir, img_name), label_idx))
            label_idx += 1

    def _load_from_list(self, list_file: str):
        with open(list_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    img_path = parts[0]
                    label = int(parts[1])
                    if not os.path.isabs(img_path):
                        img_path = os.path.join(self.data_root, img_path)
                    self.samples.append((img_path, label))
                    if label not in self.label_map:
                        self.label_map[label] = f"id_{label}"

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(img_path)
        if img is None:
            return self.__getitem__(np.random.randint(0, len(self)))

        img = cv2.resize(img, (self.input_size, self.input_size))
        if self.is_train:
            img = self._augment(img)

        img = img[:, :, ::-1].astype(np.float32)
        img = (img - 127.5) / 128.0
        img = img.transpose(2, 0, 1)
        return torch.from_numpy(img), label

    def _augment(self, img):
        if np.random.random() > 0.5:
            img = img[:, ::-1, :].copy()
        if np.random.random() > 0.5:
            alpha = np.random.uniform(0.8, 1.2)
            beta = np.random.uniform(-10, 10)
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
        return img


# ─── 训练器 ───────────────────────────────────────────────────────────────────

class ArcFaceTrainer:
    """MobileNetV3-Large + ArcFace 训练器"""

    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.best_acc = 0.0

        # CPU 使用限制
        auto_workers = limit_cpu_usage(args.cpu_percent)
        if args.num_workers <= 0:
            args.num_workers = auto_workers

        self._setup_logging()

        # 构建数据集 (先构建, 获取自动身份数)
        self.train_loader = self._build_dataloader(is_train=True)
        self.val_loader = self._build_dataloader(is_train=False)

        # 自动推断 num_classes
        num_classes = args.num_classes
        if num_classes <= 0:
            num_classes = self.train_loader.dataset.num_identities
            self.logger.info(f"Auto-detected {num_classes} identities from dataset")

        # 构建模型
        self.model = build_mobilenetv3_arcface(
            embedding_size=args.embedding_size,
            num_classes=num_classes,
            input_size=args.input_size,
            width_mult=args.width_mult,
            pretrained=args.pretrained_backbone,
            freeze_backbone=args.freeze_backbone,
        ).to(self.device)

        info = self.model.get_info()
        self.logger.info(f"Model: MobileNetV3-Large-{args.width_mult}x-{args.embedding_size}d")
        self.logger.info(f"Total params: {info['total_params_M']:.2f}M")
        self.logger.info(f"Model size: {info['model_size_MB']:.2f}MB (FP32)")
        self.logger.info(f"Device: {self.device}")

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._build_optimizer()
        self.scheduler = optim.lr_scheduler.MultiStepLR(
            self.optimizer, milestones=args.lr_steps, gamma=0.1
        )
        self.scaler = GradScaler() if args.fp16 else None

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
            {'params': self.model.arcface.parameters(), 'lr': self.args.lr},
        ]
        return optim.SGD(
            param_groups,
            momentum=self.args.momentum,
            weight_decay=self.args.weight_decay,
        )

    def _build_dataloader(self, is_train: bool):
        if is_train:
            dataset = FaceDataset(
                data_root=self.args.data_root,
                train_list=self.args.train_list,
                input_size=self.args.input_size,
                is_train=True,
            )
            return DataLoader(
                dataset,
                batch_size=self.args.batch_size,
                shuffle=True,
                num_workers=self.args.num_workers,
                pin_memory=True,
                drop_last=True,
            )
        else:
            if self.args.val_list and os.path.exists(self.args.val_list):
                dataset = FaceDataset(
                    data_root=self.args.data_root,
                    train_list=self.args.val_list,
                    input_size=self.args.input_size,
                    is_train=False,
                )
                return DataLoader(
                    dataset,
                    batch_size=self.args.batch_size * 2,
                    shuffle=False,
                    num_workers=self.args.num_workers,
                    pin_memory=True,
                )
            return None

    def train(self):
        self.logger.info(f"Starting training for {self.args.epochs} epochs")
        self.logger.info(f"Training samples: {len(self.train_loader.dataset)}")

        for epoch in range(self.args.epochs):
            if self.args.two_stage and epoch == self.args.warmup_epochs:
                self.model._unfreeze_backbone()
                self.optimizer = self._build_optimizer()
                self.scheduler = optim.lr_scheduler.MultiStepLR(
                    self.optimizer, milestones=self.args.lr_steps, gamma=0.1
                )
                self.logger.info(f"Unfreezing backbone at epoch {epoch}")

            train_loss, train_acc = self._train_epoch(epoch)
            self.scheduler.step()

            self.logger.info(
                f"Epoch [{epoch}/{self.args.epochs}] "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} "
                f"LR: {self.scheduler.get_last_lr()[0]:.6f}"
            )

            if self.val_loader is not None and (epoch + 1) % self.args.val_interval == 0:
                val_acc = self._validate()
                if val_acc > self.best_acc:
                    self.best_acc = val_acc
                    self._save_checkpoint(epoch, is_best=True)
                    self.logger.info(f"New best accuracy: {val_acc:.4f}")

            if (epoch + 1) % self.args.save_interval == 0:
                self._save_checkpoint(epoch)

        # 导出 ONNX
        onnx_path = os.path.join(self.args.work_dir, 'mobilenetv3large_arcface.onnx')
        self.model.export_onnx(onnx_path)
        self.logger.info(f"Training complete! Best accuracy: {self.best_acc:.4f}")

    def _train_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(self.train_loader):
            images = images.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()

            if self.scaler is not None:
                with autocast():
                    logits, _ = self.model(images, labels)
                    loss = self.criterion(logits, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, _ = self.model(images, labels)
                loss = self.criterion(logits, labels)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

            if (batch_idx + 1) % self.args.log_interval == 0:
                acc = correct / total
                avg_loss = total_loss / (batch_idx + 1)
                self.logger.info(
                    f"Epoch [{epoch}] Batch [{batch_idx}/{len(self.train_loader)}] "
                    f"Loss: {avg_loss:.4f} Acc: {acc:.4f}"
                )

        return total_loss / len(self.train_loader), correct / total

    @torch.no_grad()
    def _validate(self):
        self.model.eval()
        correct = 0
        total = 0

        for images, labels in self.val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            logits, _ = self.model(images, labels)
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)

        acc = correct / total
        self.logger.info(f"Validation Accuracy: {acc:.4f}")
        self.model.train()
        return acc

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        state = {
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'best_acc': self.best_acc,
            'optimizer': self.optimizer.state_dict(),
            'embedding_size': self.args.embedding_size,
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
    parser = argparse.ArgumentParser(description='MobileNetV3-Large + ArcFace Training')

    # 数据
    parser.add_argument('--data_root', type=str, required=True,
                        help='数据集根目录')
    parser.add_argument('--train_list', type=str, default=None,
                        help='训练列表文件 (image_path label)')
    parser.add_argument('--val_list', type=str, default=None,
                        help='验证列表文件')
    parser.add_argument('--num_classes', type=int, default=0,
                        help='训练身份数量 (0=从数据集目录自动推断)')

    # 模型
    parser.add_argument('--embedding_size', type=int, default=512,
                        choices=[128, 256, 512],
                        help='特征向量维度')
    parser.add_argument('--input_size', type=int, default=112,
                        help='输入图像尺寸')
    parser.add_argument('--width_mult', type=float, default=1.0,
                        help='宽度乘子 (0.5/0.75/1.0)')
    parser.add_argument('--pretrained_backbone', action='store_true',
                        help='使用 ImageNet 预训练权重')
    parser.add_argument('--freeze_backbone', action='store_true',
                        help='冻结 backbone 参数')

    # 训练
    parser.add_argument('--epochs', type=int, default=25,
                        help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='批大小')
    parser.add_argument('--lr', type=float, default=0.1,
                        help='初始学习率')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='SGD 动量')
    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='权重衰减')
    parser.add_argument('--lr_steps', type=int, nargs='+', default=[10, 16, 22],
                        help='学习率衰减 epoch')
    parser.add_argument('--fp16', action='store_true',
                        help='使用混合精度训练')

    # 两阶段训练
    parser.add_argument('--two_stage', action='store_true',
                        help='启用两阶段训练')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='两阶段训练中第一阶段 epoch 数')

    # 其他
    parser.add_argument('--work_dir', type=str, default=None,
                        help='工作目录 (默认: work_dirs/mobilenetv3_<emb>)')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='数据加载线程数 (0=根据cpu_percent自动计算)')
    parser.add_argument('--cpu_percent', type=int, default=80,
                        help='CPU使用率上限%% (默认80, 自动计算num_workers和CPU亲和性)')
    parser.add_argument('--log_interval', type=int, default=50,
                        help='日志打印间隔')
    parser.add_argument('--val_interval', type=int, default=1,
                        help='验证间隔')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='模型保存间隔 (epoch数, 默认10)')

    args = parser.parse_args()
    if args.work_dir is None:
        args.work_dir = f"work_dirs/mobilenetv3_{args.width_mult}x_{args.embedding_size}d"
    return args


if __name__ == '__main__':
    args = parse_args()
    trainer = ArcFaceTrainer(args)
    trainer.train()

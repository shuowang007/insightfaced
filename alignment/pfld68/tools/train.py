"""基于 MobileNetV2 预训练的 PFLD-68 训练脚本。

核心改进（相比之前 PFLD）:
  1. ImageNet 预训练 MobileNetV2 backbone
  2. 冻结前 50% 层 + 分层学习率（backbone 小 lr, head 大 lr）
  3. 更强的数据增强（旋转/缩放/色调/噪声/随机擦除）
  4. weight_decay 从 1e-6 提升到 1e-4
  5. Early Stopping（patience=30）
  6. 支持 CPU 资源限制（max_cpus + max_cpu_percent）
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from models import MobileNetV2Landmark, count_parameters
from data import WFLWDataset, LandmarkTransform


# ---------------------------------------------------------------------------
# CPU 资源限制
# ---------------------------------------------------------------------------

class CPUThrottle:
    def __init__(self, target_percent=75.0, check_interval=2.0):
        self.target_ratio = target_percent / 100.0
        self.check_interval = check_interval
        self._last_wall = time.time()
        self._last_cpu = self._read_cpu_time()
        self._accumulated_sleep = 0.0

    @staticmethod
    def _read_cpu_time():
        usage = os.times()
        return usage[0] + usage[1]

    def maybe_throttle(self):
        now = time.time()
        elapsed_wall = now - self._last_wall
        if elapsed_wall < self.check_interval:
            return
        current_cpu = self._read_cpu_time()
        elapsed_cpu = current_cpu - self._last_cpu
        if elapsed_wall > 0 and elapsed_cpu > 0:
            cpu_ratio = elapsed_cpu / elapsed_wall
            if cpu_ratio > self.target_ratio:
                overshoot = (cpu_ratio - self.target_ratio) / self.target_ratio
                sleep_time = min(elapsed_wall * overshoot, 5.0)
                if sleep_time > 0.01:
                    time.sleep(sleep_time)
                    self._accumulated_sleep += sleep_time
        self._last_wall = time.time()
        self._last_cpu = self._read_cpu_time()


def limit_cpu_resources(max_cpus, max_cpu_percent):
    available = os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else set(range(os.cpu_count() or 1))
    allowed = sorted(available)[:max_cpus]
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, set(allowed))
        print(f'[CPU] sched_setaffinity -> {len(allowed)} cores')
    num_threads = max(1, int(len(allowed) * max_cpu_percent / 100.0))
    os.environ['OMP_NUM_THREADS'] = str(num_threads)
    os.environ['MKL_NUM_THREADS'] = str(num_threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(num_threads)
    os.environ['NUMEXPR_NUM_THREADS'] = str(num_threads)
    torch.set_num_threads(num_threads)
    print(f'[CPU] PyTorch / OMP / MKL threads -> {num_threads} '
          f'({len(allowed)} cores x {max_cpu_percent}% utilization)')
    max_workers = min(num_threads, max_cpus)
    throttle = CPUThrottle(target_percent=max_cpu_percent)
    return throttle, max_workers


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class WingLoss(nn.Module):
    def __init__(self, omega=10.0, epsilon=2.0):
        super().__init__()
        self.register_buffer('omega_t', torch.tensor(omega))
        self.register_buffer('epsilon_t', torch.tensor(epsilon))
        self.register_buffer('C_t', torch.tensor(omega - omega * math.log(1 + omega / epsilon)))

    def forward(self, pred, target):
        delta = (target - pred).abs()
        loss = torch.where(
            delta < self.omega_t,
            self.omega_t * torch.log(1 + delta / self.epsilon_t),
            delta - self.C_t
        )
        return loss.mean()


class AdaptiveWingLoss(nn.Module):
    """自适应 Wing Loss，对小误差更敏感。"""
    def __init__(self, omega=14.0, theta=0.5, epsilon=1.0, alpha=2.1):
        super().__init__()
        self.omega = omega
        self.theta = theta
        self.epsilon = epsilon
        self.alpha = alpha

    def forward(self, pred, target):
        delta = (target - pred).abs()
        loss = torch.where(
            delta < self.theta,
            self.omega * torch.log(1 + delta / self.epsilon) * (delta ** self.alpha),
            self.omega * (self.theta ** (self.alpha - 1)) * torch.log(1 + delta / self.epsilon) * delta
        )
        return loss.mean()


# ---------------------------------------------------------------------------
# Training Logger
# ---------------------------------------------------------------------------

class TrainingLogger:
    def __init__(self, log_dir):
        self.log_file = os.path.join(log_dir, 'training.log')
        self.history = []

    def log_epoch(self, epoch, total_epochs, train_loss, val_loss, lr, best_val_loss, epoch_time, frozen_pct=''):
        improvement = ''
        if val_loss < best_val_loss:
            improvement = ' *** NEW BEST ***'
        elif val_loss < best_val_loss * 1.02:
            improvement = ' (close to best)'

        overfit_ratio = val_loss / train_loss if train_loss > 0 else 0
        overfit_warn = ''
        if overfit_ratio > 1.5:
            overfit_warn = ' [OVERFITTING!]'

        msg = (
            f'Epoch [{epoch+1:3d}/{total_epochs}] | '
            f'Train Loss: {train_loss:.6f} | '
            f'Val Loss: {val_loss:.6f} | '
            f'Overfit Ratio: {overfit_ratio:.2f}{overfit_warn} | '
            f'LR: {lr:.6f} | '
            f'Best Val: {best_val_loss:.6f}{improvement} | '
            f'Time: {epoch_time:.1f}s{frozen_pct}'
        )
        print(msg)
        with open(self.log_file, 'a') as f:
            f.write(msg + '\n')

        self.history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'lr': lr,
            'best_val_loss': best_val_loss,
            'overfit_ratio': overfit_ratio,
            'time': epoch_time,
        })

    def log_summary(self):
        if not self.history:
            return
        best = min(self.history, key=lambda x: x['val_loss'])
        msg = (
            f'\n{"="*80}\n'
            f'Training Summary:\n'
            f'  Best Epoch: {best["epoch"]}\n'
            f'  Best Val Loss: {best["val_loss"]:.6f}\n'
            f'  Best Train Loss: {best["train_loss"]:.6f}\n'
            f'  Final Val Loss: {self.history[-1]["val_loss"]:.6f}\n'
            f'{"="*80}'
        )
        print(msg)
        with open(self.log_file, 'a') as f:
            f.write(msg + '\n')


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def train(args):
    # ---- CPU 限制 ----
    throttle, suggested_workers = limit_cpu_resources(args.max_cpus, args.max_cpu_percent)
    effective_workers = min(args.workers, suggested_workers)
    print(f'[CPU] DataLoader num_workers -> {effective_workers}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    os.makedirs(args.work_dir, exist_ok=True)
    logger = TrainingLogger(log_dir=args.work_dir)

    # ---- 数据 ----
    transform = LandmarkTransform(input_size=args.input_size) if args.augmentation else None
    train_dataset = WFLWDataset(
        img_dir=args.train_img_dir,
        annotation_file=args.train_annotation,
        input_size=args.input_size,
        num_landmarks=args.num_landmarks,
        transform=transform,
        is_train=True,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=effective_workers,
        pin_memory=(device.type == 'cuda'), drop_last=True,
    )

    val_dataset = WFLWDataset(
        img_dir=args.val_img_dir,
        annotation_file=args.val_annotation,
        input_size=args.input_size,
        num_landmarks=args.num_landmarks,
        is_train=False,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=effective_workers,
        pin_memory=(device.type == 'cuda'),
    )

    print(f'Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}')

    # ---- 模型 ----
    model = MobileNetV2Landmark(
        num_landmarks=args.num_landmarks,
        pretrained=True,
        freeze_ratio=args.freeze_ratio,
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = count_parameters(model)
    print(f'Model: MobileNetV2-Landmark-68')
    print(f'  Total params: {total_params:,} ({total_params/1e6:.2f}M)')
    print(f'  Trainable params: {trainable_params:,} ({trainable_params/1e6:.2f}M)')
    print(f'  Frozen params: {(total_params-trainable_params):,} ({(total_params-trainable_params)/1e6:.2f}M)')

    # ---- Loss ----
    if args.loss == 'wing':
        criterion = WingLoss(omega=10.0, epsilon=2.0)
    else:
        criterion = AdaptiveWingLoss(omega=14.0, theta=0.5, epsilon=1.0, alpha=2.1)

    # ---- Optimizer: 分层学习率 ----
    param_groups = model.get_param_groups(base_lr=args.lr, head_lr_mult=args.head_lr_mult)
    optimizer = optim.AdamW(param_groups, weight_decay=args.weight_decay)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # ---- 恢复训练 ----
    start_epoch = 0
    best_loss = float('inf')
    patience_counter = 0

    if args.resume:
        if os.path.isfile(args.resume):
            ckpt = torch.load(args.resume, map_location=device)
            model.load_state_dict(ckpt['state_dict'], strict=False)
            if 'epoch' in ckpt:
                start_epoch = ckpt['epoch'] + 1
            if 'best_loss' in ckpt:
                best_loss = ckpt['best_loss']
            print(f'Resumed from epoch {start_epoch}, best_loss={best_loss:.6f}')

    # ---- 渐进式解冻 ----
    # 训练 unfreeze_after 轮后，解冻所有层并降低 backbone lr
    unfreeze_after = args.unfreeze_after
    if unfreeze_after > 0 and args.freeze_ratio > 0:
        print(f'[Progressive Unfreeze] Will unfreeze backbone after epoch {unfreeze_after}')

    print(f'\n{"="*80}')
    print(f'Starting training: {args.epochs} epochs, batch_size={args.batch_size}')
    print(f'  Backbone LR: {args.lr}, Head LR: {args.lr * args.head_lr_mult}')
    print(f'  Weight decay: {args.weight_decay}')
    print(f'  Loss: {args.loss}')
    print(f'  Freeze ratio: {args.freeze_ratio}, Unfreeze after: {unfreeze_after}')
    print(f'  Early stopping patience: {args.patience}')
    print(f'{"="*80}\n')

    # ---- 训练循环 ----
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # 渐进式解冻
        if unfreeze_after > 0 and epoch == unfreeze_after:
            print(f'\n>>> Unfreezing all backbone layers at epoch {epoch+1} <<<')
            for param in model.parameters():
                param.requires_grad = True
            # 重新构建 optimizer，backbone 用更小的 lr
            param_groups = model.get_param_groups(base_lr=args.lr * 0.1, head_lr_mult=args.head_lr_mult)
            optimizer = optim.AdamW(param_groups, weight_decay=args.weight_decay)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - epoch, eta_min=args.lr * 0.01
            )
            trainable_params = count_parameters(model)
            print(f'  Trainable params after unfreeze: {trainable_params:,}')

        model.train()
        train_loss = 0.0
        train_count = 0

        for batch_idx, (imgs, targets) in enumerate(train_loader):
            imgs = imgs.to(device)
            targets = targets.to(device)

            pred = model(imgs)
            loss = criterion(pred, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            train_count += imgs.size(0)

            if (batch_idx + 1) % args.log_interval == 0:
                avg_loss = train_loss / train_count
                lr_backbone = optimizer.param_groups[0]['lr']
                lr_head = optimizer.param_groups[1]['lr'] if len(optimizer.param_groups) > 1 else lr_backbone
                print(f'  [{epoch+1}/{args.epochs}][{batch_idx+1}/{len(train_loader)}] '
                      f'loss={avg_loss:.6f} lr_bb={lr_backbone:.6f} lr_head={lr_head:.6f}')

            throttle.maybe_throttle()

        scheduler.step()
        avg_train_loss = train_loss / train_count

        # ---- 验证 ----
        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = imgs.to(device)
                targets = targets.to(device)
                pred = model(imgs)
                loss = criterion(pred, targets)
                val_loss += loss.item() * imgs.size(0)
                val_count += imgs.size(0)

        avg_val_loss = val_loss / val_count
        epoch_time = time.time() - epoch_start

        is_best = avg_val_loss < best_loss
        if is_best:
            best_loss = avg_val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        logger.log_epoch(epoch, args.epochs, avg_train_loss, avg_val_loss,
                         optimizer.param_groups[0]['lr'], best_loss, epoch_time)

        # 保存 checkpoint
        if (epoch + 1) % args.save_interval == 0 or is_best:
            state = {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'best_loss': best_loss,
                'optimizer': optimizer.state_dict(),
            }
            save_path = os.path.join(args.work_dir, f'epoch_{epoch+1}.pth')
            torch.save(state, save_path)

            if is_best:
                best_path = os.path.join(args.work_dir, 'best_model.pth')
                torch.save(state, best_path)
                print(f'  -> Best model saved (val_loss={avg_val_loss:.6f})')

        # Early stopping
        if args.patience > 0 and patience_counter >= args.patience:
            print(f'\n*** Early stopping at epoch {epoch+1} '
                  f'(no improvement for {args.patience} epochs) ***')
            break

    logger.log_summary()
    print(f'Training finished. Best val loss: {best_loss:.6f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MobileNetV2-Landmark-68 Training')
    # 数据
    parser.add_argument('--train-img-dir', default='data/WFLW/images')
    parser.add_argument('--train-annotation', default='data/WFLW/annotations_68/train.txt')
    parser.add_argument('--val-img-dir', default='data/WFLW/images')
    parser.add_argument('--val-annotation', default='data/WFLW/annotations_68/test.txt')
    parser.add_argument('--work-dir', default='work_dirs/mobilenetv2_68')
    parser.add_argument('--input-size', type=int, default=112)
    parser.add_argument('--num-landmarks', type=int, default=68)
    # 训练
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--loss', default='wing', choices=['wing', 'adaptive_wing'])
    # 模型策略
    parser.add_argument('--freeze-ratio', type=float, default=0.5,
                        help='freeze front N%% of backbone layers (0~1)')
    parser.add_argument('--head-lr-mult', type=float, default=5.0,
                        help='learning rate multiplier for regression head')
    parser.add_argument('--unfreeze-after', type=int, default=30,
                        help='unfreeze all backbone layers after this many epochs (0=disabled)')
    parser.add_argument('--patience', type=int, default=30,
                        help='early stopping patience (0=disabled)')
    # 系统
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--log-interval', type=int, default=50)
    parser.add_argument('--save-interval', type=int, default=10)
    parser.add_argument('--augmentation', action='store_true', default=True)
    parser.add_argument('--resume', default=None)
    parser.add_argument('--max-cpus', type=int, default=20)
    parser.add_argument('--max-cpu-percent', type=float, default=75.0)
    args = parser.parse_args()
    train(args)

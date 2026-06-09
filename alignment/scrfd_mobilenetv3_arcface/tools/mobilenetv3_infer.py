"""
MobileNetV3-Large + ArcFace 人脸特征提取 推理脚本 (PTH)

功能:
1. 输入已对齐的人脸图像 (112x112), 提取特征向量
2. 输入未对齐的人脸图像, 自动居中裁剪后提取特征
3. 计算两张人脸的余弦相似度
4. 导出识别结果图片 (带特征信息标注)

用法:
    # 单张人脸特征提取
    python tools/mobilenetv3_infer.py \
        --ckpt work_dirs/mobilenetv3_1.0x_512d/best_model.pth \
        --input face.jpg

    # 比较两张人脸
    python tools/mobilenetv3_infer.py \
        --ckpt work_dirs/mobilenetv3_1.0x_512d/best_model.pth \
        --input face1.jpg \
        --compare face2.jpg

    # 批量处理目录下所有图片
    python tools/mobilenetv3_infer.py \
        --ckpt work_dirs/mobilenetv3_1.0x_512d/best_model.pth \
        --input_dir /path/to/faces

    # 导出 PTH (精简, 只保留推理权重)
    python tools/mobilenetv3_infer.py \
        --ckpt work_dirs/mobilenetv3_1.0x_512d/best_model.pth \
        --export_pth mobilenetv3_infer.pth
"""

import os
import sys
import argparse
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.mobilenetv3_arcface import build_mobilenetv3_arcface


# ─── 模型加载 ────────────────────────────────────────────────────────────────

def load_model(ckpt_path, embedding_size=512, width_mult=1.0, input_size=112, device='cpu'):
    """
    加载 MobileNetV3 PTH 模型

    支持两种权重格式:
    1. ArcFace 训练后的 checkpoint (key 带 backbone. 前缀)
    2. torchvision ImageNet 预训练权重 (key 为 features. 前缀或旧版 conv. 前缀)
    """
    device = torch.device(device) if torch.cuda.is_available() and device != 'cpu' else torch.device('cpu')

    model = build_mobilenetv3_arcface(
        embedding_size=embedding_size,
        num_classes=1,  # 推理时不需要分类头
        input_size=input_size,
        width_mult=width_mult,
    ).to(device)

    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get('state_dict', checkpoint)

    # 检测权重类型
    has_backbone_prefix = any(k.startswith('backbone.') for k in state_dict)
    has_features_prefix = any(k.startswith('features.') for k in state_dict)

    if has_backbone_prefix:
        # ArcFace 训练后的权重, 直接匹配
        model_state = model.state_dict()
        loaded_keys = []
        for k, v in state_dict.items():
            if k in model_state and model_state[k].shape == v.shape:
                model_state[k] = v
                loaded_keys.append(k)
        model.load_state_dict(model_state)
    elif has_features_prefix:
        # torchvision 预训练权重, 直接使用 _load_torchvision_weights
        _load_torchvision_weights(model, state_dict)
        loaded_keys = [k for k in model.state_dict() if k.startswith('backbone.')]
    else:
        loaded_keys = []

    model.eval()

    total = len(model.state_dict())
    print(f"[MobileNetV3] Loaded from {ckpt_path}")
    print(f"[MobileNetV3] Device: {device}, embedding_size={embedding_size}, width_mult={width_mult}")
    if not has_backbone_prefix:
        print(f"[MobileNetV3] Note: This is an ImageNet pretrained weight, not ArcFace trained.")
        print(f"[MobileNetV3] Features will NOT be meaningful for face recognition.")
        print(f"[MobileNetV3] Train with ArcFace loss first: python tools/train_arcface.py")

    return model, device


def _load_torchvision_weights(model, state_dict):
    """加载 torchvision 预训练权重到完整模型 (backbone + head)"""
    model_state = model.state_dict()

    # 使用 backbone 的 load_pretrained_imagenet 逻辑
    our_state = model.backbone.state_dict()
    mapped = {}

    for k, v in state_dict.items():
        if k.startswith('features.'):
            if k in our_state and our_state[k].shape == v.shape:
                mapped[k] = v
            # 旧版 SE Conv2d 权重 2D -> 4D
            elif k in our_state and len(v.shape) == 2 and len(our_state[k].shape) == 4:
                if v.shape == our_state[k].shape[:2]:
                    mapped[k] = v.unsqueeze(-1).unsqueeze(-1)

    # 映射最后的 conv 层
    last_feat_prefix = f'features.{len(model.backbone.features) - 1}.'
    for k, v in state_dict.items():
        if k.startswith('conv.'):
            new_k = last_feat_prefix + k[len('conv.'):]
            if new_k in our_state and our_state[new_k].shape == v.shape:
                mapped[new_k] = v

    our_state.update(mapped)
    model.backbone.load_state_dict(our_state)

    print(f"[MobileNetV3] Loaded {len(mapped)}/{len(our_state)} backbone params from torchvision pretrained")


# ─── 图像预处理 ──────────────────────────────────────────────────────────────

def preprocess_face(img, input_size=112):
    """
    预处理人脸图像

    Args:
        img: BGR 图像 (任意尺寸)
        input_size: 目标尺寸

    Returns:
        tensor: (1, 3, input_size, input_size) 归一化张量
        aligned: (input_size, input_size, 3) 对齐后的 BGR 图像
    """
    # 居中裁剪为正方形
    h, w = img.shape[:2]
    size = min(h, w)
    y_off = (h - size) // 2
    x_off = (w - size) // 2
    cropped = img[y_off:y_off + size, x_off:x_off + size]

    # Resize
    aligned = cv2.resize(cropped, (input_size, input_size))

    # BGR -> RGB, 归一化到 [-1, 1]
    rgb = aligned[:, :, ::-1].astype(np.float32)
    rgb = (rgb - 127.5) / 128.0
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)

    return tensor, aligned


def extract_feature(model, tensor, device):
    """提取特征向量"""
    with torch.no_grad():
        _, embedding = model(tensor.to(device))
    feat = embedding.cpu().numpy().flatten()
    return feat


# ─── 可视化 ──────────────────────────────────────────────────────────────────

def draw_feature_result(img, feat, output_path=None, input_img=None):
    """
    生成特征提取结果图

    Args:
        img: 对齐后的人脸图像 (112x112 BGR)
        feat: 特征向量
        output_path: 输出路径, None 则不保存
        input_img: 原始输入图像 (可选, 用于展示原图)

    Returns:
        vis: 标注后的图像
    """
    emb_dim = feat.shape[0]
    feat_norm = np.linalg.norm(feat)

    # 放大人脸以便标注
    face_vis = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)

    # 人脸边框
    cv2.rectangle(face_vis, (2, 2), (222, 222), (0, 255, 0), 2)

    # 关键区域指示 (简化, 不做关键点检测)
    cv2.putText(face_vis, "Face", (70, 218),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # 构建信息面板
    panel_h = 160
    panel = np.full((224 + panel_h, 224 + 20, 3), 30, dtype=np.uint8)

    # 放置人脸图
    panel[:224, :224] = face_vis

    # 右侧信息栏
    x_off = 234
    y = 20
    cv2.putText(panel, "MobileNetV3-ArcFace", (x_off, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    y += 25
    cv2.putText(panel, f"Embedding: {emb_dim}d", (x_off, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    y += 22
    cv2.putText(panel, f"Norm: {feat_norm:.4f}", (x_off, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    y += 22
    cv2.putText(panel, "Feature values:", (x_off, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 255), 1)
    y += 18
    for row_start in range(0, min(emb_dim, 32), 4):
        vals = ', '.join([f'{feat[i]:+.3f}' for i in range(row_start, min(row_start + 4, emb_dim))])
        cv2.putText(panel, f"  [{row_start:3d}]: {vals}", (x_off, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (180, 180, 180), 1)
        y += 16

    # 底部特征直方图 (简化, 用色条表示前32维的正负)
    hist_y = 234
    cv2.putText(panel, "Feature histogram (first 32 dims):", (5, hist_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 255), 1)
    hist_y += 18
    bar_w = 6
    for i in range(min(32, emb_dim)):
        val = feat[i]
        color = (0, 200, 0) if val >= 0 else (0, 0, 200)
        h = int(abs(val) * 200)
        h = min(h, 60)
        x = 5 + i * (bar_w + 1)
        if val >= 0:
            cv2.rectangle(panel, (x, hist_y + 60 - h), (x + bar_w, hist_y + 60), color, -1)
        else:
            cv2.rectangle(panel, (x, hist_y + 60), (x + bar_w, hist_y + 60 + h), color, -1)
    # 零线
    cv2.line(panel, (5, hist_y + 60), (5 + 32 * (bar_w + 1), hist_y + 60), (100, 100, 100), 1)

    # 如果有原图, 放在底部
    if input_img is not None:
        orig_h, orig_w = input_img.shape[:2]
        scale = min(200 / orig_w, 120 / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        orig_small = cv2.resize(input_img, (new_w, new_h))
        panel_y = 224 + panel_h - new_h - 5
        panel[panel_y:panel_y + new_h, 5:5 + new_w] = orig_small
        cv2.rectangle(panel, (5, panel_y), (5 + new_w, panel_y + new_h), (0, 255, 255), 1)
        cv2.putText(panel, "Input", (5, panel_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

    if output_path:
        cv2.imwrite(output_path, panel)
        print(f"Result saved to {output_path}")

    return panel


def draw_comparison_result(img1, img2, feat1, feat2, similarity, is_same, sim_thresh, output_path=None):
    """
    绘制两人脸比较结果

    Args:
        img1, img2: BGR 对齐后的人脸图像
        feat1, feat2: 特征向量
        similarity: 余弦相似度
        is_same: 是否同一人
        sim_thresh: 阈值
        output_path: 输出路径
    """
    # 放大人脸
    size = 224
    vis1 = cv2.resize(img1, (size, size))
    vis2 = cv2.resize(img2, (size, size))

    # 人脸框
    cv2.rectangle(vis1, (2, 2), (size - 2, size - 2), (0, 255, 0), 2)
    cv2.rectangle(vis2, (2, 2), (size - 2, size - 2), (0, 255, 0), 2)

    # 标签
    cv2.putText(vis1, "Face A", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(vis2, "Face B", (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # 特征维度标注
    cv2.putText(vis1, f"emb:{feat1.shape[0]}d", (5, size - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    cv2.putText(vis2, f"emb:{feat2.shape[0]}d", (5, size - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # 中间比较区域
    gap_w = 160
    gap = np.full((size, gap_w, 3), 30, dtype=np.uint8)

    # 相似度圆弧指示器
    center_x, center_y = gap_w // 2, size // 2 - 10
    radius = 40
    cv2.circle(gap, (center_x, center_y), radius, (60, 60, 60), 2)
    # 绘制相似度弧
    angle = int(similarity * 360)
    color = (0, 255, 0) if is_same else (0, 0, 255)
    cv2.ellipse(gap, (center_x, center_y), (radius, radius), -90, 0, angle, color, 3)
    # 数值
    cv2.putText(gap, f"{similarity:.4f}", (center_x - 35, center_y + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(gap, "Similarity", (center_x - 38, center_y - radius - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # 判定结果
    label = "SAME PERSON" if is_same else "DIFFERENT"
    label_color = (0, 255, 0) if is_same else (0, 0, 255)
    cv2.putText(gap, label, (center_x - 55, center_y + radius + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2)
    cv2.putText(gap, f"threshold={sim_thresh}", (center_x - 42, center_y + radius + 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

    # 底部特征对比条
    bar_y = size - 30
    cv2.putText(gap, "Feature comparison:", (5, bar_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 255), 1)
    for i in range(min(16, feat1.shape[0])):
        bx = 5 + i * 9
        v1, v2 = feat1[i], feat2[i]
        h1 = int(abs(v1) * 25)
        h2 = int(abs(v2) * 25)
        c1 = (0, 180, 0) if v1 >= 0 else (0, 0, 180)
        c2 = (180, 180, 0) if v2 >= 0 else (180, 0, 0)
        cv2.rectangle(gap, (bx, bar_y + 25 - h1), (bx + 3, bar_y + 25), c1, -1)
        cv2.rectangle(gap, (bx + 4, bar_y + 25 - h2), (bx + 7, bar_y + 25), c2, -1)

    # 拼接
    canvas = np.hstack([vis1, gap, vis2])

    if output_path:
        cv2.imwrite(output_path, canvas)
        print(f"Comparison saved to {output_path}")

    return canvas


# ─── 导出 PTH ────────────────────────────────────────────────────────────────

def export_inference_pth(model, save_path, embedding_size, width_mult, input_size):
    """导出精简的推理用 PTH (不含优化器等)"""
    state = {
        'state_dict': model.state_dict(),
        'embedding_size': embedding_size,
        'width_mult': width_mult,
        'input_size': input_size,
    }
    torch.save(state, save_path)
    size_mb = os.path.getsize(save_path) / 1e6
    print(f"Inference PTH exported to {save_path} ({size_mb:.2f} MB)")


# ─── 主函数 ──────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='MobileNetV3 Face Feature Extraction (PTH)')

    # 输入
    parser.add_argument('--input', type=str, default=None,
                        help='输入人脸图像路径 (已对齐或未对齐)')
    parser.add_argument('--compare', type=str, default=None,
                        help='比较人脸图像路径')
    parser.add_argument('--input_dir', type=str, default=None,
                        help='批量处理目录')

    # 模型
    parser.add_argument('--ckpt', type=str, required=True,
                        help='MobileNetV3 PTH checkpoint 路径')
    parser.add_argument('--embedding_size', type=int, default=512,
                        help='特征维度 (128/256/512)')
    parser.add_argument('--width_mult', type=float, default=1.0,
                        help='宽度乘子 (0.5/0.75/1.0)')
    parser.add_argument('--input_size', type=int, default=112,
                        help='输入图像尺寸')

    # 参数
    parser.add_argument('--sim_thresh', type=float, default=0.4,
                        help='人脸相似度阈值')
    parser.add_argument('--device', type=str, default='cpu',
                        help='推理设备 (cpu/cuda)')

    # 输出
    parser.add_argument('--output_dir', type=str, default='mobilenetv3_results',
                        help='输出目录')
    parser.add_argument('--no_display', action='store_true',
                        help='不显示结果')

    # 导出
    parser.add_argument('--export_pth', type=str, default=None,
                        help='导出精简推理用 PTH 路径')

    return parser.parse_args()


def main():
    args = parse_args()

    # 加载模型
    model, device = load_model(
        ckpt_path=args.ckpt,
        embedding_size=args.embedding_size,
        width_mult=args.width_mult,
        input_size=args.input_size,
        device=args.device,
    )

    # 导出 PTH
    if args.export_pth:
        export_inference_pth(model, args.export_pth, args.embedding_size, args.width_mult, args.input_size)

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 单图特征提取 ──
    if args.input:
        img = cv2.imread(args.input)
        if img is None:
            print(f"Error: Cannot read {args.input}")
            return

        tensor, aligned = preprocess_face(img, args.input_size)
        feat = extract_feature(model, tensor, device)

        print(f"\nFeature extracted:")
        print(f"  dim={feat.shape[0]}, norm={np.linalg.norm(feat):.4f}")
        print(f"  feat[:5]={feat[:5]}")

        # 保存结果图
        basename = os.path.splitext(os.path.basename(args.input))[0]
        out_path = os.path.join(args.output_dir, f'{basename}_feature.jpg')
        draw_feature_result(aligned, feat, out_path, input_img=img)

        # 比较
        if args.compare:
            img2 = cv2.imread(args.compare)
            if img2 is None:
                print(f"Error: Cannot read {args.compare}")
                return

            tensor2, aligned2 = preprocess_face(img2, args.input_size)
            feat2 = extract_feature(model, tensor2, device)

            similarity = float(np.dot(feat, feat2) / (np.linalg.norm(feat) * np.linalg.norm(feat2) + 1e-10))
            is_same = similarity > args.sim_thresh

            print(f"\nComparison:")
            print(f"  Similarity: {similarity:.4f} (threshold={args.sim_thresh})")
            print(f"  Result: {'SAME PERSON' if is_same else 'DIFFERENT PERSON'}")

            out_path = os.path.join(args.output_dir, f'{basename}_comparison.jpg')
            draw_comparison_result(aligned, aligned2, feat, feat2, similarity, is_same, args.sim_thresh, out_path)

    # ── 批量处理 ──
    elif args.input_dir:
        feats_db = {}
        img_exts = ('.jpg', '.jpeg', '.png', '.bmp')

        for fname in sorted(os.listdir(args.input_dir)):
            if not fname.lower().endswith(img_exts):
                continue
            fpath = os.path.join(args.input_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue

            tensor, aligned = preprocess_face(img, args.input_size)
            feat = extract_feature(model, tensor, device)
            feats_db[fname] = feat

            # 保存单图结果
            basename = os.path.splitext(fname)[0]
            out_path = os.path.join(args.output_dir, f'{basename}_feature.jpg')
            draw_feature_result(aligned, feat, out_path, input_img=img)

            print(f"  {fname}: dim={feat.shape[0]}, norm={np.linalg.norm(feat):.4f}")

        print(f"\nProcessed {len(feats_db)} images")

        # 互相比较, 生成相似度矩阵
        if len(feats_db) > 1:
            names = list(feats_db.keys())
            n = len(names)
            sim_matrix = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    f1, f2 = feats_db[names[i]], feats_db[names[j]]
                    sim_matrix[i, j] = np.dot(f1, f2) / (np.linalg.norm(f1) * np.linalg.norm(f2) + 1e-10)

            # 保存相似度矩阵
            print(f"\nSimilarity Matrix:")
            header = "".join([f"{n[:8]:>10}" for n in names])
            print(f"{'':>10}{header}")
            for i, name in enumerate(names):
                row = "".join([f"{sim_matrix[i, j]:>10.4f}" for j in range(n)])
                print(f"{name[:8]:>10}{row}")

            # 保存矩阵图
            mat_path = os.path.join(args.output_dir, 'similarity_matrix.jpg')
            vis_mat = (sim_matrix * 255).astype(np.uint8)
            vis_mat = cv2.resize(vis_mat, (n * 60, n * 60), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(mat_path, vis_mat)
            print(f"Similarity matrix image saved to {mat_path}")

    else:
        print("Please specify --input or --input_dir")


if __name__ == '__main__':
    main()

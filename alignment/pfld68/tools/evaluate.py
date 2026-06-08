"""在 WFLW 测试集上评估模型 NME。"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import torch
from models import MobileNetV2Landmark
from data import WFLWDataset


def compute_nme(pred_landmarks, gt_landmarks, bbox, norm_type='inter_ocular'):
    """计算 NME，支持 inter_ocular 和 bbox 两种归一化。"""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    pred_px = pred_landmarks.copy()
    gt_px = gt_landmarks.copy()
    pred_px[:, 0] *= w
    pred_px[:, 1] *= h
    gt_px[:, 0] *= w
    gt_px[:, 1] *= h

    if norm_type == 'inter_ocular':
        left_outer = gt_px[36]
        right_outer = gt_px[45]
        norm_dist = np.linalg.norm(left_outer - right_outer)
        if norm_dist < 1e-6:
            norm_dist = 1.0
    else:
        norm_dist = np.sqrt(w**2 + h**2)

    errors = np.linalg.norm(pred_px - gt_px, axis=1)
    return errors.mean() / norm_dist


def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model = MobileNetV2Landmark(num_landmarks=args.num_landmarks, pretrained=False, freeze_ratio=0)
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()
    print(f'Loaded: {args.checkpoint}')

    test_dataset = WFLWDataset(
        img_dir=args.img_dir,
        annotation_file=args.annotation,
        input_size=args.input_size,
        num_landmarks=args.num_landmarks,
        is_train=False,
    )
    print(f'Test samples: {len(test_dataset)}')

    nme_list = []
    nme_per_subset = {'pose': [], 'expression': [], 'illumination': [],
                      'makeup': [], 'occlusion': [], 'blur': []}

    for idx in range(len(test_dataset)):
        line = test_dataset.lines[idx]
        parts = line.split()
        num_coord = args.num_landmarks * 2
        attributes = [int(x) for x in parts[num_coord + 4:num_coord + 10]]

        img, gt_landmarks = test_dataset[idx]
        gt_np = gt_landmarks.numpy().reshape(-1, 2)
        bbox = np.array([float(x) for x in parts[num_coord:num_coord + 4]], dtype=np.float32)

        with torch.no_grad():
            pred = model(img.unsqueeze(0).to(device))
        pred_np = pred.cpu().numpy().reshape(-1, 2)

        # 归一化 bbox（与 dataset 裁剪一致）
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        scale = max(bw, bh) * 1.2
        norm_bbox = np.array([cx - scale/2, cy - scale/2, cx + scale/2, cy + scale/2])

        nme = compute_nme(pred_np, gt_np, norm_bbox, args.norm_type)
        nme_list.append(nme)

        subset_keys = ['pose', 'expression', 'illumination', 'makeup', 'occlusion', 'blur']
        for i, key in enumerate(subset_keys):
            if attributes[i] == 1:
                nme_per_subset[key].append(nme)

        if (idx + 1) % 1000 == 0:
            print(f'  [{idx+1}/{len(test_dataset)}] current NME: {np.mean(nme_list)*100:.4f}%')

    mean_nme = np.mean(nme_list) * 100
    median_nme = np.median(nme_list) * 100

    print(f'\n{"="*60}')
    print(f'Evaluation Results (WFLW Test Set)')
    print(f'{"="*60}')
    print(f'  Checkpoint: {args.checkpoint}')
    print(f'  Normalization: {args.norm_type}')
    print(f'  Mean NME:   {mean_nme:.4f}%')
    print(f'  Median NME: {median_nme:.4f}%')
    print(f'')
    subset_display = {'pose': 'Large Pose', 'expression': 'Expression',
                      'illumination': 'Illumination', 'makeup': 'Makeup',
                      'occlusion': 'Occlusion', 'blur': 'Blur'}
    for key in ['pose', 'expression', 'illumination', 'makeup', 'occlusion', 'blur']:
        if nme_per_subset[key]:
            sub_nme = np.mean(nme_per_subset[key]) * 100
            print(f'  {subset_display[key]:15s}: {sub_nme:.4f}% ({len(nme_per_subset[key])} samples)')
    print(f'  Reference (PFLD original): ~4.50%')
    print(f'{"="*60}')

    result_path = os.path.join(os.path.dirname(args.checkpoint), 'evaluation_result.txt')
    with open(result_path, 'w') as f:
        f.write(f'Mean NME: {mean_nme:.4f}%\n')
        f.write(f'Median NME: {median_nme:.4f}%\n')
        for key in ['pose', 'expression', 'illumination', 'makeup', 'occlusion', 'blur']:
            if nme_per_subset[key]:
                f.write(f'{subset_display[key]}: {np.mean(nme_per_subset[key])*100:.4f}%\n')
    print(f'Saved to: {result_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Landmark Model on WFLW')
    parser.add_argument('--checkpoint', default='work_dirs/mobilenetv2_68/best_model.pth')
    parser.add_argument('--img-dir', default='data/WFLW/images')
    parser.add_argument('--annotation', default='data/WFLW/annotations_68/test.txt')
    parser.add_argument('--input-size', type=int, default=112)
    parser.add_argument('--num-landmarks', type=int, default=68)
    parser.add_argument('--norm-type', default='inter_ocular', choices=['inter_ocular', 'bbox'])
    args = parser.parse_args()
    evaluate(args)

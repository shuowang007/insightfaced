"""可视化 68 关键点：加载图片 -> 检测人脸 -> 标注关键点 -> 输出图片。

支持两种后端:
  1. --backend face_alignment: 使用 face-alignment 预训练模型（blazeface/sfd/yunet 检测器）
  2. --backend checkpoint: 使用自训练的 MobileNetV2Landmark 模型
"""
# 兼容旧版 PyTorch (<1.13): 移除 weights_only 参数
import torch as _torch
_orig_load = _torch.load
def _patched_load(*args, **kwargs):
    kwargs.pop('weights_only', None)
    return _orig_load(*args, **kwargs)
_torch.load = _patched_load

import argparse
import os
import sys

import cv2
import numpy as np


LANDMARK_GROUPS = {
    'jaw':           (list(range(0, 17)),  (255, 255, 255)),
    'left_eyebrow':  (list(range(17, 22)), (255, 200, 0)),
    'right_eyebrow': (list(range(22, 27)), (255, 200, 0)),
    'nose_bridge':   (list(range(27, 31)), (0, 255, 0)),
    'nose_bottom':   (list(range(31, 36)), (0, 255, 0)),
    'left_eye':      (list(range(36, 42)), (0, 0, 255)),
    'right_eye':     (list(range(42, 48)), (0, 0, 255)),
    'outer_lip':     (list(range(48, 60)), (0, 255, 255)),
    'inner_lip':     (list(range(60, 68)), (255, 0, 255)),
}


def draw_landmarks(img, landmarks, radius=2):
    result = img.copy()
    h, w = result.shape[:2]
    for group_name, (indices, color) in LANDMARK_GROUPS.items():
        pts = [(int(landmarks[i, 0]), int(landmarks[i, 1])) for i in indices
               if 0 <= int(landmarks[i, 0]) < w and 0 <= int(landmarks[i, 1]) < h]
        if len(pts) > 1 and group_name not in ('nose_bridge',):
            for j in range(len(pts) - 1):
                cv2.line(result, pts[j], pts[j+1], color, 1, cv2.LINE_AA)
        if group_name in ('left_eye', 'right_eye', 'outer_lip', 'inner_lip') and len(pts) > 1:
            cv2.line(result, pts[-1], pts[0], color, 1, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(result, pt, radius, color, -1, cv2.LINE_AA)
    return result


def detect_faces_opencv_dnn(img, conf_thresh=0.7):
    """用 OpenCV DNN 人脸检测器（无需额外下载，内置模型）。"""
    # 使用 OpenCV 自带的 DNN 人脸检测模型
    model_file = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
    cascade = cv2.CascadeClassifier(model_file)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return [[x, y, x+w, y+h, 1.0] for (x, y, w, h) in faces]


def process_with_face_alignment(img_path, output_path, radius=2, face_detector='blazeface'):
    """使用 face-alignment 预训练模型。"""
    import face_alignment

    LandmarksType = face_alignment.LandmarksType
    lt_2d = getattr(LandmarksType, 'TWO_D', None) or getattr(LandmarksType, '_2D')
    fa = face_alignment.FaceAlignment(lt_2d, device='cpu', face_detector=face_detector)

    img = cv2.imread(img_path)
    if img is None:
        print(f'[ERROR] Cannot read: {img_path}')
        return

    preds = fa.get_landmarks(img)
    if not preds:
        print(f'[WARN] No face detected: {img_path}')
        return

    result = img.copy()
    print(f'  Detected {len(preds)} face(s)')
    for landmarks in preds:
        landmarks = np.array(landmarks)
        result = draw_landmarks(result, landmarks, radius=radius)

    cv2.imwrite(output_path, result)
    print(f'  Saved: {output_path}')


def process_with_checkpoint(img_path, model, device, args):
    """使用自训练模型。"""
    import torch

    img = cv2.imread(img_path)
    if img is None:
        print(f'[ERROR] Cannot read: {img_path}')
        return None

    if args.bbox:
        bbox_list = [[args.bbox[0], args.bbox[1], args.bbox[2], args.bbox[3], 1.0]]
    else:
        bbox_list = detect_faces_opencv_dnn(img, conf_thresh=args.det_thresh)

    if not bbox_list:
        print(f'[WARN] No face detected: {img_path}')
        return None

    print(f'  Detected {len(bbox_list)} face(s)')

    result = img.copy()
    for bbox in bbox_list:
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        h, w = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        scale = max(bw, bh) * 1.2
        sx1 = max(0, int(cx - scale / 2))
        sy1 = max(0, int(cy - scale / 2))
        sx2 = min(w, int(cx + scale / 2))
        sy2 = min(h, int(cy + scale / 2))
        face = img[sy1:sy2, sx1:sx2]
        if face.size == 0:
            continue
        face_resized = cv2.resize(face, (args.input_size, args.input_size))
        blob = (face_resized.astype(np.float32) - 127.5) / 128.0
        blob = blob.transpose(2, 0, 1)[np.newaxis]
        tensor = torch.from_numpy(blob).to(device)
        with torch.no_grad():
            pred = model(tensor)
        pred = pred.cpu().numpy().reshape(-1, 2)
        pred[:, 0] = pred[:, 0] * (sx2 - sx1) + sx1
        pred[:, 1] = pred[:, 1] * (sy2 - sy1) + sy1

        result = draw_landmarks(result, pred, radius=args.radius)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)

    return result


def main():
    parser = argparse.ArgumentParser(description='68-point Landmark Visualization')
    parser.add_argument('--input', required=True, help='image path or directory')
    parser.add_argument('--output', default=None, help='output image path (single image)')
    parser.add_argument('--output-dir', default=None, help='output directory (batch)')
    parser.add_argument('--radius', type=int, default=2)

    # 后端选择
    parser.add_argument('--backend', default='face_alignment',
                        choices=['face_alignment', 'checkpoint'],
                        help='landmark detection backend (default: face_alignment)')
    # face_alignment 检测器选择
    parser.add_argument('--face-detector', default='blazeface',
                        choices=['blazeface', 'sfd', 'yunet'],
                        help='face detector for face_alignment backend (default: blazeface)')

    # checkpoint 后端参数
    parser.add_argument('--checkpoint', default='work_dirs/mobilenetv2_68/best_model.pth')
    parser.add_argument('--input-size', type=int, default=112)
    parser.add_argument('--num-landmarks', type=int, default=68)
    parser.add_argument('--det-thresh', type=float, default=0.5)
    parser.add_argument('--bbox', type=int, nargs=4, default=None, metavar=('X1', 'Y1', 'X2', 'Y2'))

    args = parser.parse_args()

    input_path = args.input
    if os.path.isdir(input_path):
        exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        image_list = [os.path.join(input_path, f) for f in sorted(os.listdir(input_path))
                      if f.lower().endswith(exts)]
    elif os.path.isfile(input_path):
        image_list = [input_path]
    else:
        print(f'[ERROR] Path not found: {input_path}')
        return

    # 预加载模型
    model = None
    device = None
    if args.backend == 'checkpoint':
        import torch
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
        from models import MobileNetV2Landmark
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'Device: {device}')
        print(f'Loading model: {args.checkpoint}')
        model = MobileNetV2Landmark(num_landmarks=args.num_landmarks, pretrained=False, freeze_ratio=0)
        ckpt = torch.load(args.checkpoint, map_location='cpu')
        state_dict = ckpt.get('state_dict', ckpt)
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)
        model.eval()

    out_dir = args.output_dir or ('landmark_results' if len(image_list) > 1 else None)

    for img_path in image_list:
        print(f'\nProcessing: {img_path}')

        if args.backend == 'face_alignment':
            if len(image_list) == 1 and args.output:
                output_path = args.output
            else:
                d = out_dir or 'landmark_results'
                os.makedirs(d, exist_ok=True)
                basename = os.path.splitext(os.path.basename(img_path))[0]
                output_path = os.path.join(d, f'{basename}_landmark.jpg')
            process_with_face_alignment(img_path, output_path, radius=args.radius,
                                        face_detector=args.face_detector)
        else:
            result = process_with_checkpoint(img_path, model, device, args)
            if result is None:
                continue
            if len(image_list) == 1 and args.output:
                output_path = args.output
            else:
                d = out_dir or 'landmark_results'
                os.makedirs(d, exist_ok=True)
                basename = os.path.splitext(os.path.basename(img_path))[0]
                output_path = os.path.join(d, f'{basename}_landmark.jpg')
            cv2.imwrite(output_path, result)
            print(f'  Saved: {output_path}')

    print('\nDone!')


if __name__ == '__main__':
    main()

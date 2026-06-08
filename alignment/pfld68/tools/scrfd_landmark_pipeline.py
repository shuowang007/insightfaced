"""SCRFD 人脸检测 + face_alignment 68 关键点 Pipeline。

用法:
  python tools/scrfd_landmark_pipeline.py \
      --input 图片路径 \
      --output 输出路径 \
      --scrfd-config 配置文件 \
      --scrfd-checkpoint 权重文件
"""
# 兼容旧版 PyTorch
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


def main():
    parser = argparse.ArgumentParser(description='SCRFD + 68-point Landmark Pipeline')
    parser.add_argument('--input', required=True, help='image path or directory')
    parser.add_argument('--output', default=None, help='output image path')
    parser.add_argument('--output-dir', default=None, help='output directory (batch)')
    parser.add_argument('--radius', type=int, default=2)

    # SCRFD 参数
    parser.add_argument('--scrfd-config',
                        default=os.path.join(os.path.dirname(__file__), '..', '..', '..', 'detection', 'scrfd', 'configs', 'scrfd', 'scrfd_500m.py'),
                        help='SCRFD config file')
    parser.add_argument('--scrfd-checkpoint',
                        default=os.path.join(os.path.dirname(__file__), '..', '..', '..', 'detection', 'scrfd', 'work_dirs', 'scrfd_500m', 'epoch_15.pth'),
                        help='SCRFD checkpoint')
    parser.add_argument('--det-thresh', type=float, default=0.5)

    # landmark 参数
    parser.add_argument('--face-detector', default='blazeface',
                        choices=['blazeface', 'sfd', 'scrfd', 'yunet'],
                        help='face_alignment face detector (only used if --use-scrfd not set)')

    # 模式选择
    parser.add_argument('--use-scrfd', action='store_true',
                        help='use SCRFD for face detection instead of face_alignment built-in')

    args = parser.parse_args()

    # ---- 加载 landmark 模型 ----
    print('Loading landmark model (2DFAN4)...')
    import face_alignment
    lt_2d = getattr(face_alignment.LandmarksType, 'TWO_D', None) or getattr(face_alignment.LandmarksType, '_2D')
    fa = face_alignment.FaceAlignment(lt_2d, device='cpu', face_detector='blazeface')
    print('Landmark model loaded.')

    # ---- 加载 SCRFD ----
    scrfd_detector = None
    if args.use_scrfd:
        print(f'Loading SCRFD: {args.scrfd_config}')
        scrfd_dir = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'detection', 'scrfd')
        sys.path.insert(0, scrfd_dir)
        from tools.detect_face import SCRFDInfer
        scrfd_detector = SCRFDInfer(args.scrfd_config, args.scrfd_checkpoint,
                                    device='cpu', input_size=(640, 640))
        print('SCRFD loaded.')

    # ---- 图片列表 ----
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

    out_dir = args.output_dir or ('pipeline_results' if len(image_list) > 1 else None)

    for img_path in image_list:
        print(f'\nProcessing: {img_path}')
        img = cv2.imread(img_path)
        if img is None:
            print(f'[ERROR] Cannot read: {img_path}')
            continue

        if scrfd_detector is not None:
            # SCRFD 检测人脸 → 用 fa.get_landmarks_from_image 传入 bbox
            bboxes = scrfd_detector.detect(img, thresh=args.det_thresh)
            print(f'  SCRFD detected {len(bboxes)} face(s)')

            result = img.copy()
            for bbox in bboxes:
                x1, y1, x2, y2, score = bbox[:5]
                # face_alignment 需要的 bbox 格式
                fa_bbox = [x1, y1, x2, y2]
                preds = fa.get_landmarks_from_image(img, detected_faces=[fa_bbox])
                if preds:
                    for landmarks in preds:
                        landmarks = np.array(landmarks)
                        result = draw_landmarks(result, landmarks, radius=args.radius)
                cv2.rectangle(result, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(result, f'{score:.2f}', (int(x1), int(y1)-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            # 用 face_alignment 内置检测器
            preds = fa.get_landmarks(img)
            if not preds:
                print(f'  No face detected')
                continue
            print(f'  Detected {len(preds)} face(s)')
            result = img.copy()
            for landmarks in preds:
                landmarks = np.array(landmarks)
                result = draw_landmarks(result, landmarks, radius=args.radius)

        # 保存
        if len(image_list) == 1 and args.output:
            output_path = args.output
        else:
            d = out_dir or 'pipeline_results'
            os.makedirs(d, exist_ok=True)
            basename = os.path.splitext(os.path.basename(img_path))[0]
            output_path = os.path.join(d, f'{basename}_pipeline.jpg')

        cv2.imwrite(output_path, result)
        print(f'  Saved: {output_path}')

    print('\nDone!')


if __name__ == '__main__':
    main()

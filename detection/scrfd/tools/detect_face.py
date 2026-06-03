import argparse
import os

import cv2
import numpy as np
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector


def preprocess(img, input_size=(640, 640)):
    h, w = img.shape[:2]
    target_h, target_w = input_size
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(img, (new_w, new_h))
    padded = np.full((target_h, target_w, 3), 127.5, dtype=np.float32)
    padded[:new_h, :new_w, :] = resized.astype(np.float32)
    blob = (padded - 127.5) / 128.0
    blob = blob.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
    return blob, scale, new_w, new_h, w, h


def distance2bbox(points, distance):
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def nms(dets, thresh):
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDInfer:
    def __init__(self, config_path, checkpoint_path, device='cpu', input_size=(640, 640)):
        self.input_size = input_size
        self.device = device
        self.strides = [8, 16, 32]
        self.fmc = 3
        self.num_anchors = 2

        cfg = Config.fromfile(config_path)
        cfg.model.pretrained = None
        model = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
        load_checkpoint(model, checkpoint_path, map_location='cpu')
        model.eval()
        self.model = model
        self.use_kps = cfg.model.bbox_head.get('use_kps', False)

    @torch.no_grad()
    def forward(self, blob):
        tensor = torch.from_numpy(blob).to(self.device)
        if self.device != 'cpu':
            self.model = self.model.cuda()
        img_metas = [{
            'ori_shape': (self.input_size[0], self.input_size[1], 3),
            'img_shape': (self.input_size[0], self.input_size[1], 3),
            'pad_shape': (self.input_size[0], self.input_size[1], 3),
            'scale_factor': np.array([1.0, 1.0, 1.0, 1.0])
        }]
        raw_output = self.model.simple_test(tensor, img_metas, rescale=False)
        return raw_output

    def detect(self, img, thresh=0.5, nms_thresh=0.45):
        blob, scale, new_w, new_h, orig_w, orig_h = preprocess(img, self.input_size)
        raw = self.forward(blob)

        if not raw or len(raw) == 0 or len(raw[0]) == 0:
            return []

        bboxes = raw[0][0]
        if bboxes.shape[0] == 0:
            return []

        keep = bboxes[:, 4] >= thresh
        bboxes = bboxes[keep]

        if bboxes.shape[0] == 0:
            return []

        bboxes[:, 0] = bboxes[:, 0] / scale
        bboxes[:, 1] = bboxes[:, 1] / scale
        bboxes[:, 2] = bboxes[:, 2] / scale
        bboxes[:, 3] = bboxes[:, 3] / scale

        return bboxes


def draw_results(img, bboxes, output_path):
    result = img.copy()
    for bbox in bboxes:
        x1, y1, x2, y2, score = bbox[:5]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f'{score:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(result, (x1, y1 - th - 6), (x1 + tw, y1), (0, 255, 0), -1)
        cv2.putText(result, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(output_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description='SCRFD Face Detection Inference')
    parser.add_argument('--config', default='configs/scrfd/scrfd_500m.py',
                        help='config file path')
    parser.add_argument('--checkpoint', default='work_dirs/scrfd_500m/epoch_15.pth',
                        help='checkpoint file path')
    parser.add_argument('--thresh', type=float, default=0.3,
                        help='detection score threshold')
    parser.add_argument('--nms', type=float, default=0.45,
                        help='NMS IoU threshold')
    parser.add_argument('--input-size', type=int, nargs=2, default=[640, 640],
                        help='input size (height width)')
    parser.add_argument('--output-dir', default='detection_results',
                        help='directory to save detection results')
    parser.add_argument('images', nargs='*',
                        help='image files to detect (if empty, enter interactive mode)')
    args = parser.parse_args()

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')
    print(f'Loading model from: {args.checkpoint}')
    print(f'Config: {args.config}')
    print(f'Detection threshold: {args.thresh}')
    print()

    detector = SCRFDInfer(args.config, args.checkpoint, device=device,
                          input_size=tuple(args.input_size))

    os.makedirs(args.output_dir, exist_ok=True)

    def process_image(img_path):
        img_path = os.path.expanduser(img_path)
        if not os.path.isfile(img_path):
            print(f'File not found: {img_path}')
            return

        img = cv2.imread(img_path)
        if img is None:
            print(f'Failed to read image: {img_path}')
            return

        print(f'Image: {img_path}  Size: {img.shape[1]}x{img.shape[0]}')
        bboxes = detector.detect(img, thresh=args.thresh, nms_thresh=args.nms)
        print(f'Detected {len(bboxes)} face(s)')

        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2, score = bbox[:5]
            w = x2 - x1
            h = y2 - y1
            print(f'  Face {i + 1}: pos=({int(x1)},{int(y1)})-({int(x2)},{int(y2)}), '
                  f'size={int(w)}x{int(h)}, score={score:.3f}')

        basename = os.path.splitext(os.path.basename(img_path))[0]
        output_path = os.path.join(args.output_dir, f'{basename}_detected.jpg')
        draw_results(img, bboxes, output_path)
        print(f'Result saved to: {output_path}')
        print()

    if args.images:
        for img_path in args.images:
            process_image(img_path)
    else:
        print('Enter image path (or "q" to quit):')
        while True:
            img_path = input('> ').strip()
            if img_path.lower() == 'q':
                print('Bye!')
                break
            if not img_path:
                continue
            process_image(img_path)


if __name__ == '__main__':
    main()

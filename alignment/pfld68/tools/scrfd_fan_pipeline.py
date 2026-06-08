"""SCRFD + 2DFAN4 联合推理流水线：检测人脸 → 68关键点标注。

流程:
  1. SCRFD (epoch_40.pth) 检测人脸 bbox
  2. 根据 bbox 仿射裁剪人脸 → 256x256
  3. 2DFAN4 (2dfan4.pth) 推理 → 68 通道热力图
  4. argmax + 亚像素偏移 → 原图关键点坐标

用法:
  conda run -n scrfd python scrfd_fan_pipeline.py --input test.jpg [--output out.jpg]
"""
# 兼容旧版 PyTorch
import torch
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.pop('weights_only', None)
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

import os
import sys
import argparse
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import cv2

# ===================== SCRFD 人脸检测 (基于 mmdet) =====================

def scrfd_preprocess(img, input_size=(640, 640)):
    """SCRFD 前处理: resize + pad + normalize"""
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
    return blob, scale


class SCRFDetector:
    """用 mmdet 加载 SCRFD pth 模型做人脸检测。"""

    def __init__(self, config_path, checkpoint_path, device='cpu', input_size=(640, 640)):
        from mmcv import Config
        from mmcv.runner import load_checkpoint
        from mmdet.models import build_detector

        self.input_size = input_size
        self.device = device

        cfg = Config.fromfile(config_path)
        cfg.model.pretrained = None
        model = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
        load_checkpoint(model, checkpoint_path, map_location='cpu')
        model.eval()
        if device != 'cpu':
            model = model.cuda()
        self.model = model

    @torch.no_grad()
    def detect(self, img, thresh=0.5):
        """检测人脸，返回 bboxes: list of [x1, y1, x2, y2, score]"""
        blob, scale = scrfd_preprocess(img, self.input_size)
        tensor = torch.from_numpy(blob).to(self.device)

        img_metas = [{
            'ori_shape': (self.input_size[0], self.input_size[1], 3),
            'img_shape': (self.input_size[0], self.input_size[1], 3),
            'pad_shape': (self.input_size[0], self.input_size[1], 3),
            'scale_factor': np.array([1.0, 1.0, 1.0, 1.0])
        }]

        raw = self.model.simple_test(tensor, img_metas, rescale=False)

        if not raw or len(raw) == 0 or len(raw[0]) == 0:
            return []

        bboxes = raw[0][0]
        if bboxes.shape[0] == 0:
            return []

        # 过滤低分
        keep = bboxes[:, 4] >= thresh
        bboxes = bboxes[keep]

        # 缩放回原图
        bboxes[:, :4] = bboxes[:, :4] / scale

        return bboxes


# ===================== 2DFAN4 关键点检测 (独立实现) =====================

def conv3x3(in_planes, out_planes, strd=1, padding=1, bias=False):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3,
                     stride=strd, padding=padding, bias=bias)


class ConvBlock(nn.Module):
    def __init__(self, in_planes, out_planes):
        super(ConvBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = conv3x3(in_planes, int(out_planes / 2))
        self.bn2 = nn.BatchNorm2d(int(out_planes / 2))
        self.conv2 = conv3x3(int(out_planes / 2), int(out_planes / 4))
        self.bn3 = nn.BatchNorm2d(int(out_planes / 4))
        self.conv3 = conv3x3(int(out_planes / 4), int(out_planes / 4))
        if in_planes != out_planes:
            self.downsample = nn.Sequential(
                nn.BatchNorm2d(in_planes), nn.ReLU(True),
                nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=1, bias=False),
            )
        else:
            self.downsample = None

    def forward(self, x):
        residual = x
        out1 = F.relu(self.bn1(x), True)
        out1 = self.conv1(out1)
        out2 = F.relu(self.bn2(out1), True)
        out2 = self.conv2(out2)
        out3 = F.relu(self.bn3(out2), True)
        out3 = self.conv3(out3)
        out3 = torch.cat((out1, out2, out3), 1)
        if self.downsample is not None:
            residual = self.downsample(residual)
        out3 += residual
        return out3


class HourGlass(nn.Module):
    def __init__(self, num_modules, depth, num_features):
        super(HourGlass, self).__init__()
        self.depth = depth
        self.features = num_features
        self._generate_network(self.depth)

    def _generate_network(self, level):
        self.add_module('b1_' + str(level), ConvBlock(self.features, self.features))
        self.add_module('b2_' + str(level), ConvBlock(self.features, self.features))
        if level > 1:
            self._generate_network(level - 1)
        else:
            self.add_module('b2_plus_' + str(level), ConvBlock(self.features, self.features))
        self.add_module('b3_' + str(level), ConvBlock(self.features, self.features))

    def _forward(self, level, inp):
        up1 = self._modules['b1_' + str(level)](inp)
        low1 = F.avg_pool2d(inp, 2, stride=2)
        low1 = self._modules['b2_' + str(level)](low1)
        if level > 1:
            low2 = self._forward(level - 1, low1)
        else:
            low2 = self._modules['b2_plus_' + str(level)](low1)
        low3 = self._modules['b3_' + str(level)](low2)
        up2 = F.interpolate(low3, scale_factor=2, mode='nearest')
        return up1 + up2

    def forward(self, x):
        return self._forward(self.depth, x)


class FAN(nn.Module):
    """2DFAN4: 输入 (B,3,256,256) → 输出 (B,68,64,64) 热力图"""

    def __init__(self, num_modules=4):
        super(FAN, self).__init__()
        self.num_modules = num_modules
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = ConvBlock(64, 128)
        self.conv3 = ConvBlock(128, 128)
        self.conv4 = ConvBlock(128, 256)
        for hg_module in range(self.num_modules):
            self.add_module('m' + str(hg_module), HourGlass(1, 4, 256))
            self.add_module('top_m_' + str(hg_module), ConvBlock(256, 256))
            self.add_module('conv_last' + str(hg_module),
                            nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0))
            self.add_module('bn_end' + str(hg_module), nn.BatchNorm2d(256))
            self.add_module('l' + str(hg_module),
                            nn.Conv2d(256, 68, kernel_size=1, stride=1, padding=0))
            if hg_module < self.num_modules - 1:
                self.add_module('bl' + str(hg_module),
                                nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0))
                self.add_module('al' + str(hg_module),
                                nn.Conv2d(68, 256, kernel_size=1, stride=1, padding=0))

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), True)
        x = F.avg_pool2d(self.conv2(x), 2, stride=2)
        x = self.conv3(x)
        x = self.conv4(x)
        previous = x
        for i in range(self.num_modules):
            hg = self._modules['m' + str(i)](previous)
            ll = self._modules['top_m_' + str(i)](hg)
            ll = F.relu(self._modules['bn_end' + str(i)]
                        (self._modules['conv_last' + str(i)](ll)), True)
            tmp_out = self._modules['l' + str(i)](ll)
            if i < self.num_modules - 1:
                ll = self._modules['bl' + str(i)](ll)
                tmp_out_ = self._modules['al' + str(i)](tmp_out)
                previous = previous + ll + tmp_out_
        return tmp_out


class LandmarkDetector:
    """2DFAN4 关键点检测器。"""

    # 常量
    CROP_RESOLUTION = 256
    REFERENCE_SCALE = 195
    CENTER_Y_OFFSET = 0.12
    SCALE_FACTOR = 200.0

    def __init__(self, pth_path, device='cpu'):
        self.device = device
        self.model = FAN(num_modules=4)
        weights = torch.load(pth_path, map_location='cpu')
        self.model.load_state_dict(weights, strict=True)
        self.model = self.model.to(device).eval()

    @staticmethod
    def _transform_np(point, center, scale, resolution, invert=False):
        """仿射变换: heatmap坐标 ↔ 原图坐标"""
        _pt = np.ones(3)
        _pt[0] = point[0]
        _pt[1] = point[1]
        h = 200.0 * scale
        t = np.eye(3)
        t[0, 0] = resolution / h
        t[1, 1] = resolution / h
        t[0, 2] = resolution * (-center[0] / h + 0.5)
        t[1, 2] = resolution * (-center[1] / h + 0.5)
        if invert:
            t = np.ascontiguousarray(np.linalg.pinv(t))
        return np.dot(t, _pt)[0:2].astype(np.int32)

    def crop_face(self, image, center, scale):
        """仿射裁剪: 原图 → 256x256 人脸图"""
        resolution = self.CROP_RESOLUTION
        ul = self._transform_np(np.array([1, 1]), center, scale, resolution, True)
        br = self._transform_np(np.array([resolution, resolution]), center, scale, resolution, True)

        newDim = np.array([br[1] - ul[1], br[0] - ul[0], image.shape[2]], dtype=np.int32)
        newImg = np.zeros(newDim, dtype=np.uint8)
        ht, wd = image.shape[0], image.shape[1]
        newX = np.array([max(1, -ul[0] + 1), min(br[0], wd) - ul[0]], dtype=np.int32)
        newY = np.array([max(1, -ul[1] + 1), min(br[1], ht) - ul[1]], dtype=np.int32)
        oldX = np.array([max(1, ul[0] + 1), min(br[0], wd)], dtype=np.int32)
        oldY = np.array([max(1, ul[1] + 1), min(br[1], ht)], dtype=np.int32)

        newImg[newY[0] - 1:newY[1], newX[0] - 1:newX[1]
               ] = image[oldY[0] - 1:oldY[1], oldX[0] - 1:oldX[1], :]
        newImg = cv2.resize(newImg, (resolution, resolution), interpolation=cv2.INTER_LINEAR)
        return newImg

    def get_preds_fromhm(self, hm, center, scale):
        """热力图 → 原图坐标 (带亚像素偏移)"""
        B, C, H, W = hm.shape
        hm_reshape = hm.reshape(B, C, H * W)
        idx = np.argmax(hm_reshape, axis=-1)
        scores = np.take_along_axis(hm_reshape, np.expand_dims(idx, axis=-1), axis=-1).squeeze(-1)

        idx += 1
        preds = idx.repeat(2).reshape(B, C, 2).astype(np.float32)
        preds[:, :, 0] = (preds[:, :, 0] - 1) % W + 1
        preds[:, :, 1] = np.floor((preds[:, :, 1] - 1) / H) + 1

        # 亚像素偏移
        for i in range(B):
            for j in range(C):
                hm_ = hm[i, j, :]
                pX, pY = int(preds[i, j, 0]) - 1, int(preds[i, j, 1]) - 1
                if pX > 0 and pX < 63 and pY > 0 and pY < 63:
                    diff = np.array(
                        [hm_[pY, pX + 1] - hm_[pY, pX - 1],
                         hm_[pY + 1, pX] - hm_[pY - 1, pX]])
                    preds[i, j] += np.sign(diff) * 0.25

        preds -= 0.5

        # 映射回原图坐标
        preds_orig = np.zeros_like(preds)
        for i in range(B):
            for j in range(C):
                preds_orig[i, j] = self._transform_np(
                    preds[i, j], center, scale, H, True)

        return preds_orig.reshape(B, C, 2)

    @torch.no_grad()
    def detect(self, image, bbox):
        """从单个 bbox 检测 68 关键点。

        Args:
            image: 原图 (H, W, 3) BGR
            bbox: [x1, y1, x2, y2, score]

        Returns:
            landmarks: (68, 2) 原图坐标
        """
        x1, y1, x2, y2 = bbox[:4]
        # 计算 center/scale (与 face_alignment 一致)
        center = np.array([x2 - (x2 - x1) / 2.0, y2 - (y2 - y1) / 2.0])
        center[1] = center[1] - (y2 - y1) * self.CENTER_Y_OFFSET
        scale = (x2 - x1 + y2 - y1) / self.REFERENCE_SCALE

        # 裁剪 + 归一化
        cropped = self.crop_face(image, center, scale)
        inp = cropped.transpose(2, 0, 1).astype(np.float32) / 255.0
        inp = torch.from_numpy(inp).unsqueeze(0).to(self.device)

        # 推理
        hm = self.model(inp).cpu().numpy()

        # 后处理
        pts_img = self.get_preds_fromhm(hm, center, scale)
        return pts_img[0]  # (68, 2)


# ===================== 可视化 =====================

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


def draw_landmarks(img, bboxes, all_landmarks, radius=2):
    """在图上画人脸框 + 68 关键点。"""
    result = img.copy()
    h, w = result.shape[:2]

    for bbox, landmarks in zip(bboxes, all_landmarks):
        x1, y1, x2, y2, score = bbox[:5]
        cv2.rectangle(result, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(result, f'{score:.2f}', (int(x1), int(y1) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        for group_name, (indices, color) in LANDMARK_GROUPS.items():
            pts = [(int(landmarks[i, 0]), int(landmarks[i, 1])) for i in indices
                   if 0 <= int(landmarks[i, 0]) < w and 0 <= int(landmarks[i, 1]) < h]
            if len(pts) > 1 and group_name not in ('nose_bridge',):
                for j in range(len(pts) - 1):
                    cv2.line(result, pts[j], pts[j + 1], color, 1, cv2.LINE_AA)
            if group_name in ('left_eye', 'right_eye', 'outer_lip', 'inner_lip') and len(pts) > 1:
                cv2.line(result, pts[-1], pts[0], color, 1, cv2.LINE_AA)
            for pt in pts:
                cv2.circle(result, pt, radius, color, -1, cv2.LINE_AA)

    return result


# ===================== 主流程 =====================

def main():
    parser = argparse.ArgumentParser(description='SCRFD + 2DFAN4 人脸关键点检测流水线')
    parser.add_argument('--input', required=True, help='输入图片路径或目录')
    parser.add_argument('--output', default=None, help='输出图片路径 (单图)')
    parser.add_argument('--output-dir', default=None, help='输出目录 (批量)')

    # SCRFD 参数
    parser.add_argument('--scrfd-config',
                        default='/home/wangshuo/work/aiproject/insightface/detection/scrfd/configs/scrfd/scrfd_500m.py')
    parser.add_argument('--scrfd-weights',
                        default='/home/wangshuo/work/aiproject/insightface/detection/scrfd/work_dirs/scrfd_500m/epoch_40.pth')
    parser.add_argument('--det-thresh', type=float, default=0.5, help='人脸检测置信度阈值')
    parser.add_argument('--det-size', type=int, nargs=2, default=[640, 640], help='检测输入尺寸')

    # 2DFAN4 参数
    parser.add_argument('--fan-weights',
                        default='/home/wangshuo/work/aiproject/insightface/alignment/pfld68/2dfan4.pth')
    parser.add_argument('--radius', type=int, default=2, help='关键点绘制半径')

    # 通用参数
    parser.add_argument('--device', default='cpu', help='推理设备')
    parser.add_argument('--max-faces', type=int, default=0, help='最多检测人脸数 (0=不限)')

    args = parser.parse_args()

    # ===== 加载模型 =====
    print(f'[1/2] 加载 SCRFD 检测模型...')
    detector = SCRFDetector(args.scrfd_config, args.scrfd_weights,
                            device=args.device, input_size=tuple(args.det_size))
    print(f'       权重: {args.scrfd_weights}')

    print(f'[2/2] 加载 2DFAN4 关键点模型...')
    landmark_det = LandmarkDetector(args.fan_weights, device=args.device)
    print(f'       权重: {args.fan_weights}')

    # ===== 准备输入 =====
    input_path = args.input
    if os.path.isdir(input_path):
        exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        image_list = [os.path.join(input_path, f) for f in sorted(os.listdir(input_path))
                      if f.lower().endswith(exts)]
    elif os.path.isfile(input_path):
        image_list = [input_path]
    else:
        print(f'[ERROR] 路径不存在: {input_path}')
        return

    out_dir = args.output_dir or ('pipeline_results' if len(image_list) > 1 else None)

    # ===== 推理 =====
    for img_path in image_list:
        img = cv2.imread(img_path)
        if img is None:
            print(f'[ERROR] 无法读取: {img_path}')
            continue

        print(f'\n处理: {img_path}  ({img.shape[1]}x{img.shape[0]})')

        # Step 1: SCRFD 检测人脸
        bboxes = detector.detect(img, thresh=args.det_thresh)
        if len(bboxes) == 0:
            print(f'  未检测到人脸')
            continue

        if args.max_faces > 0 and len(bboxes) > args.max_faces:
            bboxes = bboxes[:args.max_faces]

        print(f'  检测到 {len(bboxes)} 张人脸')

        # Step 2: 2DFAN4 检测关键点
        all_landmarks = []
        for i, bbox in enumerate(bboxes):
            x1, y1, x2, y2, score = bbox[:5]
            print(f'    人脸 {i + 1}: ({int(x1)},{int(y1)})-({int(x2)},{int(y2)}), '
                  f'置信度={score:.3f}, 尺寸={int(x2-x1)}x{int(y2-y1)}')

            landmarks = landmark_det.detect(img, bbox)
            all_landmarks.append(landmarks)

        # Step 3: 可视化
        result = draw_landmarks(img, bboxes, all_landmarks, radius=args.radius)

        # 保存
        if len(image_list) == 1 and args.output:
            output_path = args.output
        else:
            d = out_dir or 'pipeline_results'
            os.makedirs(d, exist_ok=True)
            basename = os.path.splitext(os.path.basename(img_path))[0]
            output_path = os.path.join(d, f'{basename}_pipeline.jpg')
        cv2.imwrite(output_path, result)
        print(f'  保存: {output_path}')

    print('\n完成!')


if __name__ == '__main__':
    main()

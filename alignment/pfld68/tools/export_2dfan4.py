"""导出 2DFAN4 模型为独立 .pth 和 .onnx 文件，用于高通6125部署。

输出:
  1. 2dfan4.pth   - 纯 state_dict，可自行加载
  2. 2dfan4.onnx  - ONNX 格式，可直接用 SNPE/QNN 转换

模型规格:
  - 输入: (B, 3, 256, 256)  RGB, 归一化到 [0,1]
  - 输出: (B, 68, 64, 64)   68通道热力图
  - 后处理: argmax + 亚像素偏移 得到关键点坐标

用法:
  conda run -n scrfd python export_2dfan4.py [--output-dir DIR] [--onnx] [--verify]
"""
# 兼容旧版 PyTorch (<1.13)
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


# ========== 以下为独立的 FAN 模型定义，不依赖 face_alignment 库 ==========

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
                nn.BatchNorm2d(in_planes),
                nn.ReLU(True),
                nn.Conv2d(in_planes, out_planes,
                          kernel_size=1, stride=1, bias=False),
            )
        else:
            self.downsample = None

    def forward(self, x):
        residual = x
        out1 = self.bn1(x)
        out1 = F.relu(out1, True)
        out1 = self.conv1(out1)
        out2 = self.bn2(out1)
        out2 = F.relu(out2, True)
        out2 = self.conv2(out2)
        out3 = self.bn3(out2)
        out3 = F.relu(out3, True)
        out3 = self.conv3(out3)
        out3 = torch.cat((out1, out2, out3), 1)
        if self.downsample is not None:
            residual = self.downsample(residual)
        out3 += residual
        return out3


class HourGlass(nn.Module):
    def __init__(self, num_modules, depth, num_features):
        super(HourGlass, self).__init__()
        self.num_modules = num_modules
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
        up1 = inp
        up1 = self._modules['b1_' + str(level)](up1)
        low1 = F.avg_pool2d(inp, 2, stride=2)
        low1 = self._modules['b2_' + str(level)](low1)
        if level > 1:
            low2 = self._forward(level - 1, low1)
        else:
            low2 = low1
            low2 = self._modules['b2_plus_' + str(level)](low2)
        low3 = low2
        low3 = self._modules['b3_' + str(level)](low3)
        up2 = F.interpolate(low3, scale_factor=2, mode='nearest')
        return up1 + up2

    def forward(self, x):
        return self._forward(self.depth, x)


class FAN(nn.Module):
    """2DFAN4: 4 个 HourGlass 堆叠，输出 68 通道热力图。"""

    def __init__(self, num_modules=4):
        super(FAN, self).__init__()
        self.num_modules = num_modules

        # Base
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = ConvBlock(64, 128)
        self.conv3 = ConvBlock(128, 128)
        self.conv4 = ConvBlock(128, 256)

        # HourGlass stacking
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
            ll = hg
            ll = self._modules['top_m_' + str(i)](ll)
            ll = F.relu(self._modules['bn_end' + str(i)]
                        (self._modules['conv_last' + str(i)](ll)), True)
            tmp_out = self._modules['l' + str(i)](ll)

            if i < self.num_modules - 1:
                ll = self._modules['bl' + str(i)](ll)
                tmp_out_ = self._modules['al' + str(i)](tmp_out)
                previous = previous + ll + tmp_out_

        return tmp_out  # (B, 68, 64, 64)


# ========== 后处理函数 (高通平台 CPU 端实现) ==========

def transform_np(point, center, scale, resolution, invert=False):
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
    new_point = np.dot(t, _pt)[0:2]
    return new_point.astype(np.int32)


def get_preds_fromhm(hm, center=None, scale=None):
    """从热力图提取关键点坐标 (带亚像素偏移)。"""
    B, C, H, W = hm.shape
    hm_reshape = hm.reshape(B, C, H * W)
    idx = np.argmax(hm_reshape, axis=-1)
    scores = np.take_along_axis(hm_reshape, np.expand_dims(idx, axis=-1), axis=-1).squeeze(-1)

    idx += 1
    preds = idx.repeat(2).reshape(B, C, 2).astype(np.float32)
    preds[:, :, 0] = (preds[:, :, 0] - 1) % W + 1
    preds[:, :, 1] = np.floor((preds[:, :, 1] - 1) / H) + 1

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

    preds_orig = np.zeros_like(preds)
    if center is not None and scale is not None:
        for i in range(B):
            for j in range(C):
                preds_orig[i, j] = transform_np(
                    preds[i, j], center, scale, H, True)

    return preds, preds_orig, scores


def crop(image, center, scale, resolution=256.0):
    """仿射裁剪: 原图 → 256x256 face crop。"""
    _pt = torch.ones(3)
    ul = transform_np(np.array([1, 1]), center, scale, resolution, True)
    br = transform_np(np.array([resolution, resolution]), center, scale, resolution, True)

    if image.ndim > 2:
        newDim = np.array([br[1] - ul[1], br[0] - ul[0],
                           image.shape[2]], dtype=np.int32)
        newImg = np.zeros(newDim, dtype=np.uint8)
    else:
        newDim = np.array([br[1] - ul[1], br[0] - ul[0]], dtype=np.int32)
        newImg = np.zeros(newDim, dtype=np.uint8)

    ht = image.shape[0]
    wd = image.shape[1]
    newX = np.array([max(1, -ul[0] + 1), min(br[0], wd) - ul[0]], dtype=np.int32)
    newY = np.array([max(1, -ul[1] + 1), min(br[1], ht) - ul[1]], dtype=np.int32)
    oldX = np.array([max(1, ul[0] + 1), min(br[0], wd)], dtype=np.int32)
    oldY = np.array([max(1, ul[1] + 1), min(br[1], ht)], dtype=np.int32)

    import cv2
    newImg[newY[0] - 1:newY[1], newX[0] - 1:newX[1]
           ] = image[oldY[0] - 1:oldY[1], oldX[0] - 1:oldX[1], :]
    newImg = cv2.resize(newImg, dsize=(int(resolution), int(resolution)),
                        interpolation=cv2.INTER_LINEAR)
    return newImg


# ========== 主流程 ==========

def main():
    parser = argparse.ArgumentParser(description='导出 2DFAN4 模型')
    parser.add_argument('--output-dir',
                        default='/home/wangshuo/work/aiproject/insightface/alignment/pfld68',
                        help='输出目录')
    parser.add_argument('--onnx', action='store_true', help='同时导出 ONNX 格式')
    parser.add_argument('--opset', type=int, default=11, help='ONNX opset 版本')
    parser.add_argument('--verify', action='store_true', help='验证导出模型与原始模型一致性')
    args = parser.parse_args()

    # 权重路径
    weights_path = os.path.expanduser(
        '~/.cache/torch/hub/checkpoints/2DFAN4-11f355bf06.pth.tar')
    if not os.path.exists(weights_path):
        print(f'[ERROR] 权重文件不存在: {weights_path}')
        print('请先运行 visualize_landmarks.py 下载权重')
        return

    # 创建模型 & 加载权重
    print('创建 FAN 模型 (4 HourGlass modules)...')
    model = FAN(num_modules=4)
    weights = torch.load(weights_path, map_location='cpu')
    model.load_state_dict(weights, strict=True)
    print(f'[OK] 权重加载成功: {weights_path}')
    model.eval()

    # 导出 PTH
    os.makedirs(args.output_dir, exist_ok=True)
    pth_path = os.path.join(args.output_dir, '2dfan4.pth')
    torch.save(model.state_dict(), pth_path)
    size_mb = os.path.getsize(pth_path) / 1024 / 1024
    print(f'[OK] PTH 导出成功: {pth_path} ({size_mb:.1f} MB)')

    # 导出 ONNX
    if args.onnx:
        onnx_path = os.path.join(args.output_dir, '2dfan4.onnx')
        dummy = torch.randn(1, 3, 256, 256)
        torch.onnx.export(
            model, dummy, onnx_path,
            opset_version=args.opset,
            input_names=['input'],
            output_names=['heatmap'],
            dynamic_axes={'input': {0: 'batch'}, 'heatmap': {0: 'batch'}}
        )
        size_mb = os.path.getsize(onnx_path) / 1024 / 1024
        print(f'[OK] ONNX 导出成功: {onnx_path} ({size_mb:.1f} MB)')

    # 验证
    if args.verify:
        import cv2
        import face_alignment

        LandmarksType = face_alignment.LandmarksType
        lt_2d = getattr(LandmarksType, 'TWO_D', None) or getattr(LandmarksType, '_2D')
        fa = face_alignment.FaceAlignment(lt_2d, device='cpu', face_detector='blazeface')

        test_imgs = [
            '/home/wangshuo/work/aiproject/insightface/alignment/pfld68/result.jpg',
            '/home/wangshuo/work/aiproject/insightface/alignment/pfld68/result2.jpg',
        ]

        for img_path in test_imgs:
            if not os.path.exists(img_path):
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue

            preds_orig = fa.get_landmarks(img)
            if not preds_orig:
                print(f'[WARN] 未检测到人脸: {img_path}')
                continue

            # 用导出模型
            detected_faces = fa.face_detector.detect_from_image(img.copy())
            d = detected_faces[0]
            center = np.array([d[2] - (d[2] - d[0]) / 2.0, d[3] - (d[3] - d[1]) / 2.0])
            center[1] = center[1] - (d[3] - d[1]) * 0.12
            scale = (d[2] - d[0] + d[3] - d[1]) / 195.0

            cropped = crop(img, center, scale).transpose((2, 0, 1)).astype(np.float32) / 255.0
            inp = torch.from_numpy(cropped).unsqueeze(0)

            with torch.no_grad():
                hm = model(inp)
            hm_np = hm.numpy()
            _, pts_img, _ = get_preds_fromhm(hm_np, center, scale)
            pts_img = pts_img.reshape(68, 2)

            orig_pts = preds_orig[0][:, :2]
            diff = np.abs(pts_img - orig_pts)
            print(f'  {os.path.basename(img_path)}: '
                  f'平均偏差={diff.mean():.2f}px, 最大偏差={diff.max():.2f}px '
                  f'{"OK" if diff.max() < 2.0 else "FAIL"}')

    # 部署信息
    print('\n' + '=' * 60)
    print('部署信息 (高通6125 SNPE/QNN):')
    print('=' * 60)
    print('  模型: 2DFAN4')
    print('  输入: (B, 3, 256, 256)  float32, RGB, 值域 [0,1]')
    print('  输出: (B, 68, 64, 64)   float32, 68通道热力图')
    print('')
    print('  前处理 (CPU):')
    print('    1. SCRFD 检测人脸 → bbox')
    print('    2. center = bbox中心Y偏移-12%')
    print('    3. scale = (w+h) / 195')
    print('    4. 仿射裁剪 crop → 256x256')
    print('    5. /255.0, HWC→CHW')
    print('')
    print('  后处理 (CPU):')
    print('    1. argmax 每通道找最大值位置')
    print('    2. 亚像素偏移: sign(diff)*0.25')
    print('    3. 仿射逆变换: 64x64 → 原图坐标')
    print('')
    print('  ONNX→DLC 转换:')
    print('    snpe-onnx-to-dlc -i 2dfan4.onnx -o 2dfan4.dlc')
    print('=' * 60)


if __name__ == '__main__':
    main()

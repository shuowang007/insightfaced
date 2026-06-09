"""
SCRFD (PTH) + MobileNetV3 (PTH) 人脸检测+特征提取 端到端推理脚本

功能:
1. SCRFD PTH 模型检测人脸框 + 5点关键点
2. 仿射对齐裁剪人脸
3. MobileNetV3 PTH 模型提取特征向量
4. 计算两人脸的余弦相似度
5. 导出识别结果图片

与 scrfd_arcface_pipeline.py 的区别:
- SCRFD 使用 PTH 模型 (mmdet), 不依赖 ONNX
- 全部用 PyTorch 推理, 方便训练和调试

用法:
    # 单图检测+特征提取
    python tools/scrfd_mobilenetv3_pipeline.py \
        --det_config ../../detection/scrfd/configs/scrfd/scrfd_500m.py \
        --det_ckpt ../../detection/scrfd/work_dirs/scrfd_500m/epoch_40.pth \
        --rec_ckpt work_dirs/mobilenetv3_1.0x_512d/best_model.pth \
        --input test.jpg

    # 比较两张人脸
    python tools/scrfd_mobilenetv3_pipeline.py \
        --det_config ../../detection/scrfd/configs/scrfd/scrfd_500m.py \
        --det_ckpt ../../detection/scrfd/work_dirs/scrfd_500m/epoch_40.pth \
        --rec_ckpt work_dirs/mobilenetv3_1.0x_512d/best_model.pth \
        --input img1.jpg --compare img2.jpg

    # 批量处理
    python tools/scrfd_mobilenetv3_pipeline.py \
        --det_config ../../detection/scrfd/configs/scrfd/scrfd_500m.py \
        --det_ckpt ../../detection/scrfd/work_dirs/scrfd_500m/epoch_40.pth \
        --rec_ckpt work_dirs/mobilenetv3_1.0x_512d/best_model.pth \
        --input_dir /path/to/images

    # 摄像头实时
    python tools/scrfd_mobilenetv3_pipeline.py \
        --det_config ../../detection/scrfd/configs/scrfd/scrfd_500m.py \
        --det_ckpt ../../detection/scrfd/work_dirs/scrfd_500m/epoch_40.pth \
        --rec_ckpt work_dirs/mobilenetv3_1.0x_512d/best_model.pth \
        --camera 0
"""

import os
import sys
import argparse
import time
import numpy as np
import cv2
import torch

# 路径设置
SCRFD_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..', 'detection', 'scrfd'))
INSIGHTFACE_ROOT = os.path.abspath(os.path.join(
    os.path.dirname(__file__), '..', '..', '..'))

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, SCRFD_ROOT)

from models.mobilenetv3_arcface import build_mobilenetv3_arcface


# ─── 人脸对齐 ────────────────────────────────────────────────────────────────

def estimate_norm(lmk, image_size=112):
    """估计仿射变换矩阵 (5点对齐)"""
    arcface_dst = np.array([
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ], dtype=np.float32)

    if image_size != 112:
        arcface_dst = arcface_dst * (image_size / 112.0)

    assert lmk.shape == (5, 2)
    tform = cv2.estimateAffinePartial2D(lmk, arcface_dst, method=cv2.LMEDS)[0]
    return tform


def align_face(img, kps, image_size=112):
    """使用5点关键点对齐人脸"""
    M = estimate_norm(kps, image_size)
    aligned = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
    return aligned


# ─── SCRFD PTH 检测器 ────────────────────────────────────────────────────────

class SCRFDPTHDetector:
    """
    基于 mmdet 的 SCRFD PTH 检测器

    参考 detection/scrfd/tools/detect_face.py
    """

    def __init__(self, config_path, checkpoint_path, device='cpu', input_size=(640, 640)):
        from mmcv import Config
        from mmcv.runner import load_checkpoint
        from mmdet.models import build_detector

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

        if device != 'cpu' and torch.cuda.is_available():
            model = model.cuda()

        self.model = model
        self.use_kps = cfg.model.bbox_head.get('use_kps', False)
        print(f"[SCRFD-PTH] Loaded from {checkpoint_path}, use_kps={self.use_kps}")

    def _preprocess(self, img):
        """预处理图像"""
        h, w = img.shape[:2]
        target_h, target_w = self.input_size
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(img, (new_w, new_h))
        padded = np.full((target_h, target_w, 3), 127.5, dtype=np.float32)
        padded[:new_h, :new_w, :] = resized.astype(np.float32)
        blob = (padded - 127.5) / 128.0
        blob = blob.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
        return blob, scale

    @torch.no_grad()
    def detect(self, img, thresh=0.5, nms_thresh=0.45):
        """
        检测人脸

        Args:
            img: BGR 图像
            thresh: 检测阈值
            nms_thresh: NMS 阈值

        Returns:
            bboxes: (N, 5) [x1, y1, x2, y2, score]
            kpss: (N, 5, 2) 关键点 (如无则为 None)
        """
        blob, scale = self._preprocess(img)
        tensor = torch.from_numpy(blob).to(self.device)

        img_metas = [{
            'ori_shape': (self.input_size[0], self.input_size[1], 3),
            'img_shape': (self.input_size[0], self.input_size[1], 3),
            'pad_shape': (self.input_size[0], self.input_size[1], 3),
            'scale_factor': np.array([1.0, 1.0, 1.0, 1.0])
        }]

        raw_output = self.model.simple_test(tensor, img_metas, rescale=False)

        if not raw_output or len(raw_output) == 0 or len(raw_output[0]) == 0:
            return np.zeros((0, 5)), None

        bboxes = raw_output[0][0]
        if bboxes.shape[0] == 0:
            return np.zeros((0, 5)), None

        keep = bboxes[:, 4] >= thresh
        bboxes = bboxes[keep]

        if bboxes.shape[0] == 0:
            return np.zeros((0, 5)), None

        # 还原到原始图像尺度
        bboxes[:, 0] /= scale
        bboxes[:, 1] /= scale
        bboxes[:, 2] /= scale
        bboxes[:, 3] /= scale

        # SCRFD 500m 不含关键点, 返回 None
        # 如需关键点, 使用 scrfd_2.5g_bnkps 等带 kps 的配置
        kpss = None

        return bboxes, kpss


# ─── SCRFD ONNX 检测器 (兼容旧方式) ─────────────────────────────────────────

class SCRFDONNXDetector:
    """基于 insightface 的 SCRFD ONNX 检测器, 支持 5 点关键点"""

    def __init__(self, model_path, device='cpu', input_size=(640, 640)):
        sys.path.insert(0, os.path.join(INSIGHTFACE_ROOT, 'python-package'))
        from insightface.model_zoo import get_model as get_insightface_model

        self.detector = get_insightface_model(model_path)
        self.detector.prepare(ctx_id=-1 if device == 'cpu' else 0, input_size=input_size)
        self.input_size = input_size
        print(f"[SCRFD-ONNX] Loaded from {model_path}")

    def detect(self, img, thresh=0.5, nms_thresh=0.45):
        bboxes, kpss = self.detector.detect(img, input_size=self.input_size, max_num=0)
        if bboxes is None or bboxes.shape[0] == 0:
            return np.zeros((0, 5)), None
        return bboxes, kpss


# ─── MobileNetV3 特征提取器 ──────────────────────────────────────────────────

class MobileNetV3Extractor:
    """MobileNetV3 PTH 特征提取器"""

    def __init__(self, ckpt_path, embedding_size=512, width_mult=1.0,
                 input_size=112, device='cpu'):
        self.device = torch.device(device) if torch.cuda.is_available() and device != 'cpu' else torch.device('cpu')
        self.input_size = input_size

        self.model = build_mobilenetv3_arcface(
            embedding_size=embedding_size,
            num_classes=1,
            input_size=input_size,
            width_mult=width_mult,
        ).to(self.device)

        checkpoint = torch.load(ckpt_path, map_location=self.device)
        state_dict = checkpoint.get('state_dict', checkpoint)

        has_backbone_prefix = any(k.startswith('backbone.') for k in state_dict)
        has_features_prefix = any(k.startswith('features.') for k in state_dict)

        if has_backbone_prefix:
            # ArcFace 训练后的权重
            model_state = self.model.state_dict()
            loaded_keys = []
            for k, v in state_dict.items():
                if k in model_state and model_state[k].shape == v.shape:
                    model_state[k] = v
                    loaded_keys.append(k)
            self.model.load_state_dict(model_state)
            print(f"[MobileNetV3] Loaded {len(loaded_keys)}/{len(model_state)} params from {ckpt_path}")
        elif has_features_prefix:
            # torchvision 预训练权重
            self._load_torchvision_weights(state_dict)
        else:
            print(f"[MobileNetV3] WARNING: Unknown weight format in {ckpt_path}")

        self.model.eval()

    def _load_torchvision_weights(self, state_dict):
        """加载 torchvision 预训练权重"""
        our_state = self.model.backbone.state_dict()
        mapped = {}
        for k, v in state_dict.items():
            if k.startswith('features.'):
                if k in our_state and our_state[k].shape == v.shape:
                    mapped[k] = v
                elif k in our_state and len(v.shape) == 2 and len(our_state[k].shape) == 4:
                    if v.shape == our_state[k].shape[:2]:
                        mapped[k] = v.unsqueeze(-1).unsqueeze(-1)
        last_feat_prefix = f'features.{len(self.model.backbone.features) - 1}.'
        for k, v in state_dict.items():
            if k.startswith('conv.'):
                new_k = last_feat_prefix + k[len('conv.'):]
                if new_k in our_state and our_state[new_k].shape == v.shape:
                    mapped[new_k] = v
        our_state.update(mapped)
        self.model.backbone.load_state_dict(our_state)
        print(f"[MobileNetV3] Loaded {len(mapped)}/{len(our_state)} backbone params from torchvision pretrained")

    def get_feat(self, face_img):
        """
        提取人脸特征

        Args:
            face_img: (112, 112, 3) BGR 对齐后的人脸

        Returns:
            feat: (embedding_size,) 归一化特征向量
        """
        rgb = face_img[:, :, ::-1].astype(np.float32)
        rgb = (rgb - 127.5) / 128.0
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        with torch.no_grad():
            _, embedding = self.model(tensor)

        return embedding.cpu().numpy().flatten()


# ─── 端到端流水线 ────────────────────────────────────────────────────────────

class FacePipeline:
    """
    SCRFD 检测 + MobileNetV3 特征提取 端到端流水线
    支持 PTH 和 ONNX 两种 SCRFD 后端
    """

    def __init__(self, det_config=None, det_ckpt=None, det_onnx=None,
                 rec_ckpt=None, embedding_size=512, width_mult=1.0,
                 det_size=(640, 640), device='cpu'):
        # 检测器
        if det_onnx and os.path.exists(det_onnx):
            self.detector = SCRFDONNXDetector(det_onnx, device=device, input_size=det_size)
            self.use_kps = True
        elif det_config and det_ckpt:
            self.detector = SCRFDPTHDetector(det_config, det_ckpt, device=device, input_size=det_size)
            # SCRFD 500m PTH 不含关键点
            self.use_kps = False
        else:
            raise ValueError("Must provide det_config+det_ckpt (PTH) or det_onnx (ONNX)")

        # 特征提取器
        if rec_ckpt:
            self.extractor = MobileNetV3Extractor(
                ckpt_path=rec_ckpt,
                embedding_size=embedding_size,
                width_mult=width_mult,
                device=device,
            )
        else:
            raise ValueError("Must provide rec_ckpt for MobileNetV3")

        self.det_size = det_size
        self.embedding_size = embedding_size

    def process(self, img, det_thresh=0.5):
        """
        处理单张图像

        Returns:
            faces: list of dict
        """
        bboxes, kpss = self.detector.detect(img, thresh=det_thresh)

        results = []
        for i in range(bboxes.shape[0]):
            bbox = bboxes[i]
            score = bbox[4] if len(bbox) > 4 else 0

            kps = kpss[i] if kpss is not None else None

            # 对齐
            if kps is not None:
                aligned = align_face(img, kps, image_size=112)
            else:
                # 无关键点时, 居中裁剪
                x1, y1, x2, y2 = bbox[:4].astype(int)
                face = img[y1:y2, x1:x2]
                if face.size > 0:
                    h, w = face.shape[:2]
                    size = min(h, w)
                    cy, cx = h // 2, w // 2
                    aligned = cv2.resize(
                        face[cy - size // 2:cy + size // 2, cx - size // 2:cx + size // 2],
                        (112, 112))
                else:
                    continue

            # 特征提取
            feat = self.extractor.get_feat(aligned)

            results.append({
                'bbox': bbox[:4].astype(int),
                'score': float(score),
                'kps': kps,
                'embedding': feat,
                'aligned_face': aligned,
            })

        return results

    @staticmethod
    def compute_similarity(feat1, feat2):
        """计算余弦相似度"""
        return float(np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-10))


# ─── 可视化 ──────────────────────────────────────────────────────────────────

def draw_results(img, faces, output_path=None):
    """在图像上绘制检测结果和特征信息"""
    vis = img.copy()

    for i, face in enumerate(faces):
        bbox = face['bbox']
        score = face['score']
        x1, y1, x2, y2 = bbox

        # 人脸框
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 置信度
        cv2.putText(vis, f"Face{i}: {score:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 关键点
        if face['kps'] is not None:
            for kp in face['kps']:
                kp = kp.astype(int)
                cv2.circle(vis, tuple(kp), 2, (0, 0, 255), 2)

        # 特征维度
        emb = face['embedding']
        cv2.putText(vis, f"emb:{emb.shape[0]}d norm:{np.linalg.norm(emb):.3f}",
                    (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    # 汇总信息
    cv2.putText(vis, f"Faces: {len(faces)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    if output_path:
        cv2.imwrite(output_path, vis)
        print(f"Result saved to {output_path}")

    return vis


def draw_comparison(img1, img2, faces1, faces2, sim, is_same, sim_thresh, output_path=None):
    """绘制两张图的比较结果"""
    vis1 = draw_results(img1, faces1)
    vis2 = draw_results(img2, faces2)

    h1, w1 = vis1.shape[:2]
    h2, w2 = vis2.shape[:2]
    h = max(h1, h2)
    canvas = np.zeros((h + 60, w1 + w2 + 10, 3), dtype=np.uint8)
    canvas[:h1, :w1] = vis1
    canvas[:h2, w1 + 10:] = vis2

    # 底部相似度信息
    color = (0, 255, 0) if is_same else (0, 0, 255)
    label = "SAME PERSON" if is_same else "DIFFERENT PERSON"
    cv2.putText(canvas, f"Similarity: {sim:.4f}  (threshold={sim_thresh})",
                (10, h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(canvas, label, (10, h + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    if output_path:
        cv2.imwrite(output_path, canvas)
        print(f"Comparison saved to {output_path}")

    return canvas


# ─── 主函数 ──────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='SCRFD(PTH) + MobileNetV3(PTH) Face Pipeline')

    # 输入
    parser.add_argument('--input', type=str, default=None, help='输入图像路径')
    parser.add_argument('--compare', type=str, default=None, help='比较人脸图像路径')
    parser.add_argument('--input_dir', type=str, default=None, help='批量处理目录')
    parser.add_argument('--camera', type=int, default=None, help='摄像头 ID')

    # SCRFD 检测模型 (PTH 方式)
    parser.add_argument('--det_config', type=str,
                        default=os.path.join(SCRFD_ROOT, 'configs/scrfd/scrfd_500m.py'),
                        help='SCRFD mmdet config 路径')
    parser.add_argument('--det_ckpt', type=str,
                        default=os.path.join(SCRFD_ROOT, 'work_dirs/scrfd_500m/epoch_40.pth'),
                        help='SCRFD PTH checkpoint 路径')

    # SCRFD 检测模型 (ONNX 方式, 可选, 优先使用 PTH)
    parser.add_argument('--det_onnx', type=str, default=None,
                        help='SCRFD ONNX 模型路径 (如有则使用 ONNX, 支持关键点)')

    # MobileNetV3 特征提取模型
    parser.add_argument('--rec_ckpt', type=str, required=True,
                        help='MobileNetV3 PTH checkpoint 路径')

    # 参数
    parser.add_argument('--embedding_size', type=int, default=512, help='特征维度')
    parser.add_argument('--width_mult', type=float, default=1.0, help='宽度乘子')
    parser.add_argument('--det_size', type=int, nargs=2, default=[640, 640], help='检测输入尺寸')
    parser.add_argument('--det_thresh', type=float, default=0.5, help='检测阈值')
    parser.add_argument('--sim_thresh', type=float, default=0.4, help='人脸相似度阈值')
    parser.add_argument('--device', type=str, default='cpu', help='推理设备')

    # 输出
    parser.add_argument('--output_dir', type=str, default='pipeline_results', help='输出目录')
    parser.add_argument('--no_display', action='store_true', help='不显示结果')

    return parser.parse_args()


def main():
    args = parse_args()

    # 初始化流水线
    pipeline = FacePipeline(
        det_config=args.det_config,
        det_ckpt=args.det_ckpt,
        det_onnx=args.det_onnx,
        rec_ckpt=args.rec_ckpt,
        embedding_size=args.embedding_size,
        width_mult=args.width_mult,
        det_size=tuple(args.det_size),
        device=args.device,
    )

    os.makedirs(args.output_dir, exist_ok=True)

    # ── 单图 / 比较 ──
    if args.camera is None and args.input_dir is None:
        if args.input is None:
            print("Please specify --input, --input_dir, or --camera")
            return

        img = cv2.imread(args.input)
        if img is None:
            print(f"Error: Cannot read {args.input}")
            return

        t0 = time.time()
        faces = pipeline.process(img, det_thresh=args.det_thresh)
        t1 = time.time()
        print(f"\nDetected {len(faces)} face(s) in {(t1 - t0) * 1000:.1f}ms")

        for i, face in enumerate(faces):
            print(f"  Face {i}: bbox={face['bbox']}, score={face['score']:.3f}, "
                  f"emb_dim={face['embedding'].shape[0]}, "
                  f"emb_norm={np.linalg.norm(face['embedding']):.4f}")

        basename = os.path.splitext(os.path.basename(args.input))[0]

        # 比较
        if args.compare:
            img2 = cv2.imread(args.compare)
            if img2 is None:
                print(f"Error: Cannot read {args.compare}")
                return

            faces2 = pipeline.process(img2, det_thresh=args.det_thresh)
            if len(faces) > 0 and len(faces2) > 0:
                sim = FacePipeline.compute_similarity(faces[0]['embedding'], faces2[0]['embedding'])
                is_same = sim > args.sim_thresh

                print(f"\nSimilarity: {sim:.4f} (threshold={args.sim_thresh})")
                print(f"Result: {'SAME PERSON' if is_same else 'DIFFERENT PERSON'}")

                out_path = os.path.join(args.output_dir, f'{basename}_comparison.jpg')
                draw_comparison(img, img2, faces, faces2, sim, is_same, args.sim_thresh, out_path)
            else:
                print("No faces detected in one or both images")
            return

        # 单图结果
        out_path = os.path.join(args.output_dir, f'{basename}_result.jpg')
        draw_results(img, faces, out_path)

        # 保存对齐后的人脸
        for i, face in enumerate(faces):
            face_path = os.path.join(args.output_dir, f'{basename}_face{i}.jpg')
            cv2.imwrite(face_path, face['aligned_face'])

    # ── 批量处理 ──
    elif args.input_dir:
        img_exts = ('.jpg', '.jpeg', '.png', '.bmp')
        for fname in sorted(os.listdir(args.input_dir)):
            if not fname.lower().endswith(img_exts):
                continue
            fpath = os.path.join(args.input_dir, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue

            faces = pipeline.process(img, det_thresh=args.det_thresh)
            basename = os.path.splitext(fname)[0]
            out_path = os.path.join(args.output_dir, f'{basename}_result.jpg')
            draw_results(img, faces, out_path)
            print(f"  {fname}: {len(faces)} faces")

        print(f"\nBatch processing done, results in {args.output_dir}")

    # ── 摄像头实时 ──
    elif args.camera is not None:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            print(f"Error: Cannot open camera {args.camera}")
            return

        print("Press 'q' to quit")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            faces = pipeline.process(frame, det_thresh=args.det_thresh)
            vis = draw_results(frame, faces)

            cv2.imshow('SCRFD + MobileNetV3', vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

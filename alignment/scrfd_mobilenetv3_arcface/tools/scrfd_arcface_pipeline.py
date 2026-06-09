"""
SCRFD 人脸检测 + MobileNetV3-Large 人脸特征提取 端到端流水线

功能:
1. SCRFD 检测人脸框和5点关键点
2. 仿射对齐裁剪人脸
3. MobileNetV3-Large 提取 128/256/512维 特征向量
4. 计算两人脸的余弦相似度
5. 支持 ONNX 推理和 PyTorch 推理
6. 可视化结果

用法:
    # 使用 PyTorch 模型
    python tools/scrfd_arcface_pipeline.py \
        --det_model det_10g.onnx \
        --rec_ckpt work_dirs/mobilenetv3_1.0x_512d/best_model.pth \
        --input test.jpg

    # 使用 ONNX 模型
    python tools/scrfd_arcface_pipeline.py \
        --det_model det_10g.onnx \
        --rec_onnx mobilenetv3large_arcface.onnx \
        --input test.jpg

    # 比较两张人脸
    python tools/scrfd_arcface_pipeline.py \
        --input img1.jpg \
        --compare img2.jpg \
        --det_model det_10g.onnx \
        --rec_ckpt best_model.pth

    # 摄像头实时检测
    python tools/scrfd_arcface_pipeline.py \
        --det_model det_10g.onnx \
        --rec_ckpt best_model.pth \
        --camera 0

    # 均衡配置 (推荐QCS6125部署)
    python tools/scrfd_arcface_pipeline.py \
        --det_model det_10g.onnx \
        --rec_ckpt best_model.pth \
        --embedding_size 256 \
        --width_mult 0.75 \
        --input test.jpg
"""

import os
import sys
import argparse
import time
import numpy as np
import cv2

# 添加 insightface 路径
INSIGHTFACE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(INSIGHTFACE_ROOT, 'python-package'))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from insightface.model_zoo import get_model as get_insightface_model
from models.mobilenetv3_arcface import build_mobilenetv3_arcface


# ─── 人脸对齐 ─────────────────────────────────────────────────────────────────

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
    dst = arcface_dst
    tform = cv2.estimateAffinePartial2D(lmk, dst, method=cv2.LMEDS)[0]
    return tform


def align_face(img, kps, image_size=112):
    """
    使用5点关键点对齐人脸

    Args:
        img: 原始图像 (H, W, 3) BGR
        kps: (5, 2) 5个关键点 [left_eye, right_eye, nose, left_mouth, right_mouth]
        image_size: 对齐后尺寸

    Returns:
        aligned_face: (image_size, image_size, 3) BGR 对齐后的人脸
    """
    M = estimate_norm(kps, image_size)
    aligned = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
    return aligned


# ─── MobileNetV3 特征提取器 ──────────────────────────────────────────────────

class MobileNetV3FeatureExtractor:
    """MobileNetV3-Large 人脸特征提取器, 支持 PyTorch 和 ONNX 两种推理方式"""

    def __init__(self, model_path: str = None, onnx_path: str = None,
                 embedding_size: int = 512, input_size: int = 112,
                 width_mult: float = 1.0, device: str = 'cpu'):
        """
        Args:
            model_path: PyTorch checkpoint 路径 (.pth)
            onnx_path: ONNX 模型路径 (.onnx)
            embedding_size: 特征维度
            input_size: 输入尺寸
            width_mult: 宽度乘子
            device: 推理设备
        """
        self.device = torch.device(device) if torch.cuda.is_available() and device != 'cpu' else torch.device('cpu')
        self.input_size = input_size
        self.embedding_size = embedding_size

        if onnx_path and os.path.exists(onnx_path):
            self._init_onnx(onnx_path)
        elif model_path and os.path.exists(model_path):
            self._init_pytorch(model_path, embedding_size, input_size, width_mult)
        else:
            raise FileNotFoundError(
                f"Model file not found. Tried:\n"
                f"  ONNX: {onnx_path}\n"
                f"  PyTorch: {model_path}\n"
                f"Please provide a valid model path."
            )

    def _init_onnx(self, onnx_path: str):
        """初始化 ONNX 推理"""
        import onnxruntime
        self.mode = 'onnx'
        self.session = onnxruntime.InferenceSession(onnx_path, None)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_size = input_shape[2] if isinstance(input_shape[2], int) else 112
        print(f"[ONNX] Loaded model from {onnx_path}, input_size={self.input_size}")

    def _init_pytorch(self, model_path: str, embedding_size: int,
                      input_size: int, width_mult: float):
        """初始化 PyTorch 推理"""
        self.mode = 'pytorch'
        self.model = build_mobilenetv3_arcface(
            embedding_size=embedding_size,
            num_classes=1,  # 推理时不需要分类头
            input_size=input_size,
            width_mult=width_mult,
        ).to(self.device)

        # 加载权重
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # 过滤掉不匹配的 key (如 arcface head)
        model_state = self.model.state_dict()
        loaded_keys = []
        for k, v in state_dict.items():
            if k in model_state and model_state[k].shape == v.shape:
                model_state[k] = v
                loaded_keys.append(k)

        self.model.load_state_dict(model_state)
        self.model.eval()
        print(f"[PyTorch] Loaded {len(loaded_keys)}/{len(model_state)} parameters from {model_path}")

    def get_feat(self, face_img: np.ndarray) -> np.ndarray:
        """
        提取单张人脸特征

        Args:
            face_img: (112, 112, 3) BGR 对齐后的人脸图像

        Returns:
            feat: (embedding_size,) 归一化特征向量
        """
        if self.mode == 'onnx':
            return self._get_feat_onnx(face_img)
        else:
            return self._get_feat_pytorch(face_img)

    def _get_feat_onnx(self, face_img: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            face_img, 1.0 / 128.0, (self.input_size, self.input_size),
            (127.5, 127.5, 127.5), swapRB=True
        )
        feat = self.session.run([self.output_name], {self.input_name: blob})[0]
        feat = feat.flatten()
        feat = feat / (np.linalg.norm(feat) + 1e-10)
        return feat

    def _get_feat_pytorch(self, face_img: np.ndarray) -> np.ndarray:
        import torch
        img = face_img[:, :, ::-1].astype(np.float32)  # BGR -> RGB
        img = (img - 127.5) / 128.0
        img = img.transpose(2, 0, 1)  # HWC -> CHW
        img = torch.from_numpy(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            _, feat = self.model(img)
        feat = feat.cpu().numpy().flatten()
        return feat


# ─── 端到端流水线 ─────────────────────────────────────────────────────────────

class FacePipeline:
    """
    SCRFD 检测 + MobileNetV3 特征提取 端到端流水线

    流程: 图像 -> SCRFD 检测人脸 -> 5点对齐 -> MobileNetV3 提取特征
    """

    def __init__(self, det_model_path: str, rec_model_path: str = None,
                 rec_onnx_path: str = None, embedding_size: int = 512,
                 det_size: tuple = (640, 640), width_mult: float = 1.0,
                 device: str = 'cpu'):
        """
        Args:
            det_model_path: SCRFD 检测模型 ONNX 路径
            rec_model_path: MobileNetV3 特征提取 PyTorch checkpoint 路径
            rec_onnx_path: MobileNetV3 特征提取 ONNX 路径
            embedding_size: 特征维度
            det_size: 检测输入尺寸
            width_mult: 宽度乘子
            device: 推理设备
        """
        # 初始化检测器
        self.detector = get_insightface_model(det_model_path)
        self.detector.prepare(ctx_id=-1 if device == 'cpu' else 0, input_size=det_size)
        self.det_size = det_size

        # 初始化特征提取器
        self.extractor = MobileNetV3FeatureExtractor(
            model_path=rec_model_path,
            onnx_path=rec_onnx_path,
            embedding_size=embedding_size,
            width_mult=width_mult,
            device=device,
        )

        print(f"[Pipeline] SCRFD det_size={det_size}, MobileNetV3 width={width_mult}, embedding_size={embedding_size}")

    def process(self, img: np.ndarray, det_thresh: float = 0.5) -> list:
        """
        处理单张图像

        Args:
            img: (H, W, 3) BGR 图像
            det_thresh: 检测阈值

        Returns:
            faces: list of dict, 每个 dict 包含:
                - bbox: [x1, y1, x2, y2]
                - score: 检测置信度
                - kps: (5, 2) 关键点
                - embedding: (embedding_size,) 特征向量
                - aligned_face: (112, 112, 3) 对齐后的人脸
        """
        # 检测
        bboxes, kpss = self.detector.detect(img, input_size=self.det_size, max_num=0)

        results = []
        for i in range(bboxes.shape[0]):
            bbox = bboxes[i]
            score = bbox[4]
            if score < det_thresh:
                continue

            kps = kpss[i] if kpss is not None else None

            # 对齐
            aligned = align_face(img, kps, image_size=112)

            # 特征提取
            feat = self.extractor.get_feat(aligned)

            results.append({
                'bbox': bbox[:4].astype(np.int32),
                'score': float(score),
                'kps': kps,
                'embedding': feat,
                'aligned_face': aligned,
            })

        return results

    @staticmethod
    def compute_similarity(feat1: np.ndarray, feat2: np.ndarray) -> float:
        """计算余弦相似度"""
        return float(np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-10))


# ─── 可视化 ───────────────────────────────────────────────────────────────────

def draw_results(img, faces, show_kps=True, show_emb_info=True):
    """在图像上绘制检测结果和特征信息"""
    vis = img.copy()
    for i, face in enumerate(faces):
        bbox = face['bbox']
        score = face['score']

        # 人脸框
        cv2.rectangle(vis, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

        # 置信度
        cv2.putText(vis, f"{score:.2f}", (bbox[0], bbox[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 关键点
        if show_kps and face['kps'] is not None:
            for kp in face['kps']:
                kp = kp.astype(np.int32)
                cv2.circle(vis, tuple(kp), 2, (0, 0, 255), 2)

        # 特征维度信息
        if show_emb_info:
            emb = face['embedding']
            cv2.putText(vis, f"emb:{emb.shape[0]}d", (bbox[0], bbox[3] + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    return vis


# ─── 主函数 ───────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='SCRFD + MobileNetV3 Face Pipeline')

    # 输入
    parser.add_argument('--input', type=str, required=True,
                        help='输入图像路径')
    parser.add_argument('--compare', type=str, default=None,
                        help='比较人脸的图像路径')
    parser.add_argument('--camera', type=int, default=None,
                        help='摄像头 ID (实时模式)')

    # 模型
    parser.add_argument('--det_model', type=str, required=True,
                        help='SCRFD 检测模型 ONNX 路径')
    parser.add_argument('--rec_ckpt', type=str, default=None,
                        help='MobileNetV3 特征提取 PyTorch checkpoint 路径')
    parser.add_argument('--rec_onnx', type=str, default=None,
                        help='MobileNetV3 特征提取 ONNX 路径')

    # 参数
    parser.add_argument('--embedding_size', type=int, default=512,
                        help='特征维度')
    parser.add_argument('--width_mult', type=float, default=1.0,
                        help='宽度乘子')
    parser.add_argument('--det_size', type=int, nargs=2, default=[640, 640],
                        help='检测输入尺寸')
    parser.add_argument('--det_thresh', type=float, default=0.5,
                        help='检测阈值')
    parser.add_argument('--sim_thresh', type=float, default=0.4,
                        help='人脸相似度阈值')
    parser.add_argument('--device', type=str, default='cpu',
                        help='推理设备 (cpu/cuda)')

    # 输出
    parser.add_argument('--output', type=str, default='pipeline_result.jpg',
                        help='输出图像路径')
    parser.add_argument('--no_display', action='store_true',
                        help='不显示结果')

    return parser.parse_args()


def main():
    args = parse_args()

    # 初始化流水线
    pipeline = FacePipeline(
        det_model_path=args.det_model,
        rec_model_path=args.rec_ckpt,
        rec_onnx_path=args.rec_onnx,
        embedding_size=args.embedding_size,
        det_size=tuple(args.det_size),
        width_mult=args.width_mult,
        device=args.device,
    )

    # 单张图像模式
    if args.camera is None:
        img = cv2.imread(args.input)
        if img is None:
            print(f"Error: Cannot read image {args.input}")
            return

        # 处理
        t0 = time.time()
        faces = pipeline.process(img, det_thresh=args.det_thresh)
        t1 = time.time()
        print(f"\nDetected {len(faces)} face(s) in {(t1-t0)*1000:.1f}ms")

        for i, face in enumerate(faces):
            print(f"  Face {i}: bbox={face['bbox']}, score={face['score']:.3f}, emb_dim={face['embedding'].shape[0]}")

        # 人脸比较
        if args.compare:
            img2 = cv2.imread(args.compare)
            if img2 is not None:
                faces2 = pipeline.process(img2, det_thresh=args.det_thresh)
                if len(faces2) > 0:
                    sim = FacePipeline.compute_similarity(faces[0]['embedding'], faces2[0]['embedding'])
                    is_same = "SAME" if sim > args.sim_thresh else "DIFFERENT"
                    print(f"\nSimilarity: {sim:.4f} (threshold={args.sim_thresh})")
                    print(f"Result: {is_same}")

                    vis1 = draw_results(img, faces)
                    vis2 = draw_results(img2, faces2)

                    h1, w1 = vis1.shape[:2]
                    h2, w2 = vis2.shape[:2]
                    h = max(h1, h2)
                    canvas = np.zeros((h, w1 + w2 + 10, 3), dtype=np.uint8)
                    canvas[:h1, :w1] = vis1
                    canvas[:h2, w1 + 10:] = vis2

                    color = (0, 255, 0) if is_same == "SAME" else (0, 0, 255)
                    cv2.putText(canvas, f"Sim: {sim:.4f} ({is_same})", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

                    cv2.imwrite(args.output, canvas)
                    print(f"Result saved to {args.output}")
                    if not args.no_display:
                        cv2.imshow('Face Comparison', canvas)
                        cv2.waitKey(0)
                        cv2.destroyAllWindows()
                    return

        # 可视化结果
        vis = draw_results(img, faces)
        cv2.imwrite(args.output, vis)
        print(f"Result saved to {args.output}")

        if not args.no_display:
            cv2.imshow('Face Detection + Feature Extraction', vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    # 摄像头实时模式
    else:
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

            cv2.putText(vis, f"Faces: {len(faces)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.imshow('Face Pipeline', vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    import torch  # 确保 torch 可用
    main()

"""
MobileNetV3-Large + ArcFace 人脸特征提取模型

专为 Qualcomm 平台优化:
- 平台感知 NAS (PA-NAS): 在 Qualcomm 硬件上搜索得到, 天然适配 QCS6125
- h-swish 激活: 在 Hexagon DSP 上查表实现, 比 ReLU6 更高效
- SE 注意力: 通道级特征重标定, 对人脸特征提取有增益
- Last Stage 优化: 减少昂贵的扩展层, 降低实际推理延迟
- ImageNet Top-1 75.2% (vs V2 72.0%), 更强特征表达

特点:
- 支持 ImageNet 预训练权重初始化 (torchvision)
- ArcFace 损失函数用于训练
- 支持 112x112 输入, 输出 128/256/512 维特征
- 完全可训练, 支持冻结/解冻 backbone
- 支持导出 ONNX 用于高通 SNPE/QNN 部署
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List


# ─── 通用组件 ─────────────────────────────────────────────────────────────────

def _make_divisible(v: float, divisor: int = 8, min_value: int = None) -> int:
    """确保通道数可被 divisor 整除 (硬件对齐)"""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


# ─── MobileNetV3 激活与注意力 ─────────────────────────────────────────────────

class HardSwish(nn.Module):
    """h-swish: x * F.relu6(x + 3) / 6, Qualcomm DSP 高效实现"""
    def __init__(self, inplace=False):
        super().__init__()

    def forward(self, x):
        return x * F.relu6(x + 3.0) / 6.0


class HardSigmoid(nn.Module):
    """h-sigmoid: F.relu6(x + 3) / 6, 替代 Sigmoid"""
    def forward(self, x):
        return F.relu6(x + 3.0) / 6.0


class SqueezeExcitation(nn.Module):
    """
    SE (Squeeze-and-Excitation) 注意力模块

    MobileNetV3 在部分层使用 SE 增强通道注意力,
    对人脸特征提取有显著增益 (关注关键通道如眼睛、鼻梁区域)

    与 torchvision 结构对齐: fc.0=Conv+ReLU, fc.2=Conv+HardSigmoid
    """

    def __init__(self, inp: int, squeeze: int):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(inp, squeeze, 1, 1, 0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(squeeze, inp, 1, 1, 0, bias=True),
            HardSigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))


# ─── MobileNetV3 基础块 ───────────────────────────────────────────────────────

class ConvBNHswish(nn.Sequential):
    """Conv + BatchNorm + HardSwish"""

    def __init__(self, in_planes: int, out_planes: int, kernel_size: int = 3,
                 stride: int = 1, groups: int = 1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding,
                      groups=groups, bias=False),
            nn.BatchNorm2d(out_planes, momentum=0.9),
            HardSwish(),
        )


class ConvBNReLU(nn.Sequential):
    """Conv + BatchNorm + ReLU"""

    def __init__(self, in_planes: int, out_planes: int, kernel_size: int = 3,
                 stride: int = 1, groups: int = 1):
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding,
                      groups=groups, bias=False),
            nn.BatchNorm2d(out_planes, momentum=0.9),
            nn.ReLU(inplace=True),
        )


class InvertedResidual(nn.Module):
    """
    MobileNetV3 Inverted Residual Block

    改进点:
    1. h-swish 替代 ReLU6 (在深层), 更高效
    2. 可选 SE 注意力模块
    3. Last Stage 设计优化 (减少昂贵层)
    """

    def __init__(self, inp: int, hidden_dim: int, oup: int, kernel_size: int,
                 stride: int, use_se: bool, use_hs: bool):
        super().__init__()
        assert stride in [1, 2]

        self.use_res_connect = stride == 1 and inp == oup
        act = HardSwish if use_hs else nn.ReLU
        padding = (kernel_size - 1) // 2

        layers: List[nn.Module] = []
        # expand
        if hidden_dim != inp:
            layers.extend([
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim, momentum=0.9),
                act(inplace=True),
            ])
        # depthwise
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride, padding, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim, momentum=0.9),
        ])
        # SE (在 depthwise act 之前, 与 torchvision 对齐)
        if use_se:
            layers.append(SqueezeExcitation(hidden_dim, _make_divisible(hidden_dim // 4)))
        else:
            layers.append(nn.Identity())  # 占位, 保持索引与 torchvision 对齐
        # depthwise activation (在 SE 之后)
        layers.append(act(inplace=True))
        # project
        layers.extend([
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup, momentum=0.9),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


# ─── MobileNetV3-Large Backbone ───────────────────────────────────────────────

class MobileNetV3Large(nn.Module):
    """
    MobileNetV3-Large 特征提取骨干网络

    输入: (B, 3, H, W)
    输出: (B, 1280, H/32, W/32)  (width_mult=1.0)
    """

    # k: kernel, e: expand_dim, c: output, se: use_se, hs: use_hswish, s: stride, n: repeat
    # 与 torchvision MobileNetV3-Large 完全对齐
    ARCH = [
        #  k,    e,    c,    se,    hs,   s, n
        (3,    16,   16,  False, False, 1, 1),   # f[1]
        (3,    64,   24,  False, False, 2, 1),   # f[2]
        (3,    72,   24,  False, False, 1, 1),   # f[3]
        (5,    72,   40,  True,  False, 2, 1),   # f[4]
        (5,   120,   40,  True,  False, 1, 2),   # f[5], f[6]
        (3,   240,   80,  False, True,  2, 1),   # f[7]
        (3,   200,   80,  False, True,  1, 1),   # f[8]
        (3,   184,   80,  False, True,  1, 2),   # f[9], f[10]
        (3,   480,  112,  True,  True,  1, 1),   # f[11]
        (3,   672,  112,  True,  True,  1, 1),   # f[12]
        (5,   672,  160,  True,  True,  2, 1),   # f[13]
        (5,   960,  160,  True,  True,  1, 2),   # f[14], f[15]
    ]

    def __init__(self, input_size: int = 112, width_mult: float = 1.0):
        super().__init__()
        self.input_size = input_size
        self.width_mult = width_mult

        input_channel = 16
        last_channel = 960

        # first layer
        features = [ConvBNHswish(3, input_channel, kernel_size=3, stride=2)]

        # building inverted residual blocks
        for k, e, c, se, hs, s, n in self.ARCH:
            output_channel = _make_divisible(c * width_mult)
            exp_size = _make_divisible(e * width_mult)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(
                    inp=input_channel,
                    hidden_dim=exp_size,
                    oup=output_channel,
                    kernel_size=k,
                    stride=stride,
                    use_se=se,
                    use_hs=hs,
                ))
                input_channel = output_channel

        # last layer: 1x1 conv to expand channels
        output_channel = _make_divisible(last_channel * width_mult) if width_mult > 1.0 else last_channel
        features.append(ConvBNHswish(input_channel, output_channel, kernel_size=1))

        self.features = nn.Sequential(*features)
        self.last_channel = output_channel
        self._initialize_weights()

    def forward(self, x):
        return self.features(x)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def load_pretrained_imagenet(self, model_path: Optional[str] = None):
        """加载 ImageNet 预训练权重 (torchvision 旧格式, 兼容 features.X.conv.Y 和 conv.X key)"""
        if model_path is not None:
            state_dict = torch.load(model_path, map_location='cpu')
        else:
            try:
                from torchvision.models.mobilenetv3 import MobileNet_V3_Large_Weights
                state_dict = MobileNet_V3_Large_Weights.DEFAULT.get_state_dict(progress=True)
            except (ImportError, AttributeError):
                from torchvision.models import mobilenet_v3_large
                pretrained_model = mobilenet_v3_large(pretrained=True)
                state_dict = pretrained_model.state_dict()

        our_state = self.state_dict()
        mapped = {}

        # 映射 features.* 的 key (backbone)
        for k, v in state_dict.items():
            if k.startswith('features.'):
                if k in our_state and our_state[k].shape == v.shape:
                    mapped[k] = v
                # 旧版 torchvision SE 的 Conv2d 权重是 2D [out, in],
                # 我们的 Conv2d 权重是 4D [out, in, 1, 1], 需要 unsqueeze
                elif k in our_state and len(v.shape) == 2 and len(our_state[k].shape) == 4:
                    if v.shape == our_state[k].shape[:2]:
                        mapped[k] = v.unsqueeze(-1).unsqueeze(-1)

        # 映射最后的 conv 层 (旧版 torchvision 格式: conv.0, conv.1 -> features[-1].0, features[-1].1)
        last_feat_prefix = f'features.{len(self.features) - 1}.'
        for k, v in state_dict.items():
            if k.startswith('conv.'):
                new_k = last_feat_prefix + k[len('conv.'):]
                if new_k in our_state and our_state[new_k].shape == v.shape:
                    mapped[new_k] = v

        our_state.update(mapped)
        self.load_state_dict(our_state)
        print(f"[MobileNetV3-Large] Loaded {len(mapped)}/{len(our_state)} pretrained parameters from ImageNet")


# ─── ArcFace Head ─────────────────────────────────────────────────────────────

class ArcFaceHead(nn.Module):
    """
    ArcFace 损失头

    参考: ArcFace: Additive Angular Margin Loss for Deep Face Recognition
    """

    def __init__(self, in_features: int, out_features: int, s: float = 64.0, m: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m

        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.threshold = math.pi - self.m
        self.eps = 1e-7

    def forward(self, input: torch.Tensor, label: Optional[torch.Tensor] = None) -> torch.Tensor:
        input = F.normalize(input, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)

        if label is None:
            return input

        cosine = F.linear(input, weight)
        cosine = cosine.clamp(-1.0 + self.eps, 1.0 - self.eps)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)

        theta = cosine.acos()
        target_logits = torch.where(
            theta > self.threshold,
            theta - self.m + math.pi,
            theta + self.m
        ).cos()

        output = cosine * (1.0 - one_hot) + target_logits * one_hot
        output *= self.s
        return output


# ─── MobileNetV3 + ArcFace 完整模型 ────────────────────────────────────────────

class MobileNetV3ArcFace(nn.Module):
    """
    MobileNetV3-Large + ArcFace 人脸特征提取模型

    训练: SCRFD检测 -> 对齐裁剪 -> MobileNetV3 + ArcFaceHead -> ArcFace Loss
    推理: SCRFD检测 -> 对齐裁剪 -> MobileNetV3 -> 特征向量
    """

    def __init__(
        self,
        embedding_size: int = 512,
        num_classes: int = 85742,
        input_size: int = 112,
        width_mult: float = 1.0,
        s: float = 64.0,
        m: float = 0.5,
        pretrained_backbone: bool = False,
        freeze_backbone: bool = False,
    ):
        """
        Args:
            embedding_size: 输出特征维度 (128/256/512)
            num_classes: 训练类别数 (身份数量)
            input_size: 输入图像尺寸
            width_mult: 宽度乘子 (0.5/0.75/1.0)
            s: ArcFace 缩放因子
            m: ArcFace margin
            pretrained_backbone: 是否加载 ImageNet 预训练权重
            freeze_backbone: 是否冻结 backbone
        """
        super().__init__()
        self.embedding_size = embedding_size
        self.input_size = input_size

        # Backbone
        self.backbone = MobileNetV3Large(input_size=input_size, width_mult=width_mult)

        # 特征头: Conv1x1 + BN + ReLU + GAP
        self.head = nn.Sequential(
            nn.Conv2d(self.backbone.last_channel, embedding_size, 1, 1, 0, bias=False),
            nn.BatchNorm2d(embedding_size, momentum=0.9),
            nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)

        # ArcFace 分类头
        self.arcface = ArcFaceHead(embedding_size, num_classes, s=s, m=m)

        if pretrained_backbone:
            self.backbone.load_pretrained_imagenet()

        if freeze_backbone:
            self._freeze_backbone()

    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen, only head and arcface will be trained")

    def _unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone unfrozen, all parameters will be trained")

    def forward(self, x: torch.Tensor, label: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.backbone(x)
        x = self.head(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)

        embedding = F.normalize(x, p=2, dim=1)

        if label is not None:
            logits = self.arcface(x, label)
            return logits, embedding
        else:
            return None, embedding

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        _, embedding = self.forward(x, label=None)
        return embedding

    def export_onnx(self, save_path: str, opset_version: int = 11):
        """导出 ONNX 模型 (仅推理部分, 不含 ArcFace head)"""
        self.eval()
        dummy_input = torch.randn(1, 3, self.input_size, self.input_size)

        class InferenceModel(nn.Module):
            def __init__(self, backbone, head, gap):
                super().__init__()
                self.backbone = backbone
                self.head = head
                self.gap = gap

            def forward(self, x):
                x = self.backbone(x)
                x = self.head(x)
                x = self.gap(x)
                x = x.view(x.size(0), -1)
                x = F.normalize(x, p=2, dim=1)
                return x

        infer_model = InferenceModel(self.backbone, self.head, self.gap)
        infer_model.eval()

        torch.onnx.export(
            infer_model,
            dummy_input,
            save_path,
            opset_version=opset_version,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'},
            },
        )
        print(f"ONNX model exported to {save_path}")

        try:
            import onnx
            onnx_model = onnx.load(save_path)
            onnx.checker.check_model(onnx_model)
            print("ONNX model validation passed")
        except ImportError:
            print("onnx package not installed, skip validation")

    def get_info(self) -> dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())
        arcface_params = sum(p.numel() for p in self.arcface.parameters())

        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'backbone_params': backbone_params,
            'head_params': head_params,
            'arcface_params': arcface_params,
            'total_params_M': total_params / 1e6,
            'model_size_MB': total_params * 4 / 1e6,
        }


# ─── 工厂函数 ─────────────────────────────────────────────────────────────────

def build_mobilenetv3_arcface(
    embedding_size: int = 512,
    num_classes: int = 85742,
    input_size: int = 112,
    width_mult: float = 1.0,
    pretrained: bool = False,
    freeze_backbone: bool = False,
) -> MobileNetV3ArcFace:
    """构建 MobileNetV3-Large + ArcFace 模型"""
    return MobileNetV3ArcFace(
        embedding_size=embedding_size,
        num_classes=num_classes,
        input_size=input_size,
        width_mult=width_mult,
        pretrained_backbone=pretrained,
        freeze_backbone=freeze_backbone,
    )


# ─── 测试入口 ─────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    configs = [
        {'embedding_size': 512, 'width_mult': 1.0,  'desc': '标准 (高精度)'},
        {'embedding_size': 256, 'width_mult': 0.75, 'desc': '均衡 (推荐QCS6125)'},
        {'embedding_size': 128, 'width_mult': 0.5,  'desc': '极致轻量'},
    ]

    print(f"{'='*70}")
    print(f"{'Config':<25} {'Params':>8} {'Size(MB)':>10} {'Emb':>5}")
    print(f"{'='*70}")

    for cfg in configs:
        model = MobileNetV3ArcFace(
            embedding_size=cfg['embedding_size'],
            num_classes=1000,
            input_size=112,
            width_mult=cfg['width_mult'],
        )
        info = model.get_info()

        # 前向测试
        x = torch.randn(2, 3, 112, 112)
        label = torch.tensor([0, 1])
        logits, embedding = model(x, label)
        _, emb = model(x)

        assert logits.shape == (2, 1000)
        assert embedding.shape == (2, cfg['embedding_size'])
        assert emb.shape == (2, cfg['embedding_size'])

        name = f"V3-Large-{cfg['width_mult']}x-{cfg['embedding_size']}d"
        print(f"{name:<25} {info['total_params_M']:>7.2f}M {info['model_size_MB']:>9.2f} {cfg['embedding_size']:>5}")

    print(f"{'='*70}")
    print("All tests passed!")

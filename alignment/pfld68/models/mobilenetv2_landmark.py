"""基于 MobileNetV2 预训练的人脸 68 关键点回归模型。

架构:
  - Backbone: torchvision 预训练 MobileNetV2 (ImageNet)
  - 多尺度特征融合: features[6](32ch,14x14) + features[13](96ch,7x7) + features[17](320ch,4x4)
  - 回归头: 融合后 Conv → GAP → FC → 136
  - 支持 freeze backbone / 分层学习率

MobileNetV2 features 层对照 (112x112 输入):
  features[0]:  ConvBNReLU(3,32,stride=2)     → 32 ch,  56x56
  features[1]:  InvRes(32,16,t=1,s=1)         → 16 ch,  56x56
  features[2]:  InvRes(16,24,t=6,s=2)         → 24 ch,  28x28
  features[3]:  InvRes(24,24,t=6,s=1)         → 24 ch,  28x28
  features[4]:  InvRes(24,32,t=6,s=2)         → 32 ch,  14x14
  features[5]:  InvRes(32,32,t=6,s=1)         → 32 ch,  14x14
  features[6]:  InvRes(32,32,t=6,s=1)         → 32 ch,  14x14  ← feat_fine
  features[7]:  InvRes(32,64,t=6,s=2)         → 64 ch,  7x7
  features[8]:  InvRes(64,64,t=6,s=1)         → 64 ch,  7x7
  features[9]:  InvRes(64,64,t=6,s=1)         → 64 ch,  7x7
  features[10]: InvRes(64,64,t=6,s=1)         → 64 ch,  7x7
  features[11]: InvRes(64,96,t=6,s=1)         → 96 ch,  7x7
  features[12]: InvRes(96,96,t=6,s=1)         → 96 ch,  7x7
  features[13]: InvRes(96,96,t=6,s=1)         → 96 ch,  7x7  ← feat_mid
  features[14]: InvRes(96,160,t=6,s=2)        → 160 ch, 4x4
  features[15]: InvRes(160,160,t=6,s=1)       → 160 ch, 4x4
  features[16]: InvRes(160,160,t=6,s=1)       → 160 ch, 4x4
  features[17]: InvRes(160,320,t=6,s=1)       → 320 ch, 4x4  ← feat_coarse
  features[18]: ConvBNReLU(320,1280,k=1)      → 1280 ch, 4x4  (不使用)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2
try:
    from torchvision.models import MobileNet_V2_Weights
except ImportError:
    MobileNet_V2_Weights = None


class MobileNetV2Landmark(nn.Module):
    def __init__(self, num_landmarks=68, pretrained=True, freeze_ratio=0.5):
        """
        Args:
            num_landmarks: 关键点数量
            pretrained: 是否加载 ImageNet 预训练权重
            freeze_ratio: 冻结 backbone 前百分之多少的层 (0~1)
        """
        super().__init__()
        self.num_landmarks = num_landmarks

        # ---- Backbone: MobileNetV2 预训练 ----
        if MobileNet_V2_Weights is not None:
            weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
            mobilenet = mobilenet_v2(weights=weights)
        else:
            mobilenet = mobilenet_v2(pretrained=pretrained)

        self.features = mobilenet.features  # 19 层

        # 冻结前 freeze_ratio 的层
        if freeze_ratio > 0 and pretrained:
            total_layers = len(self.features)
            freeze_until = int(total_layers * freeze_ratio)
            for i in range(freeze_until):
                for param in self.features[i].parameters():
                    param.requires_grad = False
            print(f'[Model] Frozen backbone layers 0-{freeze_until-1}/{total_layers} '
                  f'({freeze_until/total_layers*100:.0f}%)')

        # ---- 多尺度特征提取 (112x112 输入) ----
        # feat_fine:   features[6]  → 32 ch,  14x14 (空间细节)
        # feat_mid:    features[13] → 96 ch,  7x7   (中层语义)
        # feat_coarse: features[17] → 320 ch, 4x4   (高层语义)

        # 1x1 conv 降维 + BN
        self.reduce_mid = nn.Sequential(
            nn.Conv2d(96, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.reduce_coarse = nn.Sequential(
            nn.Conv2d(320, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # ---- 回归头 ----
        # 融合后: 32 (fine) + 64 (mid) + 64 (coarse) = 160 ch
        self.regression_head = nn.Sequential(
            nn.Conv2d(160, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_landmarks * 2),
        )

        self._initialize_new_layers()

    def _initialize_new_layers(self):
        """对新添加的层做 Kaiming 初始化。"""
        for m in [self.reduce_mid, self.reduce_coarse, self.regression_head, self.fc]:
            for module in m.modules():
                if isinstance(module, (nn.Conv2d, nn.Linear)):
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.BatchNorm2d):
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        # 逐层前传，在指定位置保存中间特征
        feat_fine = None
        feat_mid = None
        feat_coarse = None

        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 6:
                feat_fine = x       # 32 ch, 14x14
            elif i == 13:
                feat_mid = x        # 96 ch, 7x7
            elif i == 17:
                feat_coarse = x     # 320 ch, 4x4
            # features[18] 的输出 (1280 ch) 不使用

        target_h, target_w = feat_fine.shape[2], feat_fine.shape[3]

        # 降维 + 上采样对齐到 feat_fine 的空间尺寸
        feat_mid_up = self.reduce_mid(feat_mid)
        feat_mid_up = F.interpolate(feat_mid_up, size=(target_h, target_w),
                                     mode='bilinear', align_corners=False)

        feat_coarse_up = self.reduce_coarse(feat_coarse)
        feat_coarse_up = F.interpolate(feat_coarse_up, size=(target_h, target_w),
                                       mode='bilinear', align_corners=False)

        # 多尺度融合
        fused = torch.cat([feat_fine, feat_mid_up, feat_coarse_up], dim=1)
        fused = self.regression_head(fused)

        x = self.pool(fused)
        x = x.view(x.size(0), -1)
        landmarks = self.fc(x)

        return landmarks

    def get_param_groups(self, base_lr=1e-3, head_lr_mult=5.0):
        """返回分层学习率的参数组。

        - backbone 已解冻层: base_lr
        - 回归头 / 新增层: base_lr * head_lr_mult
        """
        backbone_params = []
        head_params = []

        head_names = ['reduce_mid', 'reduce_coarse', 'regression_head', 'fc']
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_head = any(name.startswith(n) for n in head_names)
            if is_head:
                head_params.append(param)
            else:
                backbone_params.append(param)

        param_groups = []
        if backbone_params:
            param_groups.append({'params': backbone_params, 'lr': base_lr, 'name': 'backbone'})
        if head_params:
            param_groups.append({'params': head_params, 'lr': base_lr * head_lr_mult, 'name': 'head'})

        return param_groups


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    model = MobileNetV2Landmark(num_landmarks=68, pretrained=True, freeze_ratio=0.5)
    total = sum(p.numel() for p in model.parameters())
    trainable = count_parameters(model)
    print(f'Total params: {total:,} ({total/1e6:.2f}M)')
    print(f'Trainable params: {trainable:,} ({trainable/1e6:.2f}M)')
    print(f'Frozen params: {(total-trainable):,} ({(total-trainable)/1e6:.2f}M)')

    dummy = torch.randn(2, 3, 112, 112)
    out = model(dummy)
    print(f'Input: {dummy.shape} -> Output: {out.shape}')

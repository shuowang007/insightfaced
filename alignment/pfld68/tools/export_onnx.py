
"""导出 ONNX 模型。"""
import argparse
import os

import torch
from models import MobileNetV2Landmark


def export_onnx(args):
    model = MobileNetV2Landmark(num_landmarks=args.num_landmarks, pretrained=False, freeze_ratio=0)
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    state_dict = ckpt.get('state_dict', ckpt)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    dummy = torch.randn(1, 3, args.input_size, args.input_size)
    onnx_path = args.output or os.path.join(os.path.dirname(args.checkpoint), 'mobilenetv2_68.onnx')

    torch.onnx.export(
        model, dummy, onnx_path,
        input_names=['input'],
        output_names=['landmarks'],
        dynamic_axes={'input': {0: 'batch'}, 'landmarks': {0: 'batch'}},
        opset_version=11,
    )
    print(f'ONNX exported: {onnx_path} ({os.path.getsize(onnx_path)/1024/1024:.2f}MB)')

    try:
        import onnx
        onnx.checker.check_model(onnx.load(onnx_path))
        print('ONNX check passed')
    except ImportError:
        print('onnx not installed, skipping validation')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export ONNX')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', default=None)
    parser.add_argument('--input-size', type=int, default=112)
    parser.add_argument('--num-landmarks', type=int, default=68)
    args = parser.parse_args()
    export_onnx(args)

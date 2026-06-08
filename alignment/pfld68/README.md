脚本: tools/scrfd_fan_pipeline.py
用法: conda run -n scrfd python tools/scrfd_fan_pipeline.py --input 图片路径 --output 输出路径
流程：
    SCRFD 检测人脸 — 加载 epoch_40.pth，输入640×640，输出 bbox [x1,y1,x2,y2,score]
    仿射裁剪 — 根据 bbox 计算 center/scale，仿射变换裁剪到 256×256
    2DFAN4 推理 — 加载 2dfan4.pth，输入 (1,3,256,256) RGB/255.0，输出 (1,68,64,64) 热力图
    后处理 — argmax + 亚像素偏移 sign(diff)*0.25 + 仿射逆变换回原图坐标
    可视化 — 画 bbox + 68关键点连线
from ultralytics import YOLO

# 使用新训练的光伏板污渍检测模型
model = YOLO("./runs/train/solar_panel_inspection/weights/best.pt")

# 预测并保存结果
results = model.predict(
    source='./predict_data/vedio',
    save=True,          # 保存带标注的预测图片
    save_txt=True,       # 保存检测框的 txt 文件（YOLO 格式）
    save_conf=True,      # 保存置信度到 txt 文件
    save_crop=False,     # 保存裁剪的检测目标（可选）
    project='./results', # 指定保存路径（默认是 runs/detect）
    exist_ok=True,       # 允许覆盖已有结果
    conf=0.4,            # 置信度阈值，过滤低置信度的检测结果
    iou=0.5,             # NMS IoU阈值，控制重叠框的合并程度
    imgsz=640,           # 输入图像大小，平衡速度和精度
    half=True,           # 使用半精度推理，提高速度
    device='0'           # 使用GPU加速推理
)

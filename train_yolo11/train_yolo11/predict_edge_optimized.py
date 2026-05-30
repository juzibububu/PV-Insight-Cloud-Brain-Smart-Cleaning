from ultralytics import YOLO
import os

# 使用边缘设备优化的光伏板污渍检测模型
model_path = "./runs/train/solar_panel_edge_optimized/weights/best.pt"

if os.path.exists(model_path):
    model = YOLO(model_path)
    print(f"成功加载模型: {model_path}")
else:
    # 如果最佳模型不存在，使用最新模型
    latest_model_path = "./runs/train/solar_panel_edge_optimized/weights/last.pt"
    if os.path.exists(latest_model_path):
        model = YOLO(latest_model_path)
        print(f"使用最新模型: {latest_model_path}")
    else:
        # 如果都不存在，使用预训练模型
        model = YOLO('yolo26n.pt')
        print("使用预训练模型: yolo26n.pt")

# 预测并保存结果 - 针对边缘设备优化
results = model.predict(
    source='./predict_data/vedio',
    save=True,          # 保存带标注的预测图片
    save_txt=True,       # 保存检测框的 txt 文件（YOLO 格式）
    save_conf=True,      # 保存置信度到 txt 文件
    save_crop=False,     # 保存裁剪的检测目标（可选）
    project='./results', # 指定保存路径
    name='edge_optimized', # 边缘优化版本
    exist_ok=True,       # 允许覆盖已有结果
    
    # 边缘设备优化参数
    conf=0.35,           # 适度降低置信度阈值，提高召回率
    iou=0.45,            # 调整NMS阈值，适应运动状态
    imgsz=416,           # 与训练时保持一致，适合边缘设备
    half=True,           # 启用半精度推理，提高速度
    device='auto',       # 自动选择设备（优先使用GPU）
    
    # 针对运动状态的优化
    vid_stride=2,         # 视频帧采样步长，减少计算量
    visualize=False,      # 禁用可视化，提高速度
    stream_buffer=True    # 启用流缓冲，提高视频处理效率
)

print("预测完成！结果已保存到:")
print(f"./results/edge_optimized")

# 打印预测统计信息
total_objects = 0
object_counts = {}

for result in results:
    if hasattr(result, 'boxes') and result.boxes is not None:
        for box in result.boxes:
            cls = int(box.cls[0])
            if cls in model.names:
                class_name = model.names[cls]
                if class_name not in object_counts:
                    object_counts[class_name] = 0
                object_counts[class_name] += 1
                total_objects += 1

print(f"\n检测到的目标总数: {total_objects}")
print("各类别检测数量:")
for class_name, count in object_counts.items():
    print(f"- {class_name}: {count}")

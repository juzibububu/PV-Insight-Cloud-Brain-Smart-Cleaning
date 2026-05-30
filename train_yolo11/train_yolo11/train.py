from ultralytics import YOLO
import yaml
import os
import torch.multiprocessing as mp

if __name__ == '__main__':
    # 创建数据集配置文件时使用绝对路径
    dataset_config = {
        'path': os.path.abspath('./yolo_dataset'), 
        'train': 'train/images',
        'val': 'val/images',
        'names': {0: 'bird_drop', 1: 'cracked', 2: 'dusty', 3: 'panel'}
    }

    config_path = './yolov11_goalpost_ball.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(dataset_config, f)

    # 初始化模型（选择不同规模的模型）
    model = YOLO('yolo11n.pt')  # 官方预训练模型 - 轻量级模型适合无人机实时检测
    # 可选模型：yolov11n/s/m/l/x.pt （从轻量到大型）

    # 训练参数配置
    train_params = {
        'data': config_path,
        'epochs': 150,  # 增加训练轮数，利用GPU加速
        'batch': 32,    # 增加批次大小，充分利用GPU内存
        'imgsz': 640,   # 增加图像大小，提高检测精度
        'device': '0',  # GPU设备ID，使用4060显卡
        'workers': 4,   # 减少工作线程，避免多进程错误
        'optimizer': 'auto',  # 可选 SGD/Adam/AdamW等
        'project': './runs/train',  # 训练结果保存目录
        'name': 'solar_panel_inspection',  # 改为光伏板检测
        'exist_ok': True,  # 允许覆盖已有训练结果
        'augment': True,  # 启用数据增强
        'hsv_h': 0.015,  # 色相增强
        'hsv_s': 0.7,    # 饱和度增强
        'hsv_v': 0.4,    # 亮度增强
        'degrees': 10.0,  # 旋转角度
        'translate': 0.1,  # 平移
        'scale': 0.5,    # 缩放
        'shear': 0.0,    # 剪切
        'perspective': 0.0,  # 透视变换
        'flipud': 0.0,   # 上下翻转
        'fliplr': 0.5,   # 左右翻转
        'mosaic': 1.0,   # 马赛克增强
        'mixup': 0.0,    # 混合增强
        'copy_paste': 0.0,  # 复制粘贴增强
        'lr0': 0.01,     # 初始学习率  
        'lrf': 0.1,      # 最终学习率 = lr0 * lrf
        'save_period': 5, # 每5个epoch保存一次模型
        'amp': True,     # 启用自动混合精度训练 
        'patience': 50    # 早停耐心值
    } 

    # 开始训练
    results = model.train(**train_params)

    # 验证最佳模型
    best_model = YOLO(os.path.join(train_params['project'], 
                    train_params['name'], 'weights/best.pt'))
    metrics = best_model.val(
        data = config_path,
        batch = 32,
        conf = 0.001,  # 验证置信度阈值
        iou = 0.6,      # NMS IoU阈值
        exist_ok = True
    )




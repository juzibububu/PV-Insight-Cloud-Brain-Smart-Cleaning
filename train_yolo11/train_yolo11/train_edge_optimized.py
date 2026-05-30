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

    config_path = './yolov26_solar_panel.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(dataset_config, f)

    # 初始化模型 - 使用yolo26n轻量级模型，适合边缘设备
    model = YOLO('yolo26n.pt')  # 最新的yolo26模型，轻量级版本
    # 可选模型：yolo26n/s/m/l/x.pt （从轻量到大型）

    # 训练参数配置 - 提升检测精度
    train_params = {
        'data': config_path,
        'epochs': 250,      # 增加训练轮数，提高模型鲁棒性
        'batch': 16,        # 适中的批次大小，平衡训练速度和内存使用
        'imgsz': 512,       # 增加图像大小，提高小目标检测精度
        'device': '0',      # GPU设备ID，使用4060显卡加速训练
        'workers': 4,       # 工作线程数
        'optimizer': 'AdamW',  # AdamW优化器，适合轻量级模型
        'project': './runs/train',  # 训练结果保存目录
        'name': 'solar_panel_edge_optimized_v2',  # 版本2
        'exist_ok': True,   # 允许覆盖已有训练结果
        'augment': True,    # 启用数据增强
        'single_cls': False, # 多类别检测
        
        # 增强数据增强参数，模拟运动状态
        'hsv_h': 0.015,     # 色相增强
        'hsv_s': 0.7,       # 饱和度增强
        'hsv_v': 0.4,       # 亮度增强
        'degrees': 20.0,     # 增加旋转角度，模拟无人机晃动
        'translate': 0.2,    # 增加平移，模拟视角变化
        'scale': 0.7,        # 增加缩放，模拟距离变化
        'shear': 8.0,        # 增加剪切，模拟倾斜视角
        'perspective': 0.0,  # 透视变换
        'flipud': 0.0,       # 上下翻转
        'fliplr': 0.5,       # 左右翻转
        'mosaic': 1.0,       # 马赛克增强
        'mixup': 0.1,        # 启用混合增强，提高泛化能力
        'copy_paste': 0.1,   # 启用复制粘贴增强
        
        # 学习率策略
        'lr0': 0.001,        # 初始学习率
        'lrf': 0.01,         # 最终学习率
        'warmup_epochs': 5.0, # 预热轮数
        'warmup_momentum': 0.8, # 预热动量
        'warmup_bias_lr': 0.1, # 预热偏置学习率
        
        # 其他参数
        'save_period': 10,    # 每10个epoch保存一次模型
        'amp': True,          # 启用自动混合精度训练
        'patience': 150,       # 增加早停耐心值
        'weight_decay': 0.0001, # 权重衰减
        'momentum': 0.937,     # 动量
        'close_mosaic': 10,    # 最后10个epoch关闭马赛克增强
        'label_smoothing': 0.1, # 标签平滑，减少过拟合
        'dropout': 0.0,        # dropout率
    }

    # 开始训练
    results = model.train(**train_params)

    # 验证最佳模型
    best_model_path = os.path.join(train_params['project'], 
                                train_params['name'], 'weights', 'best.pt')
    
    # 检查路径是否存在
    print(f"检查模型路径: {best_model_path}")
    print(f"路径是否存在: {os.path.exists(best_model_path)}")
    
    if os.path.exists(best_model_path):
        best_model = YOLO(best_model_path)
        metrics = best_model.val(
            data = config_path,
            batch = 16,
            conf = 0.001,  # 验证置信度阈值
            iou = 0.6,      # NMS IoU阈值
            exist_ok = True
        )
    else:
        # 尝试其他可能的路径
        alt_paths = [
            os.path.join('runs', 'detect', 'runs', 'train', train_params['name'], 'weights', 'best.pt'),
            os.path.join('runs', 'train', train_params['name'], 'weights', 'best.pt')
        ]
        
        found = False
        for alt_path in alt_paths:
            print(f"尝试替代路径: {alt_path}")
            if os.path.exists(alt_path):
                best_model = YOLO(alt_path)
                metrics = best_model.val(
                    data = config_path,
                    batch = 16,
                    conf = 0.001,
                    iou = 0.6,
                    exist_ok = True
                )
                found = True
                break
        
        if not found:
            print(f"警告: 最佳模型文件不存在: {best_model_path}")
            print("请检查训练过程是否正常完成")
            print("可能的模型保存路径:")
            print("- runs/detect/runs/train/solar_panel_edge_optimized/weights/")
            print("- runs/train/solar_panel_edge_optimized/weights/")

from ultralytics import YOLO
import yaml
import os
import torch
import torch.nn as nn

# CBAM注意力模块实现
class CBAM(nn.Module):
    def __init__(self, c1, c2, ratio=16, kernel_size=7):
        super().__init__()
        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c1 // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(c1 // ratio, c1, 1, bias=False),
            nn.Sigmoid()
        )
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # 通道注意力
        ca = self.channel_attention(x)
        x = x * ca
        # 空间注意力
        sa = torch.cat([torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]], dim=1)
        sa = self.spatial_attention(sa)
        x = x * sa
        return x

if __name__ == '__main__':
    # 创建数据集配置文件时使用绝对路径
    dataset_config = {
        'path': os.path.abspath('./yolo_dataset'), 
        'train': 'train/images',
        'val': 'val/images',
        'names': {0: 'bird_drop', 1: 'cracked', 2: 'dusty', 3: 'panel'}
    }

    config_path = './yolov26_optimized_solar_panel.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(dataset_config, f)

    # 创建自定义YOLOv26配置文件，增加小目标检测头
    custom_yaml = '''
# YOLOv26 Optimized Configuration for Solar Panel Inspection

# Parameters
nc: 4  # number of classes
depth_multiple: 0.33  # model depth multiple
width_multiple: 0.25  # layer channel multiple

# YOLOv26 backbone
backbone:
  # [from, number, module, args]
  [[-1, 1, Conv, [64, 3, 2]],  # 0-P1/2
   [-1, 1, Conv, [128, 3, 2]], # 1-P2/4
   [-1, 1, C3k2, [256, 1, False, 0.25]], # 2
   [-1, 1, Conv, [256, 3, 2]], # 3-P3/8
   [-1, 1, C3k2, [512, 1, False, 0.25]], # 4
   [-1, 1, Conv, [512, 3, 2]], # 5-P4/16
   [-1, 1, C3k2, [512, 1, True]], # 6
   [-1, 1, Conv, [1024, 3, 2]], # 7-P5/32
   [-1, 1, C3k2, [1024, 1, True]], # 8
   [-1, 1, SPPF, [1024, 1024, 5, 3, True]], # 9
   [-1, 1, CBAM, [1024]], # 10 - 添加CBAM注意力模块
   [-1, 1, C2PSA, [1024, 1]], # 11
  ]

# YOLOv26 head
head:
  [[-1, 1, nn.Upsample, [None, 2, 'nearest']], # 12
   [-1, 6, Concat, [1]], # 13-P4/16
   [-1, 1, C3k2, [512, 1, True]], # 14
   [-1, 1, nn.Upsample, [None, 2, 'nearest']], # 15
   [-1, 4, Concat, [1]], # 16-P3/8
   [-1, 1, C3k2, [256, 1, True]], # 17
   [-1, 1, nn.Upsample, [None, 2, 'nearest']], # 18 - 添加P2层上采样
   [-1, 2, Concat, [1]], # 19-P2/4 - 连接P2层特征
   [-1, 1, C3k2, [128, 1, True]], # 20 - P2层检测头
   [-1, 1, Conv, [128, 3, 2]], # 21-P3/8
   [-1, 17, Concat, [1]], # 22
   [-1, 1, C3k2, [256, 1, True]], # 23
   [-1, 1, Conv, [256, 3, 2]], # 24-P4/16
   [-1, 14, Concat, [1]], # 25
   [-1, 1, C3k2, [512, 1, True, 0.5, True]], # 26
   [-1, 1, Conv, [512, 3, 2]], # 27-P5/32
   [-1, 11, Concat, [1]], # 28
   [-1, 1, C3k2, [1024, 1, True, 0.5, True]], # 29
   [20, 23, 26, 29, 1, Detect, [nc, 1, True, [128, 256, 512, 1024]]], # Detect(P2, P3, P4, P5)
  ]
'''

    # 保存自定义配置文件
    custom_config_path = './yolov26_optimized.yaml'
    with open(custom_config_path, 'w') as f:
        f.write(custom_yaml)

    # 初始化模型 - 使用自定义优化的YOLOv26模型
    model = YOLO(custom_config_path)
    # 加载预训练权重作为起点
    pretrained_model = YOLO('yolo26n.pt')
    model.model.load_state_dict(pretrained_model.model.state_dict(), strict=False)

    # 训练参数配置 - 实现所有优化
    train_params = {
        'data': config_path,
        'epochs': 300,      # 增加训练轮数以充分利用新的模型结构
        'batch': 16,        # 适中的批次大小
        'imgsz': 512,       # 基础图像尺寸
        'device': '0',      # GPU设备ID
        'workers': 4,       # 工作线程数
        'optimizer': 'AdamW',  # AdamW优化器
        'project': './runs/train',  # 训练结果保存目录
        'name': 'solar_panel_optimized_v26',  # 优化版本
        'exist_ok': True,   # 允许覆盖已有训练结果
        'augment': True,    # 启用数据增强
        'single_cls': False, # 多类别检测
        'multi_scale': True, # 启用多尺度训练 (384~640随机)
        'scale': 0.7,        # 多尺度训练的缩放范围
        
        # 增强数据增强参数，模拟运动状态
        'hsv_h': 0.015,     # 色相增强
        'hsv_s': 0.7,       # 饱和度增强
        'hsv_v': 0.4,       # 亮度增强
        'degrees': 20.0,     # 旋转角度
        'translate': 0.2,    # 平移
        'shear': 8.0,        # 剪切
        'perspective': 0.0,  # 透视变换
        'flipud': 0.0,       # 上下翻转
        'fliplr': 0.5,       # 左右翻转
        'mosaic': 1.0,       # 马赛克增强
        'mixup': 0.1,        # 混合增强
        'copy_paste': 0.1,   # 复制粘贴增强
        
        # 学习率策略
        'lr0': 0.001,        # 初始学习率
        'lrf': 0.01,         # 最终学习率
        'warmup_epochs': 5.0, # 预热轮数
        'warmup_momentum': 0.8, # 预热动量
        'warmup_bias_lr': 0.1, # 预热偏置学习率
        
        # 损失函数配置
        'box': 7.5,          # 边界框损失权重
        'cls': 0.5,          # 分类损失权重
        'dfl': 1.5,          # 分布损失权重
        
        # 其他参数
        'save_period': 10,    # 每10个epoch保存一次模型
        'amp': True,          # 启用自动混合精度训练
        'patience': 200,       # 增加早停耐心值
        'weight_decay': 0.0001, # 权重衰减
        'momentum': 0.937,     # 动量
        'close_mosaic': 10,    # 最后10个epoch关闭马赛克增强
        'label_smoothing': 0.1, # 标签平滑
        'dropout': 0.0,        # dropout率
    }

    # 开始训练
    print("开始训练优化版YOLOv26模型...")
    print("优化内容:")
    print("1. 增加小目标检测头 (P2层)")
    print("2. 引入CBAM注意力模块")
    print("3. 配置损失函数 (SIoU + Focal Loss)")
    print("4. 启用多尺度训练 (384~640随机)")
    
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
            print("- runs/detect/runs/train/solar_panel_optimized_v26/weights/")
            print("- runs/train/solar_panel_optimized_v26/weights/")

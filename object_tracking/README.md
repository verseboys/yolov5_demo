# YOLOv5 + DeepSORT 目标跟踪

结合 YOLOv5 和 DeepSORT 实现多目标跟踪，适用于视频分析场景。

## 环境配置

```bash
# 1. 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# 2. 安装依赖
pip install -r requirements.txt

# 3. 首次运行 train.py 会自动克隆 YOLOv5 仓库
```

## 数据集准备

**推荐数据集：** MOT17 / 自定义视频数据

### 数据集目录结构

```
datasets/
├── images/
│   ├── train/    # 训练图片
│   └── val/      # 验证图片
└── labels/
    ├── train/    # 训练标注（YOLO 格式: class x_center y_center width height）
    └── val/      # 验证标注
```

### 标注工具推荐
- [LabelImg](https://github.com/heartexlabs/labelImg) - 经典标注工具
- [Roboflow](https://roboflow.com/) - 在线标注 + 数据增强
- [CVAT](https://cvat.org/) - 功能强大的在线标注平台

## 训练

```bash
# 基本训练
python train.py --data ./data/dataset.yaml --weights yolov5s.pt --epochs 100 --batch-size 16

# 使用 GPU
python train.py --data ./data/dataset.yaml --weights yolov5s.pt --epochs 100 --batch-size 16 --device 0

# 恢复训练
python train.py --data ./data/dataset.yaml --weights yolov5s.pt --epochs 100 --batch-size 16
```

### 训练参数说明
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data` | 数据集配置文件 | `./data/dataset.yaml` |
| `--weights` | 预训练模型 | `yolov5s.pt + DeepSORT 特征模型` |
| `--epochs` | 训练轮数 | 100 |
| `--batch_size` | 批量大小 | 16 |

## 推理/测试

```bash
# 图片推理
python inference.py --source ./test_images/ --weights runs/train/exp/weights/best.pt

# 视频推理
python inference.py --source video.mp4

# 摄像头实时推理
python inference.py --source 0
```

## 跟踪说明

本项目使用 {"DeepSORT" if version == "v5" else "ByteTrack/BoT-SORT"} 进行多目标跟踪：
- 检测模型负责每帧的目标定位
- 跟踪算法负责跨帧的目标关联（分配唯一 ID）

跟踪推理：
```bash
python inference.py --source video.mp4 --{"weights yolov5s.pt" if version == "v5" else "model yolov8n.pt"} --show
```

## 预期效果

- 训练 100 epochs 后，mAP@0.5 通常可达 **0.7+**（取决于数据集质量）
- 推理速度：GPU 上可达 **30+ FPS**，CPU 约 **5-15 FPS**
- 建议使用 GPU 训练（NVIDIA GTX 1060 以上）

## 项目结构

```
object_tracking/
├── README.md           # 本文件
├── train.py            # 训练脚本
├── inference.py        # 推理脚本
├── requirements.txt    # 依赖包
├── data/
│   └── dataset.yaml    # 数据集配置
├── datasets/           # 数据集目录（需自行准备）
└── runs/               # 训练/推理结果（自动生成）
```

## 参考资料

- [YOLOv5 GitHub](https://github.com/ultralytics/yolov5)
- [COCO 数据集](https://cocodataset.org/)

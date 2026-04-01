# YOLOv5 Demo 项目集合

> 基于 [YOLOv5](https://github.com/ultralytics/yolov5) 的实时目标检测应用 Demo

## 📁 项目列表

| 项目 | 说明 | 路径 |
|------|------|------|
| 🎯 通用目标检测 | COCO 80 类目标检测 | `object_detection/` |
| 👤 人脸检测 | 人脸检测，适用于考勤/门禁 | `face_detection/` |
| 🚗 车辆检测 | 车辆检测与识别 | `vehicle_detection/` |
| 📹 安防监控 | 入侵检测、异常行为识别 | `security_monitoring/` |
| 🏭 工业缺陷检测 | 产品质检、PCB 缺陷检测 | `industrial_inspection/` |
| 🔄 目标跟踪 | YOLOv5 + DeepSORT 多目标跟踪 | `object_tracking/` |
| 👥 人流统计 | 区域计数、越线计数 | `people_counting/` |
| 🏷️ 图像分类 | 通用图像分类 | `classification/` |

## 🚀 快速开始

```bash
# 1. 克隆仓库
git clone https://github.com/verseboys/yolov5_demo.git
cd yolov5_demo

# 2. 安装通用依赖
pip install -r requirements.txt

# 3. 进入感兴趣的项目
cd object_detection

# 4. 训练（首次运行会自动克隆 YOLOv5 仓库）
python train.py --data ./data/dataset.yaml --weights yolov5s.pt --epochs 50

# 5. 推理
python inference.py --source ./test_images/ --weights runs/train/exp/weights/best.pt
```

## 🔧 环境要求

- Python >= 3.8
- PyTorch >= 1.7.0
- CUDA（推荐，用于 GPU 加速）

## ⚙️ 技术说明

- 基于 `torch` + `ultralytics/yolov5` 仓库方式
- 首次运行 `train.py` 会自动克隆 YOLOv5 源码并安装依赖
- 目标跟踪项目集成了 DeepSORT 算法
- 所有代码包含中文注释

## 📊 与 YOLOv8 的区别

| 特性 | YOLOv5 (本仓库) | [YOLOv8](https://github.com/verseboys/yolov8_demo) |
|------|--------|--------|
| 安装方式 | git clone 源码 | `pip install ultralytics` |
| API | 命令行 + torch.hub | Python API (更简洁) |
| 实例分割 | ❌ | ✅ |
| 姿态估计 | ❌ | ✅ |
| 内置跟踪 | ❌ (需 DeepSORT) | ✅ (ByteTrack) |

👉 YOLOv8 版本：https://github.com/verseboys/yolov8_demo

## 📝 License

MIT License

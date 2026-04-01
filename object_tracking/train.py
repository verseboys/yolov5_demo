#!/usr/bin/env python3
"""
YOLOv5 + DeepSORT 目标跟踪 - 训练脚本
结合 YOLOv5 和 DeepSORT 实现多目标跟踪，适用于视频分析场景。
说明：跟踪项目主要使用预训练检测模型 + DeepSORT，此脚本用于微调检测模型。
"""
import argparse
import os
import subprocess
import sys


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv5 + DeepSORT 目标跟踪 - 训练检测模型")
    parser.add_argument("--data", type=str, default="./data/dataset.yaml", help="数据集配置文件")
    parser.add_argument("--weights", type=str, default="yolov5s.pt", help="预训练权重")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=16, help="批量大小")
    parser.add_argument("--img-size", type=int, default=640, help="输入图片大小")
    parser.add_argument("--project", type=str, default="runs/train", help="结果保存目录")
    parser.add_argument("--name", type=str, default="exp", help="实验名称")
    return parser.parse_args()


def main():
    """主函数：启动 YOLOv5 检测模型训练（用于跟踪的检测部分）"""
    args = parse_args()

    yolov5_dir = os.path.join(os.path.dirname(__file__), "yolov5")
    if not os.path.exists(yolov5_dir):
        print("📥 正在克隆 YOLOv5 仓库...")
        subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5.git", yolov5_dir], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", f"{yolov5_dir}/requirements.txt"], check=True)

    cmd = [
        sys.executable, f"{yolov5_dir}/train.py",
        "--weights", args.weights,
        "--data", args.data,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--img", str(args.img_size),
        "--project", args.project,
        "--name", args.name,
    ]

    print(f"🚀 开始训练检测模型（用于跟踪）...")
    print(f"   命令: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"✅ 训练完成！结果保存在 {args.project}/{args.name}")


if __name__ == "__main__":
    main()

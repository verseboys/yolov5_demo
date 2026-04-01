#!/usr/bin/env python3
"""
YOLOv5 图像分类 - 训练脚本
使用 YOLOv5 的分类模型进行图像分类任务。
"""
import argparse
import os
import subprocess
import sys


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv5 图像分类 - 训练")
    parser.add_argument("--data", type=str, default="./datasets/cls", help="分类数据集路径（子文件夹=类别）")
    parser.add_argument("--model", type=str, default="yolov5s-cls.pt", help="预训练模型")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=64, help="批量大小")
    parser.add_argument("--img-size", type=int, default=224, help="输入图片大小")
    parser.add_argument("--project", type=str, default="runs/train-cls", help="结果保存目录")
    parser.add_argument("--name", type=str, default="exp", help="实验名称")
    return parser.parse_args()


def main():
    """主函数：启动 YOLOv5 分类训练"""
    args = parse_args()

    # 克隆 YOLOv5（如果尚未克隆）
    yolov5_dir = os.path.join(os.path.dirname(__file__), "yolov5")
    if not os.path.exists(yolov5_dir):
        print("📥 正在克隆 YOLOv5 仓库...")
        subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5.git", yolov5_dir], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", f"{yolov5_dir}/requirements.txt"], check=True)

    # 构建训练命令
    cmd = [
        sys.executable, f"{yolov5_dir}/classify/train.py",
        "--model", args.model,
        "--data", args.data,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--img", str(args.img_size),
        "--project", args.project,
        "--name", args.name,
    ]

    print(f"🚀 开始训练...")
    print(f"   命令: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"✅ 训练完成！结果保存在 {args.project}/{args.name}")


if __name__ == "__main__":
    main()

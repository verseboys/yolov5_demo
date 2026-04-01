#!/usr/bin/env python3
"""
YOLOv5 图像分类 - 推理脚本
使用 YOLOv5 的分类模型进行图像分类任务。
"""
import argparse
import os
import subprocess
import sys


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv5 图像分类 - 推理")
    parser.add_argument("--source", type=str, required=True, help="输入图片/文件夹路径")
    parser.add_argument("--weights", type=str, default="runs/train-cls/exp/weights/best.pt", help="模型权重")
    parser.add_argument("--img-size", type=int, default=224, help="输入图片大小")
    parser.add_argument("--project", type=str, default="runs/predict-cls", help="结果保存目录")
    parser.add_argument("--name", type=str, default="exp", help="实验名称")
    return parser.parse_args()


def main():
    """主函数：执行分类推理"""
    args = parse_args()

    yolov5_dir = os.path.join(os.path.dirname(__file__), "yolov5")
    if not os.path.exists(yolov5_dir):
        print("❌ 请先运行 train.py 或手动克隆 YOLOv5 仓库")
        sys.exit(1)

    cmd = [
        sys.executable, f"{yolov5_dir}/classify/predict.py",
        "--weights", args.weights,
        "--source", args.source,
        "--img", str(args.img_size),
        "--project", args.project,
        "--name", args.name,
    ]

    print(f"🔍 开始分类推理...")
    print(f"   输入: {args.source}")
    print(f"   模型: {args.weights}")
    subprocess.run(cmd, check=True)
    print(f"✅ 推理完成！结果保存在 {args.project}/{args.name}")


if __name__ == "__main__":
    main()

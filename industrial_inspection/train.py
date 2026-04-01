#!/usr/bin/env python3
"""
YOLOv5 工业缺陷检测 - 训练脚本
使用 YOLOv5 进行工业产品缺陷检测，适用于质检、PCB 检测等场景。
"""
import argparse
import os
import subprocess
import sys


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv5 工业缺陷检测 - 训练")
    parser.add_argument("--data", type=str, default="./data/dataset.yaml", help="数据集配置文件路径")
    parser.add_argument("--weights", type=str, default="yolov5s.pt（微调）", help="预训练权重")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=16, help="批量大小")
    parser.add_argument("--img-size", type=int, default=640, help="输入图片大小")
    parser.add_argument("--project", type=str, default="runs/train", help="结果保存目录")
    parser.add_argument("--name", type=str, default="exp", help="实验名称")
    parser.add_argument("--device", type=str, default="", help="训练设备 (cpu/0/0,1)")
    return parser.parse_args()


def main():
    """主函数：启动 YOLOv5 训练"""
    args = parse_args()

    # 克隆 YOLOv5（如果尚未克隆）
    yolov5_dir = os.path.join(os.path.dirname(__file__), "yolov5")
    if not os.path.exists(yolov5_dir):
        print("📥 正在克隆 YOLOv5 仓库...")
        subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5.git", yolov5_dir], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", f"{yolov5_dir}/requirements.txt"], check=True)

    # 构建训练命令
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
    if args.device:
        cmd.extend(["--device", args.device])

    print(f"🚀 开始训练...")
    print(f"   数据集: {args.data}")
    print(f"   预训练权重: {args.weights}")
    print(f"   训练轮数: {args.epochs}")
    print(f"   批量大小: {args.batch_size}")
    print(f"   命令: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"✅ 训练完成！结果保存在 {args.project}/{args.name}")


if __name__ == "__main__":
    main()

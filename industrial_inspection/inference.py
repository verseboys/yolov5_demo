#!/usr/bin/env python3
"""
YOLOv5 工业缺陷检测 - 推理脚本
使用 YOLOv5 进行工业产品缺陷检测，适用于质检、PCB 检测等场景。
"""
import argparse
import os
import subprocess
import sys


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv5 工业缺陷检测 - 推理")
    parser.add_argument("--source", type=str, required=True, help="输入源：图片/视频路径 / 摄像头编号(0) / 目录")
    parser.add_argument("--weights", type=str, default="runs/train/exp/weights/best.pt", help="模型权重路径")
    parser.add_argument("--conf-thres", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--iou-thres", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--img-size", type=int, default=640, help="输入图片大小")
    parser.add_argument("--device", type=str, default="", help="推理设备 (cpu/0)")
    parser.add_argument("--project", type=str, default="runs/detect", help="结果保存目录")
    parser.add_argument("--name", type=str, default="exp", help="实验名称")
    parser.add_argument("--save-txt", action="store_true", help="保存检测结果为 txt")
    parser.add_argument("--save-conf", action="store_true", help="在 txt 中保存置信度")
    return parser.parse_args()


def main():
    """主函数：执行 YOLOv5 推理"""
    args = parse_args()

    yolov5_dir = os.path.join(os.path.dirname(__file__), "yolov5")
    if not os.path.exists(yolov5_dir):
        print("❌ 请先运行 train.py 或手动克隆 YOLOv5 仓库")
        sys.exit(1)

    cmd = [
        sys.executable, f"{yolov5_dir}/detect.py",
        "--weights", args.weights,
        "--source", args.source,
        "--conf-thres", str(args.conf_thres),
        "--iou-thres", str(args.iou_thres),
        "--img", str(args.img_size),
        "--project", args.project,
        "--name", args.name,
    ]
    if args.device:
        cmd.extend(["--device", args.device])
    if args.save_txt:
        cmd.append("--save-txt")
    if args.save_conf:
        cmd.append("--save-conf")

    print(f"🔍 开始推理...")
    print(f"   输入: {args.source}")
    print(f"   模型: {args.weights}")
    print(f"   置信度阈值: {args.conf_thres}")
    subprocess.run(cmd, check=True)
    print(f"✅ 推理完成！结果保存在 {args.project}/{args.name}")


if __name__ == "__main__":
    main()

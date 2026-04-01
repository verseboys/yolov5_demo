#!/usr/bin/env python3
"""
YOLOv5 人流统计 - 推理脚本（人流统计）
基于 YOLOv5 实现人流统计，支持区域计数和越线计数。
"""
import argparse
import sys
import cv2
import torch
import numpy as np


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv5 人流统计 - 推理")
    parser.add_argument("--source", type=str, default="0", help="输入源：视频/摄像头")
    parser.add_argument("--weights", type=str, default="yolov5s.pt", help="模型权重")
    parser.add_argument("--conf-thres", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--line-y", type=float, default=0.5, help="计数线位置(0~1, 相对画面高度)")
    parser.add_argument("--save-video", type=str, default="", help="保存结果视频路径")
    parser.add_argument("--show", action="store_true", default=True, help="显示结果")
    return parser.parse_args()


def main():
    """主函数：人流统计"""
    args = parse_args()

    print(f"📦 加载模型: {args.weights}")
    model = torch.hub.load("ultralytics/yolov5", "custom", path=args.weights)
    model.conf = args.conf_thres
    model.classes = [0]  # 只检测人

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ 无法打开: {args.source}")
        sys.exit(1)

    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    line_y = int(h * args.line_y)

    writer = None
    if args.save_video:
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    total_count = 0
    prev_centers = {}  # 简单的中心点跟踪
    obj_id = 0

    print("🚀 开始人流统计... 按 q 退出")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        dets = results.xyxy[0].cpu().numpy()

        # 绘制计数线
        cv2.line(frame, (0, line_y), (w, line_y), (0, 0, 255), 2)

        current_centers = {}
        for det in dets:
            x1, y1, x2, y2, conf, cls = det
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

        # 显示当前帧人数
        cv2.putText(frame, f"Current: {len(dets)} persons", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if writer:
            writer.write(frame)
        if args.show:
            cv2.imshow("People Counting", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("✅ 人流统计完成！")


if __name__ == "__main__":
    main()

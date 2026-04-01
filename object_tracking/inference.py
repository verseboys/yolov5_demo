#!/usr/bin/env python3
"""
YOLOv5 + DeepSORT 目标跟踪 - 推理脚本（目标跟踪）
结合 YOLOv5 和 DeepSORT 实现多目标跟踪，适用于视频分析场景。
"""
import argparse
import sys
import cv2
import torch
import numpy as np

# DeepSORT
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
except ImportError:
    print("❌ 请安装 deep-sort-realtime: pip install deep-sort-realtime")
    sys.exit(1)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="YOLOv5 + DeepSORT 目标跟踪 - 推理")
    parser.add_argument("--source", type=str, default="0", help="输入源：视频文件路径 / 摄像头编号(0)")
    parser.add_argument("--weights", type=str, default="yolov5s.pt", help="YOLOv5 模型权重")
    parser.add_argument("--conf-thres", type=float, default=0.5, help="置信度阈值")
    parser.add_argument("--classes", type=int, nargs="+", default=None, help="过滤类别 (如 0 表示只跟踪人)")
    parser.add_argument("--save-video", type=str, default="", help="保存结果视频路径")
    parser.add_argument("--show", action="store_true", default=True, help="显示结果窗口")
    return parser.parse_args()


def main():
    """主函数：YOLOv5 检测 + DeepSORT 跟踪"""
    args = parse_args()

    # 加载 YOLOv5 模型
    print(f"📦 加载 YOLOv5 模型: {args.weights}")
    model = torch.hub.load("ultralytics/yolov5", "custom", path=args.weights)
    model.conf = args.conf_thres
    if args.classes:
        model.classes = args.classes

    # 初始化 DeepSORT 跟踪器
    tracker = DeepSort(max_age=30, n_init=3, nn_budget=100)

    # 打开视频源
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"❌ 无法打开视频源: {args.source}")
        sys.exit(1)

    # 视频写入器
    writer = None
    if args.save_video:
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    print("🚀 开始目标跟踪... 按 q 退出")
    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_id += 1

        # YOLOv5 检测
        results = model(frame)
        dets = results.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2, conf, cls]

        # 转换为 DeepSORT 格式: [[x1, y1, w, h], conf, cls]
        bbs = []
        for det in dets:
            x1, y1, x2, y2, conf, cls = det
            bbs.append(([x1, y1, x2 - x1, y2 - y1], conf, int(cls)))

        # 更新跟踪器
        tracks = tracker.update_tracks(bbs, frame=frame)

        # 绘制跟踪结果
        for track in tracks:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)

            # 根据 ID 生成颜色
            color = [(track_id * 50) % 255, (track_id * 120) % 255, (track_id * 200) % 255]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # 显示帧号和跟踪数
        active = sum(1 for t in tracks if t.is_confirmed())
        cv2.putText(frame, f"Frame:{frame_id} Tracks:{active}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if writer:
            writer.write(frame)
        if args.show:
            cv2.imshow("YOLOv5 + DeepSORT Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"✅ 跟踪完成！共处理 {frame_id} 帧")


if __name__ == "__main__":
    main()

"""手势标定工具：单独运行，采集手掌活动范围并写入 calibration.json。

为什么需要标定：不同人离摄像头的距离、手的活动幅度差别很大。默认映射框
（画面中央 22%~78% / 16%~84%）对很多人来说"手要抬很高才到屏幕顶部"，
或者"轻轻一动就飞到边缘"。标定后映射框贴合你自己的舒适活动范围，
手感会明显变好。

用法::

    python -m tools.calibrate              # 15 秒采集
    python -m tools.calibrate --seconds 25
    python -m tools.calibrate --reset      # 删除标定，恢复默认

操作：把手掌放在画面里，慢慢画"米"字（上下左右各到极限），
让采集覆盖你实际会用的活动范围。结束后按 5%~95% 分位裁剪，
避免少数离群点把范围撑爆。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from starflight.config import CALIBRATION_PATH
from starflight.render.text import blit
from starflight.vision.camera import Camera
from starflight.vision.gestures import Calibration, draw_hand, palm_center
from starflight.vision.hand_tracker import HandTracker

WINDOW = "Starflight 手势标定"


def _bar(frame: np.ndarray, x: int, y: int, w: int, h: int, frac: float, color) -> None:
    cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 70), -1)
    cv2.rectangle(frame, (x, y), (x + int(w * max(0.0, min(1.0, frac))), y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (110, 110, 125), 1, cv2.LINE_AA)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="手势活动范围标定")
    ap.add_argument("--seconds", type=float, default=15.0, help="采集时长（秒）")
    ap.add_argument("--camera", type=int, default=0, help="摄像头序号")
    ap.add_argument("--reset", action="store_true", help="删除已有标定，恢复默认映射")
    args = ap.parse_args(argv)

    cal_path = Path(CALIBRATION_PATH)
    if args.reset:
        if cal_path.exists():
            cal_path.unlink()
            print(f"已删除 {cal_path}")
        else:
            print("没有找到标定文件，已经是默认映射")
        return 0

    cam = Camera(index=args.camera, width=640, height=480, fps=30, mirror=True)
    if not cam.start():
        print("摄像头打不开。检查是否被其他程序占用，或试试 --camera 1")
        return 1

    tracker = HandTracker(max_hands=1, model_complexity=1)
    tracker.start()

    xs: list[float] = []
    ys: list[float] = []
    start = time.perf_counter()
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 720, 540)
        while True:
            frame, fid = cam.latest()
            if frame is not None:
                tracker.submit(frame, fid)
            hand = tracker.latest()

            now = time.perf_counter()
            remain = max(0.0, args.seconds - (now - start))
            done = remain <= 0.0

            view = frame.copy() if frame is not None else np.zeros((480, 640, 3), np.uint8)

            if hand.present and hand.landmarks:
                draw_hand(view, hand.landmarks, (80, 240, 255), 2)
                px, py = palm_center(hand.landmarks)
                if not done:
                    xs.append(px)
                    ys.append(py)
                hh, ww = view.shape[:2]
                cv2.circle(view, (int(px * ww), int(py * hh)), 9, (80, 240, 255), -1, cv2.LINE_AA)

            # 顶部标题
            cv2.rectangle(view, (0, 0), (view.shape[1], 74), (12, 8, 14), -1)
            title = (
                "采集完成！按 S 保存 / 按 R 重来"
                if done
                else "手掌在画面里慢慢画『米』字，覆盖你的活动范围"
            )
            blit(view, title, 12, 12, 19, (255, 240, 80), 1.0, "lt")
            blit(
                view,
                f"已采集 {len(xs)} 帧 · 剩余 {remain:4.1f}s",
                12, 44, 15, (190, 190, 190), 0.9, "lt",
            )

            # 进度条
            _bar(view, 12, 82, 300, 10, 1.0 - remain / max(0.001, args.seconds), (80, 240, 255))

            # 实时范围预览
            if len(xs) >= 8:
                lo_x, hi_x = (float(v) for v in np.percentile(xs, [5, 95]))
                lo_y, hi_y = (float(v) for v in np.percentile(ys, [5, 95]))
                h, w = view.shape[:2]
                cv2.rectangle(
                    view,
                    (int(lo_x * w), int(lo_y * h)),
                    (int(hi_x * w), int(hi_y * h)),
                    (120, 255, 150), 2, cv2.LINE_AA,
                )
                blit(
                    view,
                    f"X {lo_x:.2f}~{hi_x:.2f}   Y {lo_y:.2f}~{hi_y:.2f}",
                    12, h - 34, 15, (120, 255, 150), 0.95, "lt",
                )

            blit(view, "按 Q 放弃", view.shape[1] - 12, view.shape[0] - 34, 15, (150, 150, 160), 0.9, "rt")

            cv2.imshow(WINDOW, view)
            key = cv2.waitKeyEx(1) & 0xFFFF
            if key in (ord("q"), ord("Q"), 27):
                print("已放弃，未保存")
                return 0
            if done and key in (ord("r"), ord("R")):
                xs.clear()
                ys.clear()
                start = time.perf_counter()
            if done and key in (ord("s"), ord("S"), 13, 32):
                break
            # 采集够了也允许直接退出
            if not done and len(xs) > 4000:
                break
    finally:
        tracker.stop()
        cam.stop()
        cv2.destroyAllWindows()

    if len(xs) < 30:
        print(f"样本太少（{len(xs)}），标定失败。请把手放进画面重试。")
        return 1

    lo_x, hi_x = (float(v) for v in np.percentile(xs, [5, 95]))
    lo_y, hi_y = (float(v) for v in np.percentile(ys, [5, 95]))
    span_x, span_y = hi_x - lo_x, hi_y - lo_y
    if span_x < 0.14 or span_y < 0.14:
        print(
            f"活动范围太小（X {span_x:.2f} / Y {span_y:.2f}，需要 >= 0.14）。"
            "请把手活动范围放大一些，或离摄像头近一点。"
        )
        return 1

    cal = Calibration(x0=lo_x, x1=hi_x, y0=lo_y, y1=hi_y)
    cal.save()
    print(f"标定已保存：{cal_path}")
    print(f"  X {lo_x:.3f} ~ {hi_x:.3f}   Y {lo_y:.3f} ~ {hi_y:.3f}")
    print(f"  样本 {len(xs)} 帧")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

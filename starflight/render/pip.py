"""画中画：把摄像头画面缩小叠在角落，并画出手部骨架。

它的作用不只是"炫"，而是**让玩家建立手与飞船的映射感** —— 手势操控最难的是
"我动多少，飞船动多少"的直觉校准，看到自己的手和标定框会快很多。
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import DESIGN_H, DESIGN_W, PALETTE
from ..vision.gestures import draw_hand

C_CYAN = PALETTE["cyan"]
C_GREEN = PALETTE["green"]


class PiP:
    """画中画窗口（位置可切换：右下 / 左下 / 隐藏）。"""

    def __init__(self, width: int = 240, margin: int = 18) -> None:
        self.width = int(width)
        self.margin = int(margin)
        self.visible = True
        self.corner = "br"  # br / bl / tr / tl

    def toggle(self) -> None:
        self.visible = not self.visible

    def cycle_corner(self) -> None:
        order = ["br", "bl", "tr", "tl"]
        self.corner = order[(order.index(self.corner) + 1) % len(order)]

    # ---------------------------------------------------------------- 绘制
    def draw(
        self,
        frame: np.ndarray,
        cam_frame: np.ndarray | None,
        hand=None,
        calibration=None,
        gest=None,
        alpha: float = 1.0,
    ) -> None:
        if not self.visible:
            return

        if cam_frame is not None and cam_frame.size > 0:
            ch, cw = cam_frame.shape[:2]
            w = self.width
            h = int(w * ch / max(cw, 1))
            small = cv2.resize(cam_frame, (w, h), interpolation=cv2.INTER_AREA)
        else:
            # 无摄像头：画一个占位框，仍然显示手势提示
            w, h = self.width, int(self.width * 0.75)
            small = np.zeros((h, w, 3), dtype=np.uint8)
            cv2.rectangle(small, (2, 2), (w - 3, h - 3), (40, 40, 50), 1)
            cv2.putText(small, "NO CAM", (w // 2 - 32, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 90, 100), 1)

        # 手部骨架画在缩略图上（坐标是归一化的，直接乘缩略图尺寸）
        if hand is not None and getattr(hand, "present", False) and getattr(hand, "landmarks", None) is not None:
            draw_hand(small, np.asarray(hand.landmarks), C_CYAN, 1)

        # 标定框
        if calibration is not None:
            x0 = int(calibration.x0 * w)
            x1 = int(calibration.x1 * w)
            y0 = int(calibration.y0 * h)
            y1 = int(calibration.y1 * h)
            cv2.rectangle(small, (x0, y0), (x1, y1), (90, 220, 120), 1, cv2.LINE_AA)

        # 手势指示点：掌心在标定框中的相对位置
        if gest is not None and getattr(gest, "present", False):
            px = int(gest.raw_x * w)
            py = int(gest.raw_y * h)
            cv2.circle(small, (px, py), 5, C_GREEN, -1, cv2.LINE_AA)
            cv2.circle(small, (px, py), 9, C_GREEN, 1, cv2.LINE_AA)
            if gest.open_palm:
                cv2.putText(small, "BOOST", (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 240, 80), 1)

        # 位置
        m = self.margin
        if self.corner == "br":
            x, y = DESIGN_W - w - m, DESIGN_H - h - m
        elif self.corner == "bl":
            x, y = m, DESIGN_H - h - m
        elif self.corner == "tr":
            x, y = DESIGN_W - w - m, m
        else:
            x, y = m, m

        self._blend(frame, small, x, y, alpha)
        # 边框
        cv2.rectangle(frame, (x - 1, y - 1), (x + w, y + h), tuple(int(c * alpha) for c in C_CYAN), 1, cv2.LINE_AA)
        # 角标
        for cx, cy, dx, dy in (
            (x - 1, y - 1, 1, 1),
            (x + w, y - 1, -1, 1),
            (x - 1, y + h, 1, -1),
            (x + w, y + h, -1, -1),
        ):
            cv2.line(frame, (cx, cy), (cx + 14 * dx, cy), tuple(int(c * alpha) for c in C_CYAN), 2, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + 14 * dy), tuple(int(c * alpha) for c in C_CYAN), 2, cv2.LINE_AA)

    @staticmethod
    def _blend(frame: np.ndarray, small: np.ndarray, x: int, y: int, alpha: float) -> None:
        h, w = small.shape[:2]
        fh, fw = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(fw, x + w), min(fh, y + h)
        if x0 >= x1 or y0 >= y1:
            return
        sx0, sy0 = x0 - x, y0 - y
        sub = small[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)]
        roi = frame[y0:y1, x0:x1]
        cv2.addWeighted(sub, alpha, roi, 1.0 - alpha, 0, dst=roi)

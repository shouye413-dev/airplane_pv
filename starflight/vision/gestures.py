"""手势解码：把 21 个关键点变成"飞船想去哪、要不要开盾、要不要开火"。

管线（每一帧）::

    关键点 → 掌心/手掌尺度 → 归一化到标定操作框
           → One Euro 滤波（抗抖、低延迟）
           → 屏幕坐标目标
    关键点 → 指尖伸展度 → 握拳 / 捏合 / 张手（带连续帧去抖）

所有几何量都用"手掌尺度"归一化，所以手离摄像头远一点近一点、手大手小都不影响判定。
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

from ..config import (
    CALIBRATION_PATH,
    DEFAULT_GESTURE_MAP,
    DESIGN_H,
    DESIGN_W,
    FOLLOW_DEFAULT,
    GESTURE_ACTIONS,
    GESTURE_NAMES,
    MUSIC_DEFAULT,
)
from ..mathx import OneEuro2D, clamp, clamp01, inv_lerp

# MediaPipe 关键点索引
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

PALM_POINTS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
FINGERS = (
    (INDEX_PIP, INDEX_TIP),
    (MIDDLE_PIP, MIDDLE_TIP),
    (RING_PIP, RING_TIP),
    (PINKY_PIP, PINKY_TIP),
)

# 默认操作框：画面中央区域。手在框内移动即可覆盖整个屏幕。
DEFAULT_BOX = {"x0": 0.22, "x1": 0.78, "y0": 0.16, "y1": 0.84}


def _clean_gesture_map(raw) -> dict:
    """把存档里的手势绑定洗成合法映射。

    存档可能被手改坏、可能是旧版本写的、可能两个动作绑了同一个手势。
    规则：未知动作/未知手势直接丢掉；同一个手势只能绑一个动作，
    后出现的覆盖前面的（保证一帧解码出的布尔值不会触发两个动作）。
    """
    out: dict = {}
    used: set = set()
    if isinstance(raw, dict):
        for action in GESTURE_ACTIONS:
            name = raw.get(action)
            if name not in GESTURE_NAMES or name in used:
                continue
            out[action] = name
            used.add(name)
    # 没绑上的动作先补它自己的默认手势，默认手势被占了再按顺序找空位。
    # 顺序反过来的话，一次非法存档会把"爆发"从张掌挪到握拳，玩家的
    # 手势习惯被悄悄改掉——补默认要优先认默认值。
    for action in GESTURE_ACTIONS:
        if action in out:
            continue
        pref = DEFAULT_GESTURE_MAP.get(action)
        if pref in GESTURE_NAMES and pref not in used:
            out[action] = pref
            used.add(pref)
            continue
        for name in GESTURE_NAMES:
            if name not in used:
                out[action] = name
                used.add(name)
                break
    return out


@dataclass
class Calibration:
    """手势 → 屏幕的映射范围。"""

    x0: float = DEFAULT_BOX["x0"]
    x1: float = DEFAULT_BOX["x1"]
    y0: float = DEFAULT_BOX["y0"]
    y1: float = DEFAULT_BOX["y1"]
    # 手感参数
    min_cutoff: float = 1.35
    beta: float = 0.045
    # 跟随速度档位 0..1：越大越跟手。真正生效的是映射出的弹簧刚度
    # （见 config.follow_to_stiffness），这里只存档位，方便玩家跨次启动保留手感。
    follow: float = FOLLOW_DEFAULT
    # 背景音乐音量 0..1。和手势无关，但它跟手感参数一样属于"玩家口味"，
    # 放同一个存档里最省事——不必为了调个音量再开一份配置文件。
    music: float = MUSIC_DEFAULT
    # 手势自定义：游戏动作 → 手势名。改完存进 calibration.json，下次启动还在。
    # 用 field(default_factory=...) 而不是直接引用 DEFAULT_GESTURE_MAP，
    # 否则所有实例会共享同一个 dict，改一个实例会污染默认值。
    gesture_map: dict = field(default_factory=lambda: dict(DEFAULT_GESTURE_MAP))

    def clamp_box(self) -> "Calibration":
        self.x0 = clamp(self.x0, 0.0, 0.9)
        self.x1 = clamp(self.x1, self.x0 + 0.08, 1.0)
        self.y0 = clamp(self.y0, 0.0, 0.9)
        self.y1 = clamp(self.y1, self.y0 + 0.08, 1.0)
        return self

    def to_dict(self) -> dict:
        return {
            "x0": round(self.x0, 4),
            "x1": round(self.x1, 4),
            "y0": round(self.y0, 4),
            "y1": round(self.y1, 4),
            "min_cutoff": self.min_cutoff,
            "beta": self.beta,
            "follow": self.follow,
            "music": self.music,
            "gesture_map": dict(self.gesture_map),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        cal = cls(
            x0=float(d.get("x0", DEFAULT_BOX["x0"])),
            x1=float(d.get("x1", DEFAULT_BOX["x1"])),
            y0=float(d.get("y0", DEFAULT_BOX["y0"])),
            y1=float(d.get("y1", DEFAULT_BOX["y1"])),
            min_cutoff=float(d.get("min_cutoff", 1.35)),
            beta=float(d.get("beta", 0.045)),
            follow=float(d.get("follow", FOLLOW_DEFAULT)),
            music=float(d.get("music", MUSIC_DEFAULT)),
            gesture_map=_clean_gesture_map(d.get("gesture_map")),
        )
        # 旧版把 follow 当作一阶平滑系数（默认 14.0），语义完全不同。
        # 遇到这种 >1 的历史值不猜映射，直接回默认档位，免得老存档一升级就跳到最快。
        if not 0.0 <= cal.follow <= 1.0:
            cal.follow = FOLLOW_DEFAULT
        cal.music = clamp(cal.music, 0.0, 1.0)
        return cal.clamp_box()

    # -------------------------------------------------------- 持久化
    def save(self, path: str = CALIBRATION_PATH) -> bool:
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
            return True
        except OSError:
            return False

    @classmethod
    def load(cls, path: str = CALIBRATION_PATH) -> "Calibration":
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return cls.from_dict(json.load(fh))
        except (OSError, ValueError):
            return cls()


@dataclass
class GestureState:
    """一帧解码后的游戏输入。"""

    present: bool = False
    # 目标屏幕坐标（设计分辨率下）
    x: float = DESIGN_W * 0.5
    y: float = DESIGN_H * 0.78
    # 标定框内的归一化位置（0..1）：0=框左/上，1=框右/下。
    # 游戏输入直接用这个，避免"屏幕反投影"再引入一层误差——
    # 手到框边就恰好对应可玩区的边界，手感才是一比一的。
    nx: float = 0.5
    ny: float = 0.5
    raw_x: float = 0.5
    raw_y: float = 0.5
    openness: float = 0.0
    fist: bool = False
    pinch: bool = False
    open_palm: bool = False
    fist_amount: float = 0.0
    pinch_amount: float = 0.0
    lost_time: float = 0.0
    updated_at: float = 0.0


# ---------------------------------------------------------------- 几何工具
def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:2] - b[:2]))


def palm_center(lm: np.ndarray) -> np.ndarray:
    """掌心：腕关节与四个掌指关节的加权平均（腕权重略低）。"""
    pts = lm[list(PALM_POINTS), :2]
    w = np.array([0.24, 0.21, 0.21, 0.19, 0.15], dtype=np.float32)
    return (pts * w[:, None]).sum(axis=0)


def hand_scale(lm: np.ndarray) -> float:
    """手掌尺度：腕到中指掌指关节的距离，用来归一化所有长度量。"""
    s = _dist(lm[WRIST], lm[MIDDLE_MCP])
    if s < 1e-5:
        s = max(_dist(lm[WRIST], lm[PINKY_MCP]), 1e-3)
    return s


def finger_openness(lm: np.ndarray, scale: float) -> float:
    """四指平均伸展度：0=完全握拳，1=完全张开。

    判定依据是"指尖比近节指骨离腕更远多少"，用掌宽归一化后映射到 0..1，
    比单纯比较距离更抗手部旋转。
    """
    vals = []
    for pip, tip in FINGERS:
        d_tip = _dist(lm[tip], lm[WRIST])
        d_pip = _dist(lm[pip], lm[WRIST])
        # 指尖相对近节指骨的"超出量"
        ratio = (d_tip - d_pip) / max(scale, 1e-6)
        # 握拳时约 -0.25，张开时约 +0.85
        vals.append(clamp01(inv_lerp(-0.18, 0.72, ratio)))
    return float(np.mean(vals)) if vals else 0.0


def pinch_amount(lm: np.ndarray, scale: float) -> float:
    """捏合度：拇指尖与食指尖的距离，0=贴合，1=完全分开。"""
    d = _dist(lm[THUMB_TIP], lm[INDEX_TIP]) / max(scale, 1e-6)
    return clamp01(inv_lerp(0.28, 0.95, d))


# ---------------------------------------------------------------- 解码器
class GestureDecoder:
    """把 HandFrame 序列解码为 GestureState。"""

    def __init__(self, calibration: Calibration | None = None) -> None:
        self.cal = (calibration or Calibration()).clamp_box()
        self.filter = OneEuro2D(self.cal.min_cutoff, self.cal.beta, 1.0)
        self.reset()

    def reset(self) -> None:
        self.filter.reset()
        self._fist_frames = 0
        self._open_frames = 0
        self._pinch_frames = 0
        self._palm_frames = 0
        self._fist = False
        self._pinch = False
        self._palm = False
        self._last_seen = 0.0
        self._smooth_open = 0.0
        self._smooth_pinch = 1.0
        self._have_pos = False

    # -------------------------------------------------------- 标定
    def set_calibration(self, cal: Calibration) -> None:
        self.cal = cal.clamp_box()
        self.filter = OneEuro2D(self.cal.min_cutoff, self.cal.beta, 1.0)
        self._have_pos = False

    # -------------------------------------------------------- 主入口
    def update(self, hand, now: float | None = None) -> GestureState:
        """hand 为 HandFrame；返回解码后的状态。"""
        now = time.perf_counter() if now is None else now
        st = GestureState(updated_at=now)

        if not hand.present or hand.landmarks is None:
            # 手丢失：保持最后的平滑值，累计丢失时间
            self._fist_frames = 0
            self._open_frames = 0
            self._pinch_frames = 0
            self._fist = False
            self._pinch = False
            st.present = False
            st.lost_time = now - self._last_seen if self._last_seen else 1e9
            st.fist = False
            st.pinch = False
            st.open_palm = False
            return st

        lm = np.asarray(hand.landmarks, dtype=np.float32)
        if lm.shape[0] < 21:
            st.present = False
            st.lost_time = now - self._last_seen if self._last_seen else 1e9
            return st

        self._last_seen = now
        scale = hand_scale(lm)
        center = palm_center(lm)

        # --- 位置：归一化 → 操作框 → 屏幕 ---
        nx = clamp01(float(center[0]))
        ny = clamp01(float(center[1]))
        fx, fy = self.filter(nx, ny, now)

        margin_x = DESIGN_W * 0.06
        margin_y = DESIGN_H * 0.10
        # 框内归一化位置（0..1）：这是喂给游戏的真正目标
        tx = clamp01((fx - self.cal.x0) / max(self.cal.x1 - self.cal.x0, 1e-6))
        ty = clamp01((fy - self.cal.y0) / max(self.cal.y1 - self.cal.y0, 1e-6))
        sx = margin_x + (DESIGN_W - 2 * margin_x) * tx
        sy = margin_y + (DESIGN_H - 2 * margin_y) * ty
        if not self._have_pos:
            # 首次出现直接落位，避免从屏幕中心"飞"过去
            self.filter.reset()
            fx, fy = self.filter(nx, ny, now)
            tx = clamp01((fx - self.cal.x0) / max(self.cal.x1 - self.cal.x0, 1e-6))
            ty = clamp01((fy - self.cal.y0) / max(self.cal.y1 - self.cal.y0, 1e-6))
            sx = margin_x + (DESIGN_W - 2 * margin_x) * tx
            sy = margin_y + (DESIGN_H - 2 * margin_y) * ty
            self._have_pos = True

        # --- 手势：连续帧去抖 ---
        openness = finger_openness(lm, scale)
        pin = pinch_amount(lm, scale)

        self._smooth_open = self._smooth_open + (openness - self._smooth_open) * 0.35
        self._smooth_pinch = self._smooth_pinch + (pin - self._smooth_pinch) * 0.35

        # 握拳：伸展度低，且不是捏合（捏合时食指也是弯的）
        want_fist = self._smooth_open < 0.22 and self._smooth_pinch > 0.30
        want_open = self._smooth_open > 0.42
        self._fist_frames = self._fist_frames + 1 if want_fist else 0
        self._open_frames = self._open_frames + 1 if want_open else 0
        if not self._fist and self._fist_frames >= 3:
            self._fist = True
        elif self._fist and self._open_frames >= 3:
            self._fist = False

        # 捏合：拇指食指贴合（需要不是握拳）
        want_pinch = self._smooth_pinch < 0.20 and not self._fist
        self._pinch_frames = self._pinch_frames + 1 if want_pinch else 0
        if not self._pinch and self._pinch_frames >= 2:
            self._pinch = True
        elif self._pinch and self._smooth_pinch > 0.34:
            self._pinch = False

        # 张掌：五指全开、且不是握拳也不是捏合。用来触发爆发加速。
        # 阈值比"解除握拳"的 0.42 更高，避免握拳松开的一瞬间误判成张掌。
        want_palm = self._smooth_open > 0.55 and not self._fist and self._smooth_pinch > 0.28
        self._palm_frames = self._palm_frames + 1 if want_palm else 0
        if not self._palm and self._palm_frames >= 3:
            self._palm = True
        elif self._palm and self._smooth_open < 0.40:
            self._palm = False

        st.present = True
        st.x = sx
        st.y = sy
        st.nx = tx
        st.ny = ty
        st.raw_x = nx
        st.raw_y = ny
        st.openness = self._smooth_open
        st.fist_amount = 1.0 - self._smooth_open
        st.pinch_amount = 1.0 - self._smooth_pinch
        st.fist = self._fist
        st.pinch = self._pinch
        st.open_palm = self._palm
        st.lost_time = 0.0
        return st


# ---------------------------------------------------------------- 关键点绘制（调试/画中画用）
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def draw_hand(frame: np.ndarray, lm: np.ndarray, color=(255, 240, 80), thickness: int = 2) -> None:
    """在 BGR 图像上画出骨架（原地修改）。"""
    import cv2

    h, w = frame.shape[:2]
    pts = [(int(p[0] * w), int(p[1] * h)) for p in lm[:21]]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, thickness, cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = 4 if i in (WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_TIP) else 2
        cv2.circle(frame, p, r, (255, 255, 255), -1, cv2.LINE_AA)

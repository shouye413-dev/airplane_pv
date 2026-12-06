"""HUD：分数、船体、能量、波次、连击、提示、暂停/结束界面。

HUD 全部画在**设计分辨率**上，因此坐标可以写死。为了保持"轻科技感"：
* 细线框 + 圆角矩形，不用实心大色块；
* 重要数字带发光（draw_glow_text）；
* 连击有环形倒计时，能量条带分段刻度。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..config import (
    DESIGN_H,
    DESIGN_W,
    EVENT_COLOR,
    GESTURE_ACTIONS,
    PALETTE,
    RING_STACK_MAX,
)
from ..mathx import clamp, clamp01, ease_out_cubic, format_score, format_time
from .text import blit, draw_glow_text, measure_width

C_CYAN = PALETTE["cyan"]
C_WHITE = PALETTE["white"]
C_GREY = PALETTE["grey"]
C_RED = PALETTE["red"]
C_AMBER = PALETTE["amber"]
C_GREEN = PALETTE["green"]
C_MAGENTA = PALETTE["magenta"]


def _panel(frame: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.32, radius: int = 10) -> None:
    """半透明圆角面板。"""
    if alpha <= 0.0:
        return
    overlay = frame.copy()
    cv2.rectangle(overlay, (x + radius, y), (x + w - radius, y + h), (18, 10, 14), -1)
    cv2.rectangle(overlay, (x, y + radius), (x + w, y + h - radius), (18, 10, 14), -1)
    for cx, cy in (
        (x + radius, y + radius),
        (x + w - radius, y + radius),
        (x + radius, y + h - radius),
        (x + w - radius, y + h - radius),
    ):
        cv2.circle(overlay, (cx, cy), radius, (18, 10, 14), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)


def _bar(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    ratio: float,
    color: tuple[int, int, int],
    segments: int = 0,
    bg_alpha: float = 0.45,
) -> None:
    ratio = clamp01(ratio)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (30, 30, 38), -1)
    cv2.addWeighted(overlay, bg_alpha, frame, 1.0 - bg_alpha, 0, dst=frame)
    fw = int(w * ratio)
    if fw > 0:
        cv2.rectangle(frame, (x, y), (x + fw, y + h), color, -1)
        # 顶部高光
        hi = tuple(min(255, int(c * 1.35) + 20) for c in color)
        cv2.line(frame, (x, y + 1), (x + fw, y + 1), hi, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (x, y), (x + w, y + h), (90, 90, 100), 1, cv2.LINE_AA)
    if segments > 1:
        for i in range(1, segments):
            sx = x + int(w * i / segments)
            cv2.line(frame, (sx, y), (sx, y + h), (20, 20, 26), 1)


# ---------------------------------------------------------------- 主 HUD
def draw_hud(frame: np.ndarray, world, t: float) -> None:
    snap = world.hud_snapshot()
    _draw_score(frame, snap, t)
    draw_ring_stack(frame, snap, t)
    draw_event_banner(frame, snap, t)
    _draw_boost(frame, snap, t)
    _draw_wave(frame, snap, t)
    _draw_combo(frame, world, t)
    if world.state == "playing" and snap.get("countdown", 0.0) > 0.0:
        draw_countdown(frame, snap, t)
    elif world.state == "playing" and world.ship.stun > 0.0:
        _draw_stun_hint(frame, world, t)


def _draw_score(frame: np.ndarray, snap: dict, t: float) -> None:
    draw_glow_text(frame, format_score(snap["score"]), 40, 30, 44, C_WHITE, 1.0, "lt", 0.5)
    # 打破纪录的过程中实时跟着涨，而不是等结算时才更新
    best_now = max(int(snap["best"]), int(snap["score"]))
    best_col = C_AMBER if best_now > int(snap["best"]) else C_GREY
    blit(frame, f"最高 {format_score(best_now)}", 42, 86, 20, best_col, 0.9, "lt")
    blit(frame, f"时间 {format_time(snap['elapsed'])}", 42, 112, 18, C_GREY, 0.75, "lt")
    blit(frame, f"速度 {snap['speed']:.0f}", 42, 136, 18, C_GREY, 0.6, "lt")


def draw_ring_stack(frame: np.ndarray, snap: dict, t: float) -> None:
    """速度行右侧：叠速层数。没叠到层就不占位。

    光环把速度叠起来之后，玩家必须能一眼看出"我现在叠了几层、还有多久掉"。
    层数用点，剩余时间用点下方的细横条——横条缩完就掉一层，读起来是倒计时。
    """
    stack = int(snap.get("ring_stack", 0))
    if stack <= 0:
        return
    hold = clamp01(float(snap.get("ring_hold", 0.0)))
    mul = float(snap.get("ring_mul", 1.0))
    x = 132
    y = 136
    pulse = 0.55 + 0.45 * math.sin(t * 7.0)
    blit(frame, f"×{mul:.2f}", x, y, 18, C_CYAN, 0.85 + 0.15 * pulse, "lt")
    for i in range(RING_STACK_MAX):
        cx = x + 62 + i * 12
        cy = y + 11
        if i < stack:
            cv2.circle(frame, (cx, cy), 4, C_CYAN, -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (cx, cy), 4, (70, 70, 82), 1, cv2.LINE_AA)
    # 掉层倒计时：只画在当前层数的点下面，长度 = 剩余保持时间
    if stack > 0:
        bx = x + 62
        bw = max(0, int((RING_STACK_MAX * 12 - 12) * hold))
        if bw > 0:
            cv2.line(frame, (bx, y + 22), (bx + bw, y + 22), (200, 210, 230), 1, cv2.LINE_AA)


def draw_event_banner(frame: np.ndarray, snap: dict, t: float) -> None:
    """屏幕上方的事件横幅：名字 + 剩余进度条。

    事件是这一局的节奏变化，玩家要能提前知道"现在是什么、还剩多久"。
    收尾 2 秒闪烁提示即将结束，淡入淡出跟随 intensity。
    """
    key = snap.get("event_key") or ""
    if not key:
        return
    ratio = clamp01(float(snap.get("event_ratio", 0.0)))
    inten = clamp01(float(snap.get("event_intensity", 0.0)))
    if inten <= 0.01:
        return
    col = EVENT_COLOR.get(key, C_CYAN)
    label = snap.get("event_label") or key
    a = inten
    if ratio < 0.14:
        a *= 0.55 + 0.45 * (0.5 + 0.5 * math.sin(t * 18.0))
    cx = DESIGN_W / 2
    # y 必须让开顶部的"第 N 波"（基线 26、字高到 52）与连击环（顶边 106）：
    # 78 起排，字压 65~91，进度条落在 102，三段互不相撞。
    y = 78
    bw, bh = 240, 4
    draw_glow_text(frame, label, cx, y, 26, col, a, "cc", 0.35)
    bx = int(cx - bw / 2)
    by = int(y + 24)
    cv2.line(frame, (bx, by), (bx + bw, by), (46, 46, 56), 1, cv2.LINE_AA)
    fill = int(bw * (1.0 - ratio))
    if fill > 0:
        cv2.line(frame, (bx, by), (bx + fill, by), tuple(int(c * a) for c in col), 2, cv2.LINE_AA)


def draw_countdown(frame: np.ndarray, snap: dict, t: float) -> None:
    """开局倒计时：大字 3 / 2 / 1，带一圈收拢的进度环。

    用 ceil 而不是 round——3.0 秒那一瞬间就要显示 "3"，round 会先闪一个 "3"
    再跳 "2" 的中间态；ceil 让每一秒的显示窗口都是整整一秒。
    """
    left = float(snap.get("countdown", 0.0))
    if left <= 0.0:
        return
    n = int(math.ceil(left))
    frac = left - math.floor(left)      # 1 → 0，本秒剩余
    # 0.34 而不是 0.42：飞船停在屏幕 438 附近，倒计时环压在船身上会看不清。
    cx, cy = DESIGN_W / 2, DESIGN_H * 0.34
    # 数字每跳一次弹一下：刚进新的一秒时 frac 接近 1
    pop = 1.0 + 0.22 * ease_out_cubic(clamp01(frac))
    # 字号固定：跟着 pop 缩放会让 draw_glow_text 每帧换一个缓存键，
    # 96px 光晕重烘焙一次就要 1ms 以上，倒计时那三秒白扔掉一半帧。
    draw_glow_text(frame, str(n), cx, cy, 96, C_WHITE, 0.94, "cc", 0.55)
    r = int(74 * pop)
    cv2.ellipse(frame, (int(cx), int(cy)), (r, r), -90, 0, 360,
                (58, 58, 70), 3, cv2.LINE_AA)
    cv2.ellipse(frame, (int(cx), int(cy)), (r, r), -90, 0, int(360 * frac),
                C_CYAN, 3, cv2.LINE_AA)
    blit(frame, "准备", cx, cy + 92, 22, C_CYAN, 0.85, "ct")


def _draw_stun_hint(frame: np.ndarray, world, t: float) -> None:
    """撞击锁定：整个世界停摆的两秒，屏幕中下方闪一行提示 + 剩余秒数。"""
    a = 0.5 + 0.5 * math.sin(t * 16.0)
    left = max(0.0, float(getattr(world.ship, "stun", 0.0)))
    blit(frame, "撞 击 · 时间静止", DESIGN_W / 2, DESIGN_H - 96, 22, C_RED,
         0.4 + 0.45 * a, "ct")
    blit(frame, f"{left:.1f}", DESIGN_W / 2, DESIGN_H - 68, 26, C_RED,
         0.55 + 0.35 * a, "ct")


# 定身期间整幅画面的冷调 LUT：不动手的话玩家分不清"世界停了"和"掉帧了"。
# 用查表而不是逐像素运算——1280×720 三通道 LUT 实测 0.82ms，只在定身那两秒
# 走这条分支，平时零成本。
_STUN_LUT: dict[float, np.ndarray] = {}


def _stun_lut(amount: float) -> np.ndarray:
    key = round(amount, 2)
    lut = _STUN_LUT.get(key)
    if lut is None:
        a = max(0.0, min(1.0, float(amount)))
        # 蓝通道几乎不动、红通道压得最狠：整体往冷里偏，像"时间结霜"。
        gain = (1.0 - 0.34 * a, 1.0 - 0.16 * a, 1.0 - 0.04 * a)
        bias = (4.0 * a, 10.0 * a, 18.0 * a)
        lut = np.zeros((1, 256, 3), dtype=np.uint8)
        for c in range(3):
            lut[0, :, c] = np.clip(
                np.arange(256, dtype=np.float32) * gain[c] + bias[c], 0.0, 255.0
            ).astype(np.uint8)
        _STUN_LUT[key] = lut
    return lut


def draw_stun_freeze(frame: np.ndarray, amount: float) -> None:
    """定身期间的冷调压暗。amount 0..1，由剩余锁定时间推出来。"""
    if amount <= 0.02:
        return
    cv2.LUT(frame, _stun_lut(amount), dst=frame)


def _draw_boost(frame: np.ndarray, snap: dict, t: float) -> None:
    """加速能量条：贴着屏幕左下角，唯一一条资源条。

    护盾/开火删掉后"能量"只剩内部自回、玩家既不消耗也不管理，条子留着只会
    让人以为还有东西要管，所以整条删了；加速是唯一玩家能主动操作、且需要
    等满才能用的资源，位置直接顶到底部。
    """
    x, y, w, h = 40, DESIGN_H - 44, 260, 12
    ratio = clamp01(float(snap.get("boost_ratio", 0.0)))
    full = ratio >= 0.999
    boosting = bool(snap.get("boosting", False))
    if boosting:
        col = C_WHITE
    elif full:
        # 满格呼吸：只推亮蓝通道，红绿跟着走会把条子闪成白色
        pulse = 0.5 + 0.5 * math.sin(t * 9.0)
        col = (255, int(120 + 90 * pulse), int(40 + 70 * pulse))
    else:
        col = (255, 128, 52)           # BGR 冷蓝，和青色能量条拉开
    _bar(frame, x, y, w, h, ratio, col, segments=20)
    blit(frame, "加速", x, y - 20, 15, C_GREY, 0.85, "lt")
    if boosting:
        blit(frame, "爆 发 中", x + w + 10, y - 6, 17, C_WHITE, 1.0, "lt")
    elif full:
        blit(frame, "满 · 可爆发", x + w + 10, y - 6, 16, C_AMBER, 1.0, "lt")


def _draw_wave(frame: np.ndarray, snap: dict, t: float) -> None:
    text = f"第 {snap['wave']} 波"
    draw_glow_text(frame, text, DESIGN_W / 2, 26, 24, C_CYAN, 0.85, "ct", 0.35)


def _draw_combo(frame: np.ndarray, world, t: float) -> None:
    combo = world.combo
    if combo <= 0:
        return
    cx, cy = DESIGN_W / 2, 132
    mult = world.multiplier
    # 环形倒计时
    r = 26
    cv2.circle(frame, (int(cx), int(cy)), r, (40, 40, 50), 3, cv2.LINE_AA)
    end_deg = int(360 * clamp01(world.combo_ratio))
    if end_deg > 0:
        col = C_MAGENTA if mult < 2.0 else (255, 200, 120)
        cv2.ellipse(frame, (int(cx), int(cy)), (r, r), -90, 0, end_deg, col, 3, cv2.LINE_AA)
    draw_glow_text(frame, f"x{mult:.1f}", cx, cy, 22, C_WHITE, 1.0, "cc", 0.3)
    blit(frame, f"连击 {combo}", cx, cy + 36, 18, C_MAGENTA, 0.95, "ct")


# ---------------------------------------------------------------- 提示条
def draw_toast(frame: np.ndarray, text: str, t: float, duration: float = 1.6, color=C_CYAN) -> None:
    """屏幕中上方的短提示（如"近距擦身 +50"）。"""
    if t >= duration:
        return
    p = t / duration
    a = 1.0 if p < 0.6 else 1.0 - (p - 0.6) / 0.4
    y = 246 - ease_out_cubic(min(1.0, p * 3.0)) * 26
    draw_glow_text(frame, text, DESIGN_W / 2, y, 26, color, a, "ct", 0.4)


# ---------------------------------------------------------------- 画面边框
def _build_attenuation(w: int, h: int, strength: float, scan_alpha: float) -> np.ndarray:
    """生成"保留系数"图：value/255 就是该像素要乘的亮度比例。

    暗角与扫描线合并进同一张 uint8 图，因此整屏只需一次 ``cv2.multiply``
    （uint8 走查表，比 float32 快 30 倍以上）。
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.52
    d = np.sqrt(((xx - cx) / (w * 0.62)) ** 2 + ((yy - cy) / (h * 0.66)) ** 2)
    dark = np.clip((d - 0.55) / 0.75, 0.0, 1.0) ** 1.5 * strength
    keep = 1.0 - dark
    if scan_alpha > 0.0:
        keep[::3] *= (1.0 - scan_alpha)
    keep8 = np.clip(np.rint(keep * 255.0), 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(keep8, cv2.COLOR_GRAY2BGR)


def draw_vignette(
    frame: np.ndarray, strength: float = 0.55, scan_alpha: float = 0.05
) -> None:
    """暗角 + 扫描线：一次乘法同时完成，让视线聚焦画面中心。"""
    h, w = frame.shape[:2]
    key = (w, h, round(strength, 2), round(scan_alpha, 3))
    keep3 = _VIGNETTE_CACHE.get(key)
    if keep3 is None:
        keep3 = _build_attenuation(w, h, strength, scan_alpha)
        _VIGNETTE_CACHE[key] = keep3
    cv2.multiply(frame, keep3, dst=frame, scale=1.0 / 255.0)


_VIGNETTE_CACHE: dict[tuple, np.ndarray] = {}


# ---------------------------------------------------------------- 爆发加速
_BOOST_MASK: dict[tuple, np.ndarray] = {}

# 沿半径逐级放大的采样步长与权重：近的占大头、远的只留一点点，
# 这样叠出来是一条"往中心收缩的光尾"，而不是整体糊掉。
_BOOST_TAPS = (
    (1.000, 0.46),
    (1.045, 0.26),
    (1.110, 0.16),
    (1.200, 0.12),
)


def _boost_mask(w: int, h: int) -> np.ndarray:
    """边缘强、中心 0 的径向权重（CV_32FC1，0..1）。

    中心必须保持清晰：船体和瞄准都在这儿，整屏一起糊会把"我在冲"读成
    "镜头失焦"。权重从半径 0.22 开始起坡，四角到 1.0。
    """
    key = (w, h)
    m = _BOOST_MASK.get(key)
    if m is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.5) / (w * 0.5)
        ny = (yy - h * 0.5) / (h * 0.5)
        r = np.sqrt(nx * nx + ny * ny)
        t = np.clip((r - 0.22) / 0.86, 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        m = np.ascontiguousarray(t, dtype=np.float32)
        _BOOST_MASK[key] = m
    return m


_BOOST_W = {}


def _boost_weights(w: int, h: int, amount: float) -> tuple[np.ndarray, np.ndarray]:
    """按当前 amount 生成 (mask, inv) 两份权重，缓冲区复用。

    每帧都调用，所以不能每次重新分配：两份 1280x720 的 float32 是 7MB，
    分配 + 清零的开销比计算本身还大。``np.multiply(..., out=)`` 原地写。
    """
    key = (w, h)
    bufs = _BOOST_W.get(key)
    if bufs is None:
        bufs = (np.empty((h, w), np.float32), np.empty((h, w), np.float32))
        _BOOST_W[key] = bufs
    mask, inv = bufs
    np.multiply(_boost_mask(w, h), amount, out=mask)
    np.subtract(1.0, mask, out=inv)
    return mask, inv


def draw_boost_warp(frame: np.ndarray, amount: float) -> None:
    """爆发加速的径向拖影：沿半径多级放大采样再叠回去。

    单次"放大一份再混一半"只是整体变糊，读成失焦。速度感来自**沿半径
    方向的连续光尾**——同一像素在若干级缩放上各取一次，近的权重高，就
    得到一条从边缘向中心拖出的短尾。

    整条链路都在半分辨率上做：拖影本来就是模糊的，全分辨率看不出差别，
    成本差四倍。``blendLinear`` 只收 CV_32FC1 权重，蒙版按半分辨率缓存。
    """
    a = clamp01(amount)
    if a <= 0.02:
        return
    h, w = frame.shape[:2]
    hw, hh = max(1, w // 3), max(1, h // 3)
    # 降采样用 INTER_LINEAR：拖影本来就要糊，INTER_AREA 在这种倍数上
    # 贵三倍（1.04ms vs 0.10ms）而看不出区别。
    half = cv2.resize(frame, (hw, hh), interpolation=cv2.INTER_LINEAR)
    cx, cy = hw * 0.5, hh * 0.5
    acc = cv2.addWeighted(half, _BOOST_TAPS[0][1], half, 0.0, 0.0)
    for z, wgt in _BOOST_TAPS[1:]:
        # 只放大 a 份：a=1 时是完整拖影，a→0 时退化成原图
        zz = 1.0 + (z - 1.0) * a
        m = np.array([[zz, 0.0, cx * (1.0 - zz)],
                      [0.0, zz, cy * (1.0 - zz)]], np.float32)
        warp = cv2.warpAffine(half, m, (hw, hh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        acc = cv2.addWeighted(acc, 1.0, warp, wgt, 0.0)
    # 拖影层缩回全分辨率后，再和**原始帧**按蒙版混合。
    # 不能拿降采样过的 half 当"清晰"那一侧：中心蒙版虽然是 0，但 half
    # 已经把 3px 的线糊成 1px，放大回来整屏都是软的——船体和 HUD 一起糊。
    dragged = cv2.resize(acc, (w, h), interpolation=cv2.INTER_LINEAR)
    # blendLinear(src1, src2, w1, w2) = src1*w1 + src2*w2。
    # 蒙版中心 0、四角 1：原图配 inv、拖影配 mask。
    # 权重用 np 带 out= 原地算：cv2.multiply 每次都新分配一块 1280x720 的
    # float32（1.34ms），np 复用缓存缓冲只要 0.10ms，差 13 倍。
    mask, inv = _boost_weights(w, h, a)
    frame[:] = cv2.blendLinear(frame, dragged, inv, mask)


class BoostStreaks:
    """爆发加速时从画面中心向外飞出的径向光条。

    为什么不能只靠"整屏径向模糊"：深空背景大面积是纯暗，模糊暗色还是暗色，
    星点被糊开只会变暗——观感是失焦，不是速度。速度感来自**沿半径方向
    运动的高对比亮线**，所以这里直接画。

    每条线有独立的半径、长度、速度、亮度；半径超过画面外接半径就重生到
    中心附近。``amount`` 同时控制透明度、速度倍率与线长，0 时整体不可见。
    """

    N = 120
    R_MIN = 0.16

    def __init__(self, seed: int = 17) -> None:
        rng = np.random.default_rng(seed)
        self.ang = rng.uniform(0.0, math.tau, self.N)
        self.rad = rng.uniform(0.0, 1.0, self.N) ** 0.75
        self.spd = rng.uniform(0.55, 1.55, self.N)
        self.len = rng.uniform(0.045, 0.155, self.N)
        self.bri = rng.uniform(0.35, 1.00, self.N)
        self.wid = rng.integers(1, 3, self.N)
        self._buf: np.ndarray | None = None
        self._shape: tuple | None = None

    def draw(self, frame: np.ndarray, amount: float, dt: float) -> None:
        a = clamp01(amount)
        if a <= 0.02:
            return
        h, w = frame.shape[:2]
        if self._shape != (h, w):
            self._buf = np.zeros((h, w, 3), dtype=np.uint8)
            self._shape = (h, w)
        buf = self._buf
        buf[:] = 0

        cx, cy = w * 0.5, h * 0.5
        rmax = math.hypot(cx, cy) * 1.06
        # 速度倍率：爆发时线往外飞得更快
        self.rad += dt * self.spd * (0.35 + 1.35 * a) * 0.85
        wrap = self.rad > 1.0
        if wrap.any():
            n = int(wrap.sum())
            rng = np.random.default_rng(int(self.rad[wrap].sum() * 1e6) & 0xFFFF)
            self.ang[wrap] = rng.uniform(0.0, math.tau, n)
            self.rad[wrap] = rng.uniform(0.0, 0.10, n)
            self.spd[wrap] = rng.uniform(0.55, 1.55, n)
            self.len[wrap] = rng.uniform(0.045, 0.155, n)
            self.bri[wrap] = rng.uniform(0.35, 1.00, n)
            self.wid[wrap] = rng.integers(1, 3, n)

        # 半径归一化后乘 rmax；中心一小块留空，别糊住船体
        r0 = (self.R_MIN + self.rad * (1.0 - self.R_MIN)) * rmax
        seg = self.len * rmax * (0.55 + 0.85 * a)
        ca = np.cos(self.ang)
        sa = np.sin(self.ang)
        for i in range(self.N):
            rr = r0[i]
            if rr > rmax:
                continue
            x0 = int(cx + ca[i] * rr)
            y0 = int(cy + sa[i] * rr)
            x1 = int(cx + ca[i] * (rr + seg[i]))
            y1 = int(cy + sa[i] * (rr + seg[i]))
            b = self.bri[i] * a
            if b < 0.03:
                continue
            # 冷白偏青，尾部略暗——同一条线画两段做出渐变
            col = (int(210 * b), int(235 * b), int(255 * b))
            cv2.line(buf, (x0, y0), (x1, y1), col, int(self.wid[i]), cv2.LINE_8)
        cv2.add(frame, buf, dst=frame)


def draw_scanlines(frame: np.ndarray, alpha: float = 0.06) -> None:
    """极淡的扫描线（已并入 draw_vignette，保留此函数供单独调用）。"""
    if alpha <= 0.0:
        return
    h = frame.shape[0]
    frame[::3] = (frame[::3].astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


# ---------------------------------------------------------------- 全屏界面
def draw_title(frame: np.ndarray, t: float, best: int) -> None:
    """开始界面。布局自上而下：标题 / 副标题 / 开始提示 / 操作说明 / 最高分。"""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (10, 4, 8), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, dst=frame)

    draw_glow_text(frame, "星 际 穿 越", w / 2, h * 0.24, 72, C_CYAN, 1.0, "cc", 0.55)
    draw_glow_text(frame, "S T A R F L I G H T", w / 2, h * 0.335, 26, C_GREY, 0.9, "cc", 0.25)

    # 提示：呼吸闪烁
    a = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(t * 3.2))
    draw_glow_text(frame, "按 空格 / 挥手 开始", w / 2, h * 0.47, 30, C_WHITE, a, "cc", 0.3)

    lines = [
        "手掌移动 · 控制飞船",
        "握拳 / 捏合 / 张掌 · 可自定义为爆发",
        "键盘也可玩：方向键移动 / B 爆发",
    ]
    y = h * 0.615
    for i, ln in enumerate(lines):
        blit(frame, ln, w / 2, y + i * 30, 19, C_GREY, 0.85, "ct")

    blit(frame, "G 设置 · [ ] 调节跟随速度", w / 2, h * 0.815, 17, C_CYAN, 0.8, "ct")

    if best > 0:
        blit(frame, f"历史最高 {format_score(best)}", w / 2, h * 0.88, 20, C_AMBER, 0.95, "ct")


# ---------------------------------------------------------------- 暂停菜单
# 暂停界面从"一行快捷键提示"改成可选菜单：继续 / 游戏设置 / 重新开始 / 退出。
# 界面和命中测试共用下面两张表，画出来的项和点到的项永远对得上。
PAUSE_ITEMS = (
    ("继 续", "resume"),
    ("游戏设置", "settings"),
    ("重新开始", "restart"),
    ("退 出", "quit"),
)
PAUSE_ITEM_W = 300
PAUSE_ITEM_H = 46
PAUSE_ITEM_GAP = 6


def pause_menu_rects() -> list[tuple[int, int, int, int]]:
    """暂停菜单每一项在设计分辨率下的可点矩形（x, y, w, h）。"""
    n = len(PAUSE_ITEMS)
    x = int(DESIGN_W * 0.5 - PAUSE_ITEM_W * 0.5)
    y0 = int(DESIGN_H * 0.5 - n * PAUSE_ITEM_H * 0.5 + 40)
    return [
        (x, y0 + i * PAUSE_ITEM_H, PAUSE_ITEM_W, PAUSE_ITEM_H - PAUSE_ITEM_GAP)
        for i in range(n)
    ]


def draw_pause(
    frame: np.ndarray,
    t: float,
    reason: str = "",
    by_hand: bool = False,
    sel: int = 0,
) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (8, 4, 6), -1)
    cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, dst=frame)

    draw_glow_text(frame, "已 暂 停", w / 2, h * 0.20, 52, C_WHITE, 1.0, "cc", 0.4)
    if by_hand:
        # 手不见了导致的自动暂停：说清"怎么自动恢复"，否则玩家以为卡死
        b = 0.5 + 0.5 * math.sin(t * 3.0)
        blit(
            frame, "看不到手 · 把手掌放回摄像头画面里会自动继续",
            w / 2, h * 0.30, 19, C_AMBER, 0.55 + 0.45 * b, "ct",
        )
    elif reason:
        blit(frame, reason, w / 2, h * 0.30, 19, C_AMBER, 0.9, "ct")

    rects = pause_menu_rects()
    sel = int(sel) % len(rects)
    for i, (label, _action) in enumerate(PAUSE_ITEMS):
        x, y, bw, bh = rects[i]
        on = i == sel
        if on:
            _panel(frame, x, y, bw, bh, 0.55, 8)
            cv2.rectangle(
                frame, (x, y), (x + bw, y + bh),
                tuple(int(c) for c in C_CYAN), 1, cv2.LINE_AA,
            )
            blit(frame, ">", x + 16, y + bh / 2, 22, C_CYAN, 1.0, "lc")
        blit(
            frame, label, x + bw / 2, y + bh / 2,
            22 if on else 20,
            C_WHITE if on else C_GREY,
            1.0 if on else 0.78,
            "cc",
        )

    blit(
        frame, "↑ ↓ 选择 · 回车确认 · 鼠标可直接点",
        w / 2, h * 0.86, 16, C_GREY, 0.8, "ct",
    )


# ---------------------------------------------------------------- 设置面板
SETTINGS_PW = 430
SETTINGS_SLIDER_ROWS = 4        # 跟随速度 / 平滑 / 响应 / 音乐
SETTINGS_ROWS = SETTINGS_SLIDER_ROWS + len(GESTURE_ACTIONS)  # 加上手势绑定行
SETTINGS_BASE_PH = 410  # 四行滑条 + 分割线占掉的高度


def settings_panel_h() -> int:
    """面板高度跟着手势行数走——只剩"爆发"一个动作时别留一大片空白。"""
    return SETTINGS_BASE_PH + len(GESTURE_ACTIONS) * 30 + 62


SETTINGS_PH = settings_panel_h()


def settings_panel_origin() -> tuple[int, int]:
    return int(DESIGN_W - SETTINGS_PW - 34), int(DESIGN_H * 0.12)


def settings_slider_rects() -> list[tuple[int, int, int, int]]:
    """四条滑条在设计分辨率下的矩形，供鼠标直接拖动定位。"""
    px, py = settings_panel_origin()
    bw = SETTINGS_PW - 40
    return [(px + 20, py + 78 + i * 80, bw, 12) for i in range(SETTINGS_SLIDER_ROWS)]


def gesture_row_rects() -> list[tuple[int, int, int, int]]:
    """手势绑定行在设计分辨率下的矩形。

    行高取 26 而不是 30：文字行距 30 是排版用的，点击区域要略窄一点，
    否则相邻两行会重叠，点谁都可能选中上一行。
    """
    px, py = settings_panel_origin()
    return [(px + 16, py + 406 + i * 30, SETTINGS_PW - 32, 26) for i in range(len(GESTURE_ACTIONS))]


def draw_settings(
    frame: np.ndarray,
    follow: float,
    gesture_map: dict | None = None,
    sel: int = 0,
    min_cutoff: float = 1.35,
    beta: float = 0.045,
    music: float = 0.55,
    capturing: bool = False,
    live_gesture: str = "",
) -> None:
    """设置面板：四条滑条（三条手感 + 音乐音量）+ 手势绑定。

    四类行是同一套鼠标/键盘操作（↑↓ 选行、←→ 调节滑条、回车/点击捕获手势），
    所以"灵敏度调不动"不会再出现——原来只有 [ ] 一个入口，连按二十次才到头。
    capturing=True 时手势行进入捕获态，live_gesture 是当前识别到的手势中文名。
    """
    from ..config import (
        FOLLOW_MAX,
        FOLLOW_MIN,
        GESTURE_ACTION_LABEL,
        GESTURE_NAME_LABEL,
        follow_label,
        follow_to_stiffness,
    )

    px, py = settings_panel_origin()
    pw, ph = SETTINGS_PW, settings_panel_h()
    _panel(frame, px, py, pw, ph, 0.62, 12)
    cv2.rectangle(
        frame, (px, py), (px + pw, py + ph),
        tuple(int(c) for c in C_CYAN), 1, cv2.LINE_AA,
    )
    blit(frame, "设 置", px + 20, py + 14, 22, C_CYAN, 1.0, "lt")
    blit(frame, "↑ ↓ 选行 · ← → 调节 · 回车 捕获", px + pw - 20, py + 20, 15, C_GREY, 0.8, "rt")

    sel = int(sel) % SETTINGS_ROWS
    bars = settings_slider_rects()
    rows = (
        (
            "跟随速度",
            follow,
            f"{follow_label(follow)}  {int(round(follow * 100))}%",
            f"刚度 {follow_to_stiffness(follow):.0f}（{FOLLOW_MIN:.0f}~{FOLLOW_MAX:.0f}）· 越大越贴手",
        ),
        (
            "平滑",
            (min_cutoff - 0.30) / (4.0 - 0.30),
            f"{min_cutoff:.2f}",
            "越小越跟手、越大越稳（手感延迟也越大）",
        ),
        (
            "响应",
            beta / 0.30,
            f"{beta:.3f}",
            "越大越跟手、也越容易抖（0 表示不做速度补偿）",
        ),
        (
            "音乐",
            music,
            f"{int(round(music * 100))}%",
            "背景音乐音量 · 0 就是关掉（环境底噪不受影响）",
        ),
    )

    for i, (name, ratio, value, hint) in enumerate(rows):
        ry = py + 50 + i * 80
        on = i == sel
        if on:
            blit(frame, ">", px + 10, ry + 8, 17, C_CYAN, 1.0, "lt")
        blit(frame, name, px + 22, ry, 18, C_WHITE if on else C_GREY, 1.0 if on else 0.85, "lt")
        blit(frame, value, px + pw - 20, ry, 18, C_AMBER, 1.0, "rt")
        bx, by, bw, bh = bars[i]
        _bar(frame, bx, by, bw, bh, clamp01(ratio), C_CYAN if on else (110, 120, 130), segments=10)
        if on:
            # 滑条上的游标：不画的话"当前值在哪"只能靠读数字
            kx = int(bx + clamp01(ratio) * (bw - 1))
            cv2.line(frame, (kx, by - 3), (kx, by + bh + 3),
                     tuple(int(c) for c in C_WHITE), 2, cv2.LINE_AA)
        blit(frame, hint, px + 20, py + 98 + i * 80, 14, C_GREY, 0.8, "lt")

    cv2.line(
        frame, (px + 20, py + 368), (px + pw - 20, py + 368),
        tuple(int(c) for c in (70, 70, 84)), 1, cv2.LINE_AA,
    )
    blit(frame, "手势绑定", px + 20, py + 378, 18, C_WHITE, 0.95, "lt")
    blit(frame, "回车 / 点击 捕获 · 1-3 快速切换", px + pw - 20, py + 380, 15, C_GREY, 0.85, "rt")

    gmap = gesture_map or {}
    row_rects = gesture_row_rects()
    for i, action in enumerate(GESTURE_ACTIONS):
        ry = py + 410 + i * 30
        on = (SETTINGS_SLIDER_ROWS + i) == sel
        if on:
            # 选中行描个框：手势行没有滑条，不给视觉反馈就看不出"选中了哪一行"，
            # 按回车时玩家不知道自己在改哪个动作。
            rx, ry0, rw, rh = row_rects[i]
            cv2.rectangle(
                frame, (rx, ry0), (rx + rw, ry0 + rh),
                tuple(int(c) for c in C_CYAN), 1, cv2.LINE_AA,
            )
            blit(frame, ">", px + 6, ry + 3, 15, C_CYAN, 1.0, "lt")
        blit(frame, f"{i + 1}", px + 24, ry, 17, C_CYAN, 0.9, "lt")
        blit(
            frame, GESTURE_ACTION_LABEL.get(action, action),
            px + 46, ry, 17, C_WHITE if on else C_GREY, 0.95 if on else 0.85, "lt",
        )
        if on and capturing:
            blit(frame, f"摆出手势…  {live_gesture or '—'}", px + pw - 22, ry, 17,
                 C_WHITE, 1.0, "rt")
        else:
            name = gmap.get(action, "")
            blit(
                frame, GESTURE_NAME_LABEL.get(name, "未绑定"),
                px + pw - 22, ry, 17, C_AMBER, 1.0, "rt",
            )

    cv2.line(
        frame, (px + 20, py + ph - 46), (px + pw - 20, py + ph - 46),
        tuple(int(c) for c in (70, 70, 84)), 1, cv2.LINE_AA,
    )
    blit(frame, "B 爆发 · [ ] 也可调跟随速度", px + 20, py + ph - 30, 14, C_GREY, 0.8, "lt")
    blit(frame, "ESC 关闭设置", px + pw - 20, py + ph - 30, 14, C_GREY, 0.78, "rt")


def draw_game_over(frame: np.ndarray, world, t: float, appear: float) -> None:
    """结束界面，appear 从 0 到 1 做入场动画。"""
    h, w = frame.shape[:2]
    a = ease_out_cubic(clamp01(appear))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (6, 2, 6), -1)
    cv2.addWeighted(overlay, 0.70 * a, frame, 1.0 - 0.70 * a, 0, dst=frame)

    if appear < 0.15:
        return

    snap = world.hud_snapshot()
    y = h * 0.26
    draw_glow_text(frame, "任 务 失 败", w / 2, y, 52, C_RED, a, "cc", 0.5)

    # 分数面板
    pw, ph = 460, 250
    px, py = int(w / 2 - pw / 2), int(h * 0.38)
    _panel(frame, px, py, pw, ph, 0.55 * a, 14)
    cv2.rectangle(frame, (px, py), (px + pw, py + ph), tuple(int(c * a) for c in C_CYAN), 1, cv2.LINE_AA)

    rows = [
        ("得分", format_score(snap["score"]), C_WHITE),
        ("最高", format_score(max(snap["best"], snap["score"])), C_AMBER),
        ("存活", format_time(snap["elapsed"]), C_GREY),
        ("击毁", str(snap["kills"]), C_GREY),
        ("擦身", str(snap["near_misses"]), C_MAGENTA),
    ]
    for i, (k, v, col) in enumerate(rows):
        yy = py + 26 + i * 42
        blit(frame, k, px + 32, yy, 20, C_GREY, a * 0.9, "lt")
        blit(frame, v, px + pw - 32, yy, 26 if i < 2 else 20, col, a, "rt")

    if appear > 0.5:
        b = 0.5 + 0.5 * math.sin(t * 3.0)
        blit(frame, "按 R 再来一次 · 按 Q 退出", w / 2, py + ph + 46, 22, C_WHITE, 0.45 + 0.5 * b, "ct")


def draw_gesture_debug(frame: np.ndarray, gest, fps: float, infer_fps: float) -> None:
    """左下角的调试信息（--debug 时显示）。"""
    lines = [
        f"FPS {fps:5.1f}  推理 {infer_fps:5.1f}",
        f"手 {'有' if gest.present else '无'}  x={gest.x:6.1f} y={gest.y:6.1f}",
        f"张开 {gest.openness:.2f}  捏合 {gest.pinch_amount:.2f}",
        f"握拳 {'是' if gest.fist else '否'}  捏合 {'是' if gest.pinch else '否'}",
    ]
    y = 190
    for i, ln in enumerate(lines):
        blit(frame, ln, 22, y + i * 22, 16, C_GREY, 0.9, "lt")

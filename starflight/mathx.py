"""数学与信号处理工具。

这里放的都是"手感"相关的东西：滤波、弹簧、缓动、角度。
游戏的顺滑度几乎全部由这些函数决定，所以它们被单独抽出来并配有测试。
"""

from __future__ import annotations

import math
from typing import Iterable

TAU = math.pi * 2.0


# ---------------------------------------------------------------- 基础
def clamp(v: float, lo: float, hi: float) -> float:
    """把 v 限制在 [lo, hi]。"""
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def lerp(a: float, b: float, t: float) -> float:
    """线性插值。"""
    return a + (b - a) * t


def inv_lerp(a: float, b: float, v: float) -> float:
    """v 在 [a,b] 中的归一化位置（未裁剪）。a==b 时返回 0。"""
    if abs(b - a) < 1e-12:
        return 0.0
    return (v - a) / (b - a)


def remap(v: float, a: float, b: float, c: float, d: float) -> float:
    """把 v 从区间 [a,b] 线性映射到 [c,d]。"""
    return c + (d - c) * inv_lerp(a, b, v)


def remap_clamped(v: float, a: float, b: float, c: float, d: float) -> float:
    return c + (d - c) * clamp01(inv_lerp(a, b, v))


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp01(inv_lerp(edge0, edge1, x))
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_cubic(t: float) -> float:
    t = clamp01(t)
    return t * t * t


def ease_out_back(t: float, overshoot: float = 1.70158) -> float:
    t = clamp01(t) - 1.0
    return 1.0 + t * t * ((overshoot + 1.0) * t + overshoot)


def pulse(t: float, hz: float = 1.0, phase: float = 0.0) -> float:
    """0..1 的正弦脉动。"""
    return 0.5 + 0.5 * math.sin((t * hz + phase) * TAU)


def approach(current: float, target: float, rate: float, dt: float) -> float:
    """指数趋近（帧率无关）。rate 越大越快。"""
    if dt <= 0.0:
        return current
    k = 1.0 - math.exp(-rate * dt)
    return current + (target - current) * k


def move_towards(current: float, target: float, max_delta: float) -> float:
    if abs(target - current) <= max_delta:
        return target
    return current + math.copysign(max_delta, target - current)


# ---------------------------------------------------------------- 角度
def wrap_angle(a: float) -> float:
    """把角度规范到 (-pi, pi]。"""
    a = math.fmod(a + math.pi, TAU)
    if a < 0.0:
        a += TAU
    return a - math.pi


def angle_delta(a: float, b: float) -> float:
    """从 a 到 b 的最短角度差。"""
    return wrap_angle(b - a)


def angle_in_sector(angle: float, center: float, half_width: float) -> bool:
    """angle 是否落在以 center 为中心、半宽为 half_width 的扇区内。"""
    return abs(wrap_angle(angle - center)) <= half_width


# ---------------------------------------------------------------- One Euro 滤波
class _LowPass:
    """一阶低通，alpha 由截止频率与 dt 决定。"""

    def __init__(self) -> None:
        self.y: float | None = None

    def reset(self, y: float | None = None) -> None:
        self.y = y

    def __call__(self, x: float, alpha: float) -> float:
        if self.y is None:
            self.y = x
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y


class OneEuroFilter:
    """One Euro 滤波器（Casiez et al. 2012）。

    静止时用低截止频率获得强平滑（消除手抖），
    快速移动时按速度提高截止频率以获得低延迟。
    这就是"手不动不抖、手一挥就跟得上"的关键。
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x = _LowPass()
        self._dx = _LowPass()
        self._prev: float | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()
        self._prev = None
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (TAU * max(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def __call__(self, x: float, t: float) -> float:
        dt = 1.0 / 60.0 if self._t_prev is None else max(t - self._t_prev, 1e-4)
        self._t_prev = t

        if self._prev is None:
            self._prev = x
            self._x.reset(x)
            self._dx.reset(0.0)
            return x

        dx = (x - self._prev) / dt
        self._prev = x

        dx_hat = self._dx(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        return self._x(x, self._alpha(cutoff, dt))


class OneEuro2D:
    """二维 One Euro 滤波（两个独立通道）。"""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.05, d_cutoff: float = 1.0):
        self.fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x: float, y: float, t: float) -> tuple[float, float]:
        return self.fx(x, t), self.fy(y, t)


# ---------------------------------------------------------------- 弹簧
class Spring:
    """临界阻尼弹簧（帧率无关的半隐式欧拉）。"""

    def __init__(self, stiffness: float = 90.0, damping: float = 1.0, value: float = 0.0):
        self.stiffness = float(stiffness)
        self.damping = float(damping)
        self.value = float(value)
        self.velocity = 0.0

    def reset(self, value: float) -> None:
        self.value = float(value)
        self.velocity = 0.0

    def update(self, target: float, dt: float) -> float:
        if dt <= 0.0:
            return self.value
        # 子步进保证高速时不发散
        steps = max(1, int(math.ceil(dt / 0.008)))
        h = dt / steps
        for _ in range(steps):
            accel = (target - self.value) * self.stiffness - self.velocity * 2.0 * math.sqrt(
                self.stiffness
            ) * self.damping
            self.velocity += accel * h
            self.value += self.velocity * h
        return self.value


class Spring2D:
    """二维弹簧，用于飞船的"质量感"跟随。"""

    def __init__(self, stiffness: float = 90.0, damping: float = 1.0):
        self.sx = Spring(stiffness, damping)
        self.sy = Spring(stiffness, damping)

    def reset(self, x: float, y: float) -> None:
        self.sx.reset(x)
        self.sy.reset(y)

    @property
    def x(self) -> float:
        return self.sx.value

    @property
    def y(self) -> float:
        return self.sy.value

    def update(self, tx: float, ty: float, dt: float) -> tuple[float, float]:
        return self.sx.update(tx, dt), self.sy.update(ty, dt)


# ---------------------------------------------------------------- 其它
def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def format_score(score: int) -> str:
    """1234567 -> '1,234,567'"""
    return f"{int(score):,}"


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"

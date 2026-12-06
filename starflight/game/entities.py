"""游戏实体（真 3D）：飞船、陨石、无人机、能量球、激光栅栏。

坐标系：右手系，+X 右、+Y 上，飞船朝 -Z 飞。飞船固定在 z = RAIL_Z(0)，
障碍从 z = SPAWN_Z(-46) 生成、z 递增飞向飞船，超过 CULL_Z 剔除。

碰撞用**线段-点最近距离**：障碍每帧沿 z 移动的距离可能远大于自身半径，
逐帧做球体相交会漏判。正确做法是把障碍这一帧的位移当成一条线段，
求线段到飞船（一个点）的最近距离——这是「穿越平面法」在 3D 下的推广，
一次判定、零漏检，而且不依赖任何平面近似。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from ..config import (
    CULL_Z,
    GATE_HOLE_R,
    GATE_TUBE_R,
    MAX_BOOST,
    PLAY_X,
    PLAY_Y_MAX,
    PLAY_Y_MIN,
    RAIL_Z,
    RING_HOLE_R,
    RING_TUBE_R,
    SHIP_R3,
    SPAWN_Z,
)


# ---------------------------------------------------------------- 几何工具
def segment_point_distance(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    """线段 ab 到点 p 的最近距离。a==b 时退化成点距。"""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float((p - a) @ ab) / denom
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return float(np.linalg.norm(p - (a + ab * t)))


def _rand_axis(rng: random.Random) -> np.ndarray:
    v = np.array(
        [rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)], dtype=np.float64
    )
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.array([0.0, 1.0, 0.0])
    return v / n


# ---------------------------------------------------------------- 障碍
@dataclass
class Obstacle:
    """一个 3D 障碍。位置 (x, y, z)，碰撞半径 r。"""

    kind: str                    # rock / drone / orb / gate
    x: float
    y: float
    z: float
    r: float
    prev_x: float = 0.0
    prev_y: float = 0.0
    prev_z: float = 0.0
    rot: np.ndarray = field(default_factory=lambda: np.zeros(3))
    spin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    base_x: float = 0.0
    base_y: float = 0.0
    drift_amp_x: float = 0.0
    drift_amp_y: float = 0.0
    drift_freq: float = 1.0
    drift_phase: float = 0.0
    gap_angle: float = 0.0       # gate 的缺口角度（在 xy 平面上，从 +X 起算）
    gap_half: float = 0.44
    hp: int = 1
    flash: float = 0.0
    dead: bool = False
    born: float = 0.0
    seed: int = 0
    scale: float = 1.0           # 渲染缩放（陨石外形随机大小）
    speed_mul: float = 1.0       # 迎面速度倍率（陨石分小/中/大三档，小的更快）
    size_class: str = ""         # 陨石体型档：small / mid / large（空=旧的不分档）
    min_dist: float = 1e9        # 飞行过程中到飞船的最近距离（擦身判定用）
    near_missed: bool = False    # 擦身是否已计分（避免重复计数）

    def __post_init__(self) -> None:
        if self.prev_x == 0.0 and self.prev_y == 0.0 and self.prev_z == 0.0:
            self.prev_x, self.prev_y, self.prev_z = self.x, self.y, self.z
        if self.base_x == 0.0:
            self.base_x = self.x
        if self.base_y == 0.0:
            self.base_y = self.y

    # ---------------------------------------------------------- 位置
    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @property
    def prev_pos(self) -> np.ndarray:
        return np.array([self.prev_x, self.prev_y, self.prev_z], dtype=np.float64)

    @property
    def passed(self) -> bool:
        """是否已经飞过飞船（z 超过飞船平面）。"""
        return self.z > RAIL_Z

    # ---------------------------------------------------------- 更新
    def advance(self, dt: float, speed: float, now: float) -> None:
        """沿 +Z 前进，无人机额外做 xy 平面漂移。"""
        self.prev_x, self.prev_y, self.prev_z = self.x, self.y, self.z
        # 每颗陨石可以有自己的迎面速度倍率：小石更快，大石更慢。
        # 世界统一 speed 仍然只由波次/光环叠速/爆发决定，这里只是逐物体微调。
        self.z += speed * self.speed_mul * dt

        if self.kind == "drone":
            t = (now - self.born) * self.drift_freq + self.drift_phase
            self.x = self.base_x + math.sin(t) * self.drift_amp_x
            self.y = self.base_y + math.cos(t * 1.37) * self.drift_amp_y
        elif self.kind == "rock":
            # 陨石轻微横向漂移，让直飞不够
            if self.drift_amp_x:
                t = (now - self.born) * self.drift_freq + self.drift_phase
                self.x = self.base_x + math.sin(t) * self.drift_amp_x

        # 自转（渲染用）
        self.rot += self.spin * dt
        if self.flash > 0.0:
            self.flash = max(0.0, self.flash - dt * 5.0)

    # ---------------------------------------------------------- 判定
    def distance_to_ship(self, ship_pos: np.ndarray) -> float:
        """这一帧障碍扫过的线段到飞船的最近距离。"""
        return segment_point_distance(self.prev_pos, self.pos, ship_pos)

    def hit_ship(self, ship_pos: np.ndarray) -> bool:
        return self.distance_to_ship(ship_pos) < self.r + SHIP_R3

    def near_miss_ship(self, ship_pos: np.ndarray, range_extra: float) -> bool:
        d = self.distance_to_ship(ship_pos)
        return (self.r + SHIP_R3) <= d < (self.r + SHIP_R3 + range_extra)

    def hit_point(self, other_pos: np.ndarray, other_r: float) -> bool:
        """与其他球体（激光弹）的扫掠相交。"""
        return segment_point_distance(self.prev_pos, self.pos, other_pos) < self.r + other_r

    def gate_hit(self, ship_pos: np.ndarray) -> bool:
        """飞船穿越栅栏平面时，是否撞在环体上（而非缺口里）。"""
        if self.kind != "gate":
            return False
        # 障碍沿 +Z 飞向飞船，所以"穿越"是 prev_z <= RAIL_Z < z
        if not (self.prev_z <= ship_pos[2] < self.z):
            return False
        # 在栅栏平面上求飞船穿越点
        span = self.z - self.prev_z
        t = 0.0 if span < 1e-9 else (ship_pos[2] - self.prev_z) / span
        cx = self.prev_x + (self.x - self.prev_x) * t
        cy = self.prev_y + (self.y - self.prev_y) * t
        dx = ship_pos[0] - cx
        dy = ship_pos[1] - cy
        radial = math.hypot(dx, dy)
        # 落在环体内（缺口之外、环外径之内）就算撞上
        return radial > (GATE_HOLE_R - SHIP_R3)

    def gate_grazing(self, ship_pos: np.ndarray, slack: float = 0.16) -> bool:
        """从缺口边缘擦过。"""
        if self.kind != "gate":
            return False
        if not (self.prev_z <= ship_pos[2] < self.z):
            return False
        span = self.z - self.prev_z
        t = 0.0 if span < 1e-9 else (ship_pos[2] - self.prev_z) / span
        cx = self.prev_x + (self.x - self.prev_x) * t
        cy = self.prev_y + (self.y - self.prev_y) * t
        radial = math.hypot(ship_pos[0] - cx, ship_pos[1] - cy)
        edge = GATE_HOLE_R - SHIP_R3
        return edge <= radial < edge + slack


# ---------------------------------------------------------------- 工厂
# 陨石三档体型。每档的 r 区间、速度倍率、外形缩放、漂移强度都不同：
#   碎屑 small —— 小、快、飘，靠"提前量"躲，容错高（碰撞半径只有 0.44）
#   标准 mid   —— 基准速度，旧版陨石的平均手感
#   巨砾 large —— 大、慢、稳，占满视野，必须提前规划路线
# 速度倍率乘在世界速度上（波次速度 × 光环叠速 × 爆发），所以小石在爆发期
# 会非常快——这是刻意的代价，小石的碰撞半径只有大石的四成，横向余量大得多。
ROCK_CLASSES = {
    "small": {
        "r0": 0.30, "r_wave": 0.008, "r_cap": 0.40, "r_jit": 0.030,
        "speed_mul": 1.12, "scale": (0.70, 0.92), "drift_mul": 1.55,
        "drift_freq_mul": 1.25,
    },
    "mid": {
        "r0": 0.46, "r_wave": 0.014, "r_cap": 0.66, "r_jit": 0.050,
        "speed_mul": 1.00, "scale": (0.90, 1.12), "drift_mul": 1.00,
        "drift_freq_mul": 1.00,
    },
    "large": {
        "r0": 0.76, "r_wave": 0.018, "r_cap": 0.98, "r_jit": 0.060,
        "speed_mul": 0.82, "scale": (1.02, 1.24), "drift_mul": 0.60,
        "drift_freq_mul": 0.78,
    },
}


def pick_rock_class(rng: random.Random, wave: int) -> str:
    """按波次抽体型：越往后小碎屑越多，巨砾越少。

    第 1 波 0.20/0.55/0.25，第 5 波 0.38/0.45/0.17，第 8 波起封顶
    0.46/0.40/0.14——小石变多是难度曲线的一部分，但它不是靠血量堆的，
    是靠"看得晚、来得快"逼玩家提前量。
    """
    p_small = min(0.46, 0.16 + wave * 0.045)
    p_large = max(0.14, 0.28 - wave * 0.022)
    roll = rng.random()
    if roll < p_small:
        return "small"
    if roll < p_small + p_large:
        return "large"
    return "mid"


def make_rock(
    rng: random.Random,
    z: float,
    now: float,
    wave: int,
    radius_mul: float = 1.0,
    drift_mul: float = 1.0,
    drift_freq_mul: float = 1.0,
    size_class: str | None = None,
) -> Obstacle:
    if size_class not in ROCK_CLASSES:
        size_class = pick_rock_class(rng, wave)
    spec = ROCK_CLASSES[size_class]
    base = min(
        spec["r_cap"],
        spec["r0"] + wave * spec["r_wave"] + rng.uniform(-spec["r_jit"], spec["r_jit"]),
    )
    r = max(0.16, base * max(0.3, radius_mul))
    x = rng.uniform(-PLAY_X + r, PLAY_X - r)
    y = rng.uniform(PLAY_Y_MIN + r, PLAY_Y_MAX - r)
    drift = rng.uniform(0.0, 0.55) if rng.random() < 0.45 else 0.0
    drift *= spec["drift_mul"]
    s_lo, s_hi = spec["scale"]
    return Obstacle(
        kind="rock",
        x=x,
        y=y,
        z=z,
        r=r,
        base_x=x,
        base_y=y,
        drift_amp_x=drift * max(0.0, drift_mul),
        drift_freq=rng.uniform(0.5, 1.2)
        * spec["drift_freq_mul"]
        * max(0.05, drift_freq_mul),
        drift_phase=rng.uniform(0, math.tau),
        rot=np.array([rng.uniform(0, math.tau) for _ in range(3)]),
        spin=_rand_axis(rng) * rng.uniform(0.5, 1.9),
        born=now,
        seed=rng.randrange(1 << 30),
        scale=rng.uniform(s_lo, s_hi),
        speed_mul=spec["speed_mul"],
        size_class=size_class,
    )


def make_drone(rng: random.Random, z: float, now: float, wave: int) -> Obstacle:
    r = 0.34
    amp_x = min(1.9, rng.uniform(0.7, 1.3) + wave * 0.10)
    amp_y = min(1.0, rng.uniform(0.2, 0.5) + wave * 0.04)
    x = rng.uniform(-PLAY_X + amp_x, PLAY_X - amp_x)
    y = rng.uniform(PLAY_Y_MIN + amp_y, PLAY_Y_MAX - amp_y)
    return Obstacle(
        kind="drone",
        x=x,
        y=y,
        z=z,
        r=r,
        base_x=x,
        base_y=y,
        drift_amp_x=amp_x,
        drift_amp_y=amp_y,
        drift_freq=rng.uniform(1.0, 1.9),
        drift_phase=rng.uniform(0, math.tau),
        spin=np.array([0.0, rng.uniform(1.5, 3.0), 0.0]),
        born=now,
        seed=rng.randrange(1 << 30),
    )


def make_orb(rng: random.Random, z: float, now: float) -> Obstacle:
    r = 0.36
    return Obstacle(
        kind="orb",
        x=rng.uniform(-PLAY_X + r, PLAY_X - r),
        y=rng.uniform(PLAY_Y_MIN + r, PLAY_Y_MAX - r),
        z=z,
        r=r,
        spin=np.array([0.0, 1.4, 0.0]),
        born=now,
        seed=rng.randrange(1 << 30),
    )


def make_ring(
    rng: random.Random, z: float, now: float, hole_mul: float = 1.0
) -> Obstacle:
    """蓝色能量光环：可以穿过去的圆环，不碰撞、只给收益。

    和 gate 的区别：gate 是红色激光栅栏（撞到就掉血，必须从洞里钻），
    ring 是蓝色通道（不碰撞任何东西，穿过圆心就给能量 + 加速能量）。
    r 存的是外半径（含管），判定用洞半径 RING_HOLE_R。
    ``hole_mul`` 只放大洞（光环走廊事件里环心放大，避免叠层时被洞卡住）。
    """
    hole = RING_HOLE_R * max(0.5, hole_mul)
    cx = rng.uniform(-PLAY_X + hole * 0.60, PLAY_X - hole * 0.60)
    cy = rng.uniform(PLAY_Y_MIN + hole * 0.60, PLAY_Y_MAX - hole * 0.60)
    ob = Obstacle(
        kind="ring",
        x=cx,
        y=cy,
        z=z,
        r=hole + RING_TUBE_R,
        base_x=cx,
        base_y=cy,
        spin=np.array([0.0, 0.55, 0.0]),
        born=now,
        seed=rng.randrange(1 << 30),
    )
    ob.hole_mul = hole / RING_HOLE_R
    return ob


def make_gate(rng: random.Random, z: float, now: float, wave: int) -> Obstacle:
    """激光栅栏：xy 平面上的圆环，中间一个可穿过的洞。"""
    hole = max(1.02, GATE_HOLE_R - (wave - 4) * 0.075)
    # 洞心在整个可玩区域内随机（留出洞半径余量）
    cx = rng.uniform(-PLAY_X + hole * 0.55, PLAY_X - hole * 0.55)
    cy = rng.uniform(PLAY_Y_MIN + hole * 0.55, PLAY_Y_MAX - hole * 0.55)
    return Obstacle(
        kind="gate",
        x=cx,
        y=cy,
        z=z,
        r=hole + GATE_TUBE_R,
        base_x=cx,
        base_y=cy,
        born=now,
        seed=rng.randrange(1 << 30),
    )


# ---------------------------------------------------------------- 飞船
@dataclass
class Ship:
    """玩家飞船，位置 (x, y) 在 z = RAIL_Z 平面上。"""

    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    energy: float = 100.0
    invuln: float = 0.0
    stun: float = 0.0          # 撞击锁定剩余时间，>0 时输入无效、原地停住
    alive: bool = True
    bank: float = 0.0          # 侧倾（绕 Z 轴）
    pitch: float = 0.0         # 俯仰（绕 X 轴）
    thrust: float = 0.0
    stiffness: float = 92.0
    damping: float = 1.0
    boost_energy: float = MAX_BOOST   # 加速能量（与 energy 独立，满条才能爆发）
    boost_time: float = 0.0           # 剩余爆发时间（秒），>0 表示正在爆发

    def set_follow(self, stiffness: float) -> None:
        """运行时调整跟随刚度（玩家在设置里改"跟随速度"时调用）。

        只改刚度、不动速度与位置：调档位时飞船不会跳一下，手感是连续的。
        """
        self.stiffness = max(4.0, float(stiffness))

    def reset(self) -> None:
        self.x = self.y = 0.0
        self.vx = self.vy = 0.0
        self.energy = 100.0
        self.invuln = 0.0
        self.stun = 0.0
        self.alive = True
        self.bank = self.pitch = 0.0
        self.thrust = 0.0
        self.boost_energy = MAX_BOOST
        self.boost_time = 0.0

    @property
    def boosting(self) -> bool:
        return self.boost_time > 0.0

    @property
    def boost_ratio(self) -> float:
        return max(0.0, min(1.0, self.boost_energy / MAX_BOOST))

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y, RAIL_Z], dtype=np.float64)

    def update(self, tx: float, ty: float, dt: float) -> None:
        """临界阻尼弹簧跟随目标位置，让飞船有质量感。"""
        if dt <= 0.0:
            return
        # 子步进：大 dt 时保持稳定
        steps = max(1, min(8, int(dt / 0.008) + 1))
        h = dt / steps
        k = self.stiffness
        c = 2.0 * math.sqrt(k) * self.damping
        for _ in range(steps):
            ax = (tx - self.x) * k - self.vx * c
            ay = (ty - self.y) * k - self.vy * c
            self.vx += ax * h
            self.vy += ay * h
            self.x += self.vx * h
            self.y += self.vy * h

        self.x = max(-PLAY_X, min(PLAY_X, self.x))
        self.y = max(PLAY_Y_MIN, min(PLAY_Y_MAX, self.y))
        if self.x <= -PLAY_X or self.x >= PLAY_X:
            self.vx = 0.0
        if self.y <= PLAY_Y_MIN or self.y >= PLAY_Y_MAX:
            self.vy = 0.0

        # 视觉：速度 → 侧倾/俯仰/推力
        self.bank = max(-0.7, min(0.7, -self.vx * 0.055))
        self.pitch = max(-0.45, min(0.45, self.vy * 0.045))
        self.thrust = max(0.55, min(1.0, 0.62 + abs(self.vx) * 0.05 + abs(self.vy) * 0.05))

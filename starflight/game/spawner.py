"""障碍生成器（真 3D）。

难度按 25 秒一档推进：陨石 → 能量球 → 无人机 → 激光栅栏，之后持续加速。
除了单个障碍，还会成组生成「编队」——环形、竖列、斜线——给玩家制造
必须读画面才能躲开的图案。
"""

from __future__ import annotations

import math
import random

from ..config import (
    PLAY_X,
    PLAY_Y_MAX,
    PLAY_Y_MIN,
    RING_INTERVAL,
    SPAWN_Z,
    WAVE_TIME,
)
from .entities import (
    Obstacle,
    make_drone,
    make_gate,
    make_orb,
    make_ring,
    make_rock,
    pick_rock_class,
)
from .events import EventModifiers


class Spawner:
    """按时间与波次生成障碍。"""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.timer = 0.0
        self.orb_timer = 0.0
        self.gate_timer = 0.0
        self.ring_timer = 0.0
        self._ring_dens = 1.0
        self._pattern_left = 0
        self._pattern_kind = ""
        self._pattern_params: dict = {}

    def reset(self) -> None:
        self.timer = 0.0
        self.orb_timer = 5.0
        self.gate_timer = 9.0
        self.ring_timer = self.rng.uniform(*RING_INTERVAL)
        self._ring_dens = 1.0
        self._pattern_left = 0
        self._pattern_kind = ""
        self._pattern_params = {}

    # ------------------------------------------------------------ 波次曲线
    @staticmethod
    def wave_at(elapsed: float) -> int:
        return int(elapsed // WAVE_TIME) + 1

    @staticmethod
    def speed_for(wave: int) -> float:
        """障碍迎面速度（世界单位/秒）。"""
        return min(46.0, 22.0 + wave * 1.6)

    @staticmethod
    def interval_for(wave: int) -> float:
        """基础生成间隔。"""
        return max(0.34, 0.92 - wave * 0.065)

    # ------------------------------------------------------------ 主循环
    def update(
        self,
        dt: float,
        elapsed: float,
        wave: int,
        obstacles: list[Obstacle],
        max_obstacles: int,
        mods: EventModifiers | None = None,
    ) -> list[Obstacle]:
        """返回这一帧新增的障碍。

        ``mods`` 是事件修饰器：生成间隔、危害/补给权重、光环密度全由它决定，
        本方法里没有任何 ``if event == ...`` 分支。
        """
        if mods is None:
            mods = EventModifiers()
        spawned: list[Obstacle] = []
        if len(obstacles) >= max_obstacles:
            return spawned

        self.timer -= dt
        if self.timer <= 0.0:
            self.timer = (
                self.interval_for(wave) * self.rng.uniform(0.78, 1.22) / max(0.05, mods.spawn_mul)
            )

            if mods.no_hazards:
                # 光环走廊：主节奏不出任何障碍，只让补给计时器走
                pass
            elif self._pattern_left > 0:
                spawned.extend(self._spawn_pattern(wave, elapsed, mods))
            elif wave >= 2 and self.rng.random() < min(0.30, 0.10 + wave * 0.025):
                self._start_pattern(wave)
                spawned.extend(self._spawn_pattern(wave, elapsed, mods))
            else:
                for ob in self._spawn_one(wave, elapsed, mods):
                    if len(obstacles) + len(spawned) < max_obstacles:
                        spawned.append(ob)

        # 能量球：单独计时，与主节奏解耦
        if wave >= 2:
            self.orb_timer -= dt
            if self.orb_timer <= 0.0:
                self.orb_timer = self.rng.uniform(5.5, 9.0) / max(0.05, mods.supply_mul)
                if len(obstacles) + len(spawned) < max_obstacles:
                    spawned.append(make_orb(self.rng, SPAWN_Z - self.rng.uniform(0, 4), elapsed))

        # 蓝色能量光环：从第 1 波就有，但间隔长（14~22 秒），保持"少量"
        # 光环走廊开始时把已经排好的长等待压短，否则事件前 10 秒一个环都不出。
        dens = max(0.05, mods.ring_mul)
        if dens > 1.2 and self._ring_dens <= 1.2 and self.ring_timer > 2.0:
            # 事件刚开始：把已经排好的长等待压短，只压一次
            self.ring_timer = 2.0
        self._ring_dens = dens
        self.ring_timer -= dt
        if self.ring_timer <= 0.0:
            self.ring_timer = self.rng.uniform(*RING_INTERVAL) / dens
            if len(obstacles) + len(spawned) < max_obstacles:
                hole_mul = 1.10 if dens > 1.5 else 1.0
                spawned.append(
                    make_ring(
                        self.rng, SPAWN_Z - self.rng.uniform(0, 5), elapsed, hole_mul
                    )
                )

        # 激光栅栏：第 4 波起（光环走廊期间一并关掉）
        if wave >= 4 and not mods.no_hazards:
            self.gate_timer -= dt
            if self.gate_timer <= 0.0:
                self.gate_timer = max(6.0, 13.0 - wave * 0.4) / max(0.05, mods.spawn_mul)
                if len(obstacles) + len(spawned) < max_obstacles:
                    spawned.append(make_gate(self.rng, SPAWN_Z - 6.0, elapsed, wave))

        return spawned

    # ------------------------------------------------------------ 单个障碍
    def _spawn_one(
        self, wave: int, elapsed: float, mods: EventModifiers | None = None
    ) -> list[Obstacle]:
        if mods is None:
            mods = EventModifiers()
        z = SPAWN_Z - self.rng.uniform(0.0, 3.0)
        if wave >= 3 and mods.hazard_mul < 1.6:
            # hazard_mul 把"出无人机"的份额挤压给陨石：陨石雨期间全是石头。
            # 乘而不是除——hazard_mul 越大 p 越大、越难落到阈值内。
            # 阈值 1.6：陨石雨（2.8）直接关掉无人机，紫色八面体不进石头雨，
            # 观感才和普通陨石统一。
            p = self.rng.random() * max(0.05, mods.hazard_mul)
            if p < min(0.40, 0.14 + wave * 0.035):
                return [make_drone(self.rng, z, elapsed, wave)]
        cls = pick_rock_class(self.rng, wave)
        out = [
            make_rock(
                self.rng,
                z,
                elapsed,
                wave,
                radius_mul=mods.rock_radius_mul,
                drift_mul=mods.drift_mul,
                drift_freq_mul=mods.drift_freq_mul,
                size_class=cls,
            )
        ]
        # 碎屑群：小陨石偶尔三颗一起出，横向散开、纵向错开、z 前后错层，
        # 读起来是"一片碎石带"而不是三个独立障碍。概率 22%，第 2 波起——
        # 开局就撒碎屑群会把画面塞满。
        if cls == "small" and wave >= 2 and self.rng.random() < 0.22:
            lead = out[0]
            for k, (ox, oy, dz) in enumerate(
                ((0.62, 0.34, 0.5), (-0.55, -0.40, 1.1)), start=1
            ):
                mate = make_rock(
                    self.rng,
                    z - dz,
                    elapsed,
                    wave,
                    radius_mul=mods.rock_radius_mul,
                    drift_mul=mods.drift_mul,
                    drift_freq_mul=mods.drift_freq_mul,
                    size_class="small",
                )
                mate.x = max(-PLAY_X + mate.r, min(PLAY_X - mate.r, lead.x + ox))
                mate.y = max(PLAY_Y_MIN + mate.r, min(PLAY_Y_MAX - mate.r, lead.y + oy))
                mate.base_x, mate.base_y = mate.x, mate.y
                mate.speed_mul = lead.speed_mul * (1.0 + 0.03 * k)
                out.append(mate)
        return out

    # ------------------------------------------------------------ 编队
    def _start_pattern(self, wave: int) -> None:
        kind = self.rng.choices(
            ["arc", "column", "diagonal", "ring"], weights=[3, 3, 2, 2], k=1
        )[0]
        self._pattern_kind = kind
        # 可玩区放大 1.41 倍后，编队的绝对数值必须同步放大，否则所有图案
        # 都挤在画面中间一小块。
        if kind == "arc":
            self._pattern_left = self.rng.randint(3, 5)
            self._pattern_params = {
                "cx": self.rng.uniform(-1.69, 1.69),
                "cy": self.rng.uniform(0.14, 1.27),
                "radius": self.rng.uniform(2.12, 3.10),
                "span": self.rng.uniform(3.10, 4.51),
                "gap": self.rng.uniform(0, math.tau),
            }
        elif kind == "column":
            self._pattern_left = self.rng.randint(3, 5)
            gap_y = self.rng.uniform(PLAY_Y_MIN + 1.27, PLAY_Y_MAX - 1.27)
            self._pattern_params = {
                "x": self.rng.uniform(-PLAY_X + 0.99, PLAY_X - 0.99),
                "gap_y": gap_y,
                "dz": self.rng.uniform(2.26, 3.38),
            }
        elif kind == "diagonal":
            self._pattern_left = self.rng.randint(4, 6)
            self._pattern_params = {
                "x0": self.rng.uniform(-PLAY_X + 0.85, PLAY_X - 1.97),
                "y0": self.rng.uniform(PLAY_Y_MIN + 0.71, PLAY_Y_MAX - 1.69),
                "dx": self.rng.uniform(0.71, 1.13),
                "dy": self.rng.uniform(0.42, 0.71),
                "dz": self.rng.uniform(1.55, 2.26),
            }
        else:  # ring
            self._pattern_left = self.rng.randint(5, 7)
            self._pattern_params = {
                "cx": self.rng.uniform(-1.41, 1.41),
                "cy": self.rng.uniform(0.28, 1.13),
                "radius": self.rng.uniform(1.97, 2.68),
                "gap": self.rng.uniform(0, math.tau),
                "gap_half": self.rng.uniform(0.45, 0.75),
            }

    def _spawn_pattern(
        self, wave: int, elapsed: float, mods: EventModifiers | None = None
    ) -> list[Obstacle]:
        if self._pattern_left <= 0:
            return []
        if mods is None:
            mods = EventModifiers()
        self._pattern_left -= 1
        p = self._pattern_params
        kind = self._pattern_kind
        out: list[Obstacle] = []

        if kind == "arc":
            i = p.get("_i", 0)
            p["_i"] = i + 1
            a = p["gap"] + (i - 2) * 0.30
            x = p["cx"] + math.cos(a) * p["radius"]
            y = p["cy"] + math.sin(a) * p["radius"]
            ob = make_rock(
                self.rng, SPAWN_Z - i * 0.9, elapsed, wave,
                radius_mul=mods.rock_radius_mul, drift_mul=mods.drift_mul,
                drift_freq_mul=mods.drift_freq_mul,
            )
            ob.x = max(-PLAY_X + ob.r, min(PLAY_X - ob.r, x))
            ob.y = max(PLAY_Y_MIN + ob.r, min(PLAY_Y_MAX - ob.r, y))
            ob.base_x, ob.base_y = ob.x, ob.y
            ob.drift_amp_x = 0.0
            out.append(ob)

        elif kind == "column":
            i = p.get("_i", 0)
            p["_i"] = i + 1
            # 竖列：上下各一个，中间留出可通过的空档
            side = 1 if i % 2 == 0 else -1
            y = p["gap_y"] + side * p["dz"]
            y = max(PLAY_Y_MIN + 0.45, min(PLAY_Y_MAX - 0.45, y))
            ob = make_rock(
                self.rng, SPAWN_Z - (i // 2) * 0.6, elapsed, wave,
                radius_mul=mods.rock_radius_mul, drift_mul=mods.drift_mul,
                drift_freq_mul=mods.drift_freq_mul,
            )
            ob.x = p["x"]
            ob.y = y
            ob.base_x, ob.base_y = ob.x, ob.y
            ob.drift_amp_x = 0.0
            out.append(ob)

        elif kind == "diagonal":
            i = p.get("_i", 0)
            p["_i"] = i + 1
            ob = make_rock(
                self.rng, SPAWN_Z - i * p["dz"], elapsed, wave,
                radius_mul=mods.rock_radius_mul, drift_mul=mods.drift_mul,
                drift_freq_mul=mods.drift_freq_mul,
            )
            ob.x = max(-PLAY_X + ob.r, min(PLAY_X - ob.r, p["x0"] + i * p["dx"]))
            ob.y = max(PLAY_Y_MIN + ob.r, min(PLAY_Y_MAX - ob.r, p["y0"] + i * p["dy"]))
            ob.base_x, ob.base_y = ob.x, ob.y
            ob.drift_amp_x = 0.0
            out.append(ob)

        else:  # ring
            i = p.get("_i", 0)
            p["_i"] = i + 1
            # 一圈均匀分布，留一个缺口
            n = self._pattern_params.get("_n")
            if n is None:
                n = self._pattern_params["_n"] = 8
            a = p["gap"] + (i / n) * math.tau
            if abs(((a - p["gap"] + math.pi) % math.tau) - math.pi) < p["gap_half"]:
                # 缺口内，跳过
                return self._spawn_pattern(wave, elapsed) if self._pattern_left > 0 else []
            x = p["cx"] + math.cos(a) * p["radius"]
            y = p["cy"] + math.sin(a) * p["radius"]
            ob = make_rock(
                self.rng, SPAWN_Z, elapsed, wave,
                radius_mul=mods.rock_radius_mul, drift_mul=mods.drift_mul,
                drift_freq_mul=mods.drift_freq_mul,
            )
            ob.r = min(ob.r, 0.46)
            ob.x = max(-PLAY_X + ob.r, min(PLAY_X - ob.r, x))
            ob.y = max(PLAY_Y_MIN + ob.r, min(PLAY_Y_MAX - ob.r, y))
            ob.base_x, ob.base_y = ob.x, ob.y
            ob.drift_amp_x = 0.0
            out.append(ob)

        if self._pattern_left <= 0:
            self._pattern_kind = ""
            self._pattern_params = {}
        return out

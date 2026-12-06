"""游戏事件：用修饰器改造生成节奏、速度、光照与计分。

设计原则：**事件不生成任何东西**。它只产出一个 :class:`EventModifiers`，
生成器读它决定刷什么、世界读它决定多快、渲染层读它决定多暗。这样加第七个
事件只需要在 ``config.EVENT_SPECS`` / ``EVENT_MODS`` 各加一行，不动任何
分支——如果改成在 ``Spawner.update`` 里写 ``if event == ...``，六个事件会散
成十几处判断，每加一个都要改四个文件。

抽签走 ``World`` 传进来的 ``rng``，所以 ``--seed`` 可复现，自检能断言事件
序列。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..config import (
    EVENT_FADE,
    EVENT_FIRST_DELAY,
    EVENT_GAP,
    EVENT_MODS,
    EVENT_SPECS,
)


@dataclass(frozen=True)
class EventSpec:
    """一个事件的定义（静态）。"""

    key: str
    label: str
    duration: float
    weight: float
    min_wave: int
    cooldown: float


SPECS: tuple[EventSpec, ...] = tuple(EventSpec(*row) for row in EVENT_SPECS)
SPEC_BY_KEY = {s.key: s for s in SPECS}


@dataclass
class EventModifiers:
    """事件对游戏各层的乘区。默认值全是"没有事件"。"""

    spawn_mul: float = 1.0      # 主生成间隔的倒数（2.0 = 密度翻倍）
    hazard_mul: float = 1.0     # 陨石/无人机权重
    supply_mul: float = 1.0     # 能量球/光环权重
    ring_mul: float = 1.0       # 光环生成间隔的倒数
    extra_obs: int = 0          # 同屏障碍上限加量
    speed_mul: float = 1.0      # 乘进基准速
    score_mul: float = 1.0      # 乘进计分
    drift_mul: float = 1.0      # 障碍漂移幅度
    drift_freq_mul: float = 1.0  # 障碍漂移频率
    light_mul: float = 1.0      # 渲染亮度
    rock_radius_mul: float = 1.0  # 陨石半径
    ring_step_mul: float = 1.0  # 光环叠速的每层收益倍率
    no_hazards: bool = False    # 硬关闭陨石/无人机/栅栏


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _blend(target: dict, k: float) -> EventModifiers:
    """按强度 k 在默认值与事件目标值之间插值。"""
    mods = EventModifiers()
    for name, value in target.items():
        if name == "no_hazards":
            mods.no_hazards = bool(value) and k >= 0.5
            continue
        base = getattr(mods, name)
        if isinstance(base, int) and not isinstance(base, bool):
            setattr(mods, name, int(round(_lerp(base, value, k))))
        else:
            setattr(mods, name, _lerp(base, value, k))
    return mods


@dataclass
class ActiveEvent:
    """正在播放的事件。"""

    spec: EventSpec
    t: float = 0.0
    intensity: float = 0.0

    @property
    def ratio(self) -> float:
        """剩余时间占比（HUD 进度条）。"""
        if self.spec.duration <= 0.0:
            return 0.0
        return max(0.0, min(1.0, 1.0 - self.t / self.spec.duration))

    def tick(self, dt: float) -> None:
        self.t += dt
        d = self.spec.duration
        fade = min(EVENT_FADE, d * 0.5)
        if fade <= 0.0:
            self.intensity = 1.0
            return
        self.intensity = max(0.0, min(1.0, min(self.t, d - self.t) / fade))


class EventDirector:
    """事件调度器：空闲时抽签，激活时输出修饰器。"""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.timer = EVENT_FIRST_DELAY
        self.active: ActiveEvent | None = None
        self.cooldowns: dict[str, float] = {}

    def reset(self) -> None:
        self.timer = EVENT_FIRST_DELAY
        self.active = None
        self.cooldowns.clear()

    # ------------------------------------------------------------ 抽签
    def _candidates(self, wave: int) -> list[EventSpec]:
        return [
            s
            for s in SPECS
            if wave >= s.min_wave and self.cooldowns.get(s.key, 0.0) <= 0.0
        ]

    def _try_start(self, world) -> None:
        pool = self._candidates(getattr(world, "wave", 1))
        if not pool:
            # 全在冷却：等一会儿再看，别每帧都试
            self.timer = self.rng.uniform(*EVENT_GAP)
            return
        weights = [max(0.0, s.weight) for s in pool]
        total = sum(weights)
        if total <= 0.0:
            self.timer = self.rng.uniform(*EVENT_GAP)
            return
        pick = self.rng.uniform(0.0, total)
        acc = 0.0
        chosen = pool[-1]
        for spec, w in zip(pool, weights):
            acc += w
            if pick <= acc:
                chosen = spec
                break
        self.active = ActiveEvent(chosen)
        world.events.append(("event_start", chosen.key, chosen.label))

    # ------------------------------------------------------------ 更新
    def update(self, dt: float, world) -> EventModifiers:
        """推进一帧，返回本帧生效的修饰器。"""
        if dt <= 0.0:
            if self.active is None:
                return EventModifiers()
            return _blend(EVENT_MODS.get(self.active.spec.key, {}), self.active.intensity)

        for key in list(self.cooldowns):
            left = self.cooldowns[key] - dt
            if left <= 0.0:
                del self.cooldowns[key]
            else:
                self.cooldowns[key] = left

        if self.active is not None:
            ev = self.active
            ev.tick(dt)
            if ev.t >= ev.spec.duration:
                self.cooldowns[ev.spec.key] = ev.spec.cooldown
                world.events.append(("event_end", ev.spec.key))
                self.active = None
                self.timer = self.rng.uniform(*EVENT_GAP)
                return EventModifiers()
            return _blend(EVENT_MODS.get(ev.spec.key, {}), ev.intensity)

        self.timer -= dt
        if self.timer <= 0.0:
            self._try_start(world)
            if self.active is not None:
                ev = self.active
                ev.tick(0.0)
                return _blend(EVENT_MODS.get(ev.spec.key, {}), ev.intensity)
            return EventModifiers()
        return EventModifiers()

    # ------------------------------------------------------------ 查询
    @property
    def key(self) -> str:
        return self.active.spec.key if self.active is not None else ""

    @property
    def label(self) -> str:
        return self.active.spec.label if self.active is not None else ""

    @property
    def ratio(self) -> float:
        return self.active.ratio if self.active is not None else 0.0

    @property
    def intensity(self) -> float:
        return self.active.intensity if self.active is not None else 0.0

"""游戏世界：状态机、规则、碰撞、计分（真 3D）。

``World`` 不负责画任何东西，也不直接播放声音 —— 它只维护状态并抛出**事件**
（``("explode", x, y, z)`` 之类），由 ``app`` 分发给粒子系统与音频。
这样规则可以完全无头测试（见 ``tools/selftest.py``）。

坐标：右手系，+X 右、+Y 上，飞船固定在 z = RAIL_Z(0)，障碍从 z = SPAWN_Z(-46)
飞来。碰撞用**扫掠线段最近距离**：障碍这一帧走过的线段到飞船的最近距离，
小于两者半径之和即命中。这样一帧跨越多远都不会漏判。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from ..config import (
    BOOST_COST,
    BOOST_DURATION,
    BOOST_NEAR_MISS_GAIN,
    BOOST_REGEN,
    BOOST_RING_GAIN,
    BOOST_SCORE_MUL,
    BOOST_SPEED_MUL,
    COMBO_TIMEOUT,
    CULL_Z,
    ENERGY_REGEN,
    GATE_HOLE_R,
    COUNTDOWN_TIME,
    STUN_TIME,
    INVULN_TIME,
    MAX_BOOST,
    MAX_ENERGY,
    NEAR_MISS_BONUS,
    NEAR_MISS_R3,
    PLAY_X,
    PLAY_Y_MAX,
    PLAY_Y_MIN,
    RAIL_Z,
    RING_ENERGY_FRAC,
    RING_HOLE_R,
    RING_SPEED_FALL,
    RING_SPEED_HOLD,
    RING_SPEED_STEP,
    RING_STACK_MAX,
    RING_TUBE_R,
    SHIP_R3,
    SPAWN_Z,
    WAVE_TIME,
)
from ..mathx import clamp
from .entities import Obstacle, Ship
from .events import EventDirector, EventModifiers
from .spawner import Spawner

STATE_MENU = "menu"
STATE_PLAYING = "playing"
STATE_PAUSED = "paused"
STATE_OVER = "over"


@dataclass
class PlayerInput:
    """一帧的玩家意图（手势或键盘解码后）。

    ``x``/``y`` 是**世界坐标**（不是屏幕坐标）—— 屏幕到世界的换算属于
    相机，由 ``app`` 在解码输入时完成，这样规则层与渲染层彻底解耦。
    """

    x: float = 0.0
    y: float = 0.0
    boost: bool = False
    present: bool = True


class World:
    """一局游戏的全部状态。"""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.ship = Ship()
        self.spawner = Spawner(self.rng)
        self.state = STATE_MENU
        self.events: list[tuple] = []
        # 测试用：关掉后不再自动生成障碍（自检脚本手动摆位）
        self.spawner_enabled = True

        self.obstacles: list[Obstacle] = []

        self.score = 0.0
        self.best = 0
        self.combo = 0
        self.combo_timer = 0.0
        self.elapsed = 0.0
        self.wave = 1
        self.time_scale = 1.0
        self.shake = 0.0
        self.flash = 0.0
        self.flash_color = (255, 255, 255)
        self.hit_stop = 0.0
        self.distance = 0.0
        self.kills = 0
        self.near_misses = 0
        self.orbs = 0
        self.rings = 0
        self.pause_reason = ""
        # 开局倒计时：>0 时障碍不推进、不判碰撞、elapsed 不走，HUD 画 3/2/1。
        self.countdown = 0.0
        # 速度拆成三个互不改写的乘区：基准速（波次×事件）× 光环层数 × 爆发。
        # 原地往 self.speed 上连乘，事件期间会变成 base×1.85×1.85，直接失控。
        self.base_speed = 22.0
        self.boost_mul = 1.0
        self.ring_stack = 0
        self.ring_timer = 0.0
        self.ring_step_mul = 1.0
        self.speed = 22.0
        self.mods = EventModifiers()
        self.director = EventDirector(self.rng)
        self.autoplay = False
        self._last_wave = 1
        self.reset_stats()

    # ---------------------------------------------------------------- 生命周期
    def reset_stats(self) -> None:
        self.score = 0.0
        self.combo = 0
        self.combo_timer = 0.0
        self.elapsed = 0.0
        self.wave = 1
        self._last_wave = 1
        self.distance = 0.0
        self.kills = 0
        self.near_misses = 0
        self.orbs = 0
        self.rings = 0
        self.shake = 0.0
        self.flash = 0.0
        self.hit_stop = 0.0
        self.time_scale = 1.0
        self.pause_reason = ""
        self.ring_stack = 0
        self.ring_timer = 0.0
        self.boost_mul = 1.0
        self.mods = EventModifiers()
        self.countdown = 0.0

    def start(self) -> None:
        self.ship.reset()
        self.obstacles.clear()
        self.spawner.reset()
        self.director.reset()
        self.reset_stats()
        # 倒计时期间 update 直接 return，障碍根本不推进，不需要再叠无敌。
        self.countdown = COUNTDOWN_TIME
        self.state = STATE_PLAYING
        self.events.append(("start",))

    def restart(self) -> None:
        self.start()

    def game_over(self) -> None:
        if self.state != STATE_PLAYING:
            return
        self.state = STATE_OVER
        self.ship.alive = False
        self.best = max(self.best, int(self.score))
        # 清场：飞船已经炸了，再让障碍飞过来会穿透结算面板，视觉上很脏。
        # 爆炸粒子留着，作为"刚才发生了什么"的余韵。
        self.obstacles.clear()
        self.events.append(("game_over", int(self.score), int(self.score) >= self.best))

    def toggle_pause(self) -> None:
        if self.state == STATE_PLAYING:
            self.state = STATE_PAUSED
            self.pause_reason = "手动暂停"
            self.events.append(("pause",))
        elif self.state == STATE_PAUSED:
            self.state = STATE_PLAYING
            self.pause_reason = ""
            self.events.append(("resume",))

    # ---------------------------------------------------------------- 派生量
    @property
    def multiplier(self) -> float:
        return min(3.0, 1.0 + 0.1 * self.combo)

    @property
    def combo_ratio(self) -> float:
        """连击剩余时间占比（HUD 画环形进度用）。"""
        return clamp(self.combo_timer / COMBO_TIMEOUT, 0.0, 1.0)

    def drain_events(self) -> list[tuple]:
        ev, self.events = self.events, []
        return ev

    # ---------------------------------------------------------------- 主更新
    def update(self, dt: float, inp: PlayerInput | None = None) -> None:
        """推进一帧。dt 为真实秒数（暂停时传 0 或忽略）。"""
        if self.state in (STATE_MENU, STATE_OVER):
            self._update_ambient(dt)
            return
        if self.state != STATE_PLAYING:
            return

        if inp is None:
            inp = PlayerInput()

        # --- 开局倒计时 ---
        # 这三秒里障碍不推进、不判碰撞、elapsed 不走，但飞船能自由试手感。
        # 用"真实 dt"而不是 gdt：顿帧和倍速都不该影响准备时间的长短。
        if self.countdown > 0.0:
            self.countdown = max(0.0, self.countdown - dt)
            if self.countdown <= 0.0:
                self.events.append(("countdown_end",))
            self.ship.update(
                clamp(inp.x, -PLAY_X, PLAY_X),
                clamp(inp.y, PLAY_Y_MIN, PLAY_Y_MAX),
                dt,
            )
            self.shake = max(0.0, self.shake - dt * 2.4)
            self.flash = max(0.0, self.flash - dt * 3.2)
            return

        # 受击顿帧：短暂放慢时间，撞击更有"重量"
        scale = self.time_scale
        if self.hit_stop > 0.0:
            self.hit_stop = max(0.0, self.hit_stop - dt)
            scale = 0.25
        self.time_scale = 1.0
        # 撞击锁定期间整个世界停摆：障碍不动、道具不动、波次不走、粒子不飘。
        # 用 gdt = 0 而不是"跳过更新"——跳过会让生成器/事件/计时的内部状态
        # 与画面不同步，冻结成 0 则所有系统都原地走一帧，状态完全一致。
        frozen = self.ship.stun > 0.0
        gdt = 0.0 if frozen else dt * scale

        self.elapsed += gdt
        wave = Spawner.wave_at(self.elapsed)
        if wave != self._last_wave:
            self._last_wave = wave
            self.wave = wave
            self.events.append(("wave", wave))
        self.wave = wave

        # --- 事件修饰器 ---
        self.mods = self.director.update(gdt, self)
        self.ring_step_mul = self.mods.ring_step_mul

        # --- 三乘区速度 ---
        # base 只由波次与事件决定；ring_mul 来自穿环层数；boost_mul 来自爆发。
        # self.speed 是派生的只读量，障碍推进/计分/距离全都读它。
        self.base_speed = Spawner.speed_for(wave) * self.mods.speed_mul
        ring_mul = 1.0 + self.ring_stack * RING_SPEED_STEP * self.ring_step_mul
        self.speed = self.base_speed * ring_mul * self.boost_mul

        # --- 光环层数衰减 ---
        if self.ring_stack > 0:
            self.ring_timer -= gdt
            if self.ring_timer <= 0.0:
                self.ring_stack -= 1
                self.ring_timer = RING_SPEED_FALL if self.ring_stack > 0 else 0.0

        # --- 撞击锁定 ---
        # 撞上之后两秒不能操作，飞船钉在原地：障碍照飞、世界照走，只有你动不了。
        # 用"钉住目标位置"而不是"把飞船藏起来"，视觉上是飞船被震住不是消失。
        if frozen:
            # 定身时间走真实 dt：世界停了，锁定的倒计时不能停，否则永远解不开。
            self.ship.stun = max(0.0, self.ship.stun - dt)
            tx = self.ship.x
            ty = self.ship.y
            self.ship.vx = 0.0
            self.ship.vy = 0.0
        elif self.autoplay:
            tx, ty = self._autopilot(gdt)
        else:
            tx = clamp(inp.x, -PLAY_X, PLAY_X)
            ty = clamp(inp.y, PLAY_Y_MIN, PLAY_Y_MAX)

        # --- 爆发加速 ---
        # 能量满条才能放一次；放出去就清空，靠光环/擦身/自充重新攒。
        # 爆发期间障碍迎面速度乘 BOOST_SPEED_MUL，得分额外乘 BOOST_SCORE_MUL。
        if self.ship.stun > 0.0:
            want_boost = False
        elif self.autoplay:
            want_boost = self._autopilot_boost()
        else:
            want_boost = inp.boost
        if want_boost and not self.ship.boosting and self.ship.boost_energy >= BOOST_COST:
            self.ship.boost_energy = 0.0
            self.ship.boost_time = BOOST_DURATION
            self.events.append(("boost",))
        if self.ship.boost_time > 0.0:
            self.ship.boost_time = max(0.0, self.ship.boost_time - gdt)
            self.boost_mul = BOOST_SPEED_MUL
            # 爆发期间把条子钉在空：穿环/擦身给的加速能量会写进 boost_energy，
            # 不锁的话一次爆发中途穿个环，条子立刻回一半，读起来像"没清空"。
            # 爆发结束也保持空，下一次爆发必须从零攒——这是"消耗"的语义。
            self.ship.boost_energy = 0.0
            if self.ship.boost_time <= 0.0:
                # 归零这一帧发一次结束事件，音效和画面同时收
                self.boost_mul = 1.0
                self.ship.boost_energy = 0.0
                self.events.append(("boost_end",))
        else:
            self.boost_mul = 1.0
            self.ship.boost_energy = min(
                MAX_BOOST, self.ship.boost_energy + BOOST_REGEN * gdt
            )
        # 爆发乘区落定后重算派生速度
        self.speed = self.base_speed * ring_mul * self.boost_mul

        # --- 能量 ---
        # 护盾删掉后这条只剩"自回 + 穿环回充"，玩家不用再管理它。
        self.ship.energy = min(MAX_ENERGY, self.ship.energy + ENERGY_REGEN * gdt)

        self.ship.update(tx, ty, gdt)
        # 无敌窗口也走真实 dt：它比锁定长 HIT_GRACE，必须跟着真实时间流走，
        # 否则定身结束时无敌还剩 2.6 秒，宽限就变成了一整段免死。
        if self.ship.invuln > 0.0:
            self.ship.invuln = max(0.0, self.ship.invuln - dt)

        self._update_obstacles(gdt)

        # --- 计分 ---
        boost_mul = BOOST_SCORE_MUL if self.ship.boosting else 1.0
        self.score += (
            self.speed * gdt * 1.35 * self.multiplier * boost_mul * self.mods.score_mul
        )
        self.distance += self.speed * gdt

        if self.combo > 0:
            self.combo_timer -= gdt
            if self.combo_timer <= 0.0:
                self.combo = 0
                self.combo_timer = 0.0
                self.events.append(("combo_end",))

        # --- 视觉衰减 ---
        self.shake = max(0.0, self.shake - dt * 2.4)
        self.flash = max(0.0, self.flash - dt * 3.2)

        # 死亡判定删掉了：撞陨石只锁两秒，不再结束对局。

    def _update_ambient(self, dt: float) -> None:
        """菜单/结束时也让星空缓慢流动。"""
        self.shake = max(0.0, self.shake - dt * 2.0)
        self.flash = max(0.0, self.flash - dt * 3.0)

    # ---------------------------------------------------------------- 障碍
    def _update_obstacles(self, dt: float) -> None:
        keep: list[Obstacle] = []
        ship_pos = self.ship.pos
        for ob in self.obstacles:
            ob.advance(dt, self.speed, self.elapsed)
            self._check_obstacle(ob, ship_pos)
            if ob.dead:
                continue
            if ob.z > CULL_Z:
                continue
            keep.append(ob)
        self.obstacles = keep

        max_obs = 9 + min(9, self.wave) + self.mods.extra_obs
        if not self.spawner_enabled:
            return
        new = self.spawner.update(
            dt, self.elapsed, self.wave, self.obstacles, max_obs, self.mods
        )
        self.obstacles.extend(new)

    def _check_obstacle(self, ob: Obstacle, ship_pos: np.ndarray) -> None:
        """扫掠碰撞判定：障碍本帧线段到飞船的最近距离。"""
        d = ob.distance_to_ship(ship_pos)
        if d < ob.min_dist:
            ob.min_dist = d

        crossed = ob.prev_z <= RAIL_Z < ob.z

        # 激光栅栏：必须按平面穿越判定（环体不是球）
        if ob.kind == "gate":
            if crossed:
                if ob.gate_hit(ship_pos):
                    ob.dead = True
                    self._damage(ob, fence=True)
                elif ob.gate_grazing(ship_pos):
                    self._near_miss(ob, bonus_scale=1.4)
            return

        # 蓝色能量光环：不碰撞，穿过圆心所在的平面就算通过
        if ob.kind == "ring":
            if crossed:
                radial = math.hypot(ship_pos[0] - ob.x, ship_pos[1] - ob.y)
                # 判定是"飞船碰到环体"：环管占 [hole, hole+2*TUBE]，船体半径
                # 0.175，所以只要径向距离落在这个并集里就算穿。只比 hole 半径会
                # 把擦着内缘/蹭到环管的都判成没穿——那就是"光环难穿"的来源。
                if radial < (
                    RING_HOLE_R * getattr(ob, "hole_mul", 1.0)
                    + 2.0 * RING_TUBE_R
                    + SHIP_R3
                ):
                    self.rings += 1
                    self.ship.energy = min(
                        MAX_ENERGY, self.ship.energy + MAX_ENERGY * RING_ENERGY_FRAC
                    )
                    self.ship.boost_energy = min(
                        MAX_BOOST, self.ship.boost_energy + BOOST_RING_GAIN
                    )
                    self.score += 60.0 * self.multiplier
                    # 穿环叠一层基准速：层数独立于爆发乘区，两者相乘。
                    self.ring_stack = min(RING_STACK_MAX, self.ring_stack + 1)
                    self.ring_timer = RING_SPEED_HOLD
                    # 穿环直接点火：环就是爆发的扳机，不只是补能量。
                    # 视觉层只认 ship.boost_time，这一行下去四层效果全亮。
                    self.ship.boost_time = BOOST_DURATION
                    self.events.append(("ring", ob.x, ob.y, ob.z))
                    self.events.append(("boost",))
                else:
                    # 从环外擦过去：给一声闷响，让"差一点"有反馈
                    self.events.append(("ring_miss", ob.x, ob.y, ob.z))
                ob.dead = True
            return

        # 能量球：碰到就吃
        if ob.kind == "orb":
            if d < ob.r + SHIP_R3:
                self.orbs += 1
                before = self.ship.energy
                self.ship.energy = min(MAX_ENERGY, before + 22.0)
                gain = self.ship.energy - before
                self.score += 40.0 * self.multiplier
                ob.dead = True
                # 带上实际回复量：满能量时 gain 是 0，HUD 就不能再报"能量 +22"
                self.events.append(("orb", ob.x, ob.y, ob.z, gain))
            return

        hit_r = ob.r + SHIP_R3
        if d < hit_r:
            ob.dead = True
            self._damage(ob)
            return

        # 擦身：飞过去之后结算一次
        if crossed and not ob.near_missed:
            if ob.min_dist < hit_r + NEAR_MISS_R3:
                ob.near_missed = True
                self._near_miss(ob)

    def _near_miss(self, ob: Obstacle, bonus_scale: float = 1.0) -> None:
        self.near_misses += 1
        self.combo += 1
        self.combo_timer = COMBO_TIMEOUT
        gain = NEAR_MISS_BONUS * bonus_scale * self.multiplier
        self.score += gain
        self.ship.boost_energy = min(MAX_BOOST, self.ship.boost_energy + BOOST_NEAR_MISS_GAIN)
        self.events.append(("near_miss", ob.x, ob.y, ob.z, gain, self.combo))

    def _damage(self, ob: Obstacle, fence: bool = False) -> None:
        ship = self.ship
        self.shake = min(1.0, self.shake + 0.75)
        self.hit_stop = 0.09

        if ship.invuln > 0.0:
            self.events.append(("explode", ob.x, ob.y, ob.z))
            return

        # 撞击代价：原地锁 STUN_TIME 秒 + 无敌同长。不扣血、不结束对局。
        # 锁定期间输入无效、爆发不可用，障碍照常飞过来——撞在快石堆里会被连撞，
        # 但无敌窗口保证不会被同一颗反复判定。
        ship.stun = STUN_TIME
        ship.invuln = INVULN_TIME
        ship.vx = 0.0
        ship.vy = 0.0
        self.combo = 0
        self.combo_timer = 0.0
        self.flash = 0.85
        self.flash_color = (60, 60, 255)
        self.shake = 1.0
        self.hit_stop = 0.14
        self.events.append(("hit", ob.x, ob.y, ob.z, ship.stun))

    # ---------------------------------------------------------------- 自动驾驶
    def _autopilot(self, dt: float) -> tuple[float, float]:
        """演示/自测用的简易 AI：找未来一段时间内最空的点。"""
        ship = self.ship
        best_x, best_y = ship.x, ship.y
        best_score = -1e9
        # 可玩区放大后 11×9 的网格间距会变粗（0.86 / 0.52），避障读数会跳。
        # 15×11 把间距拉回 0.61 / 0.47。
        for gx in range(-7, 8):
            for gy in range(-5, 6):
                cx = -PLAY_X + 2.0 * PLAY_X * (gx + 7) / 14.0
                cy = PLAY_Y_MIN + (PLAY_Y_MAX - PLAY_Y_MIN) * (gy + 5) / 10.0
                danger = 0.0
                for ob in self.obstacles:
                    if ob.z > RAIL_Z + 0.6 or ob.z < SPAWN_Z + 4.0:
                        continue
                    ahead = RAIL_Z - ob.z          # >0 表示在前方
                    w = 1.0 / max(0.8, ahead)
                    if ob.kind == "gate":
                        # 栅栏：只要目标点落在环体上就危险
                        radial = math.hypot(cx - ob.x, cy - ob.y)
                        if radial > GATE_HOLE_R - SHIP_R3 - 0.10:
                            danger += w * 26.0
                        continue
                    if ob.kind in ("orb", "ring"):
                        continue
                    d = math.hypot(ob.x - cx, ob.y - cy)
                    need = ob.r + SHIP_R3 + 0.14
                    if d < need:
                        danger += w * (need - d) * 900.0
                center_bias = -math.hypot(cx - ship.x, cy - ship.y) * 0.5
                total = center_bias - danger
                if total > best_score:
                    best_score = total
                    best_x, best_y = cx, cy

        # 开火删掉后，演示 AI 只负责走位——激光清障那条分支整段移除。
        return best_x, best_y

    def _autopilot_boost(self) -> bool:
        """演示 AI 的爆发时机：能量满、且前方近距离没有栅栏就放。"""
        if self.ship.boost_energy < BOOST_COST:
            return False
        for ob in self.obstacles:
            if ob.kind == "gate" and SPAWN_Z < ob.z < RAIL_Z - 6.0:
                return False
        return True

    # ---------------------------------------------------------------- 查询
    def hud_snapshot(self) -> dict:
        return {
            "score": int(self.score),
            "best": self.best,
            "stun": self.ship.stun,
            "countdown": self.countdown,
            "energy": self.ship.energy,
            "wave": self.wave,
            "combo": self.combo,
            "combo_ratio": self.combo_ratio,
            "multiplier": self.multiplier,
            "elapsed": self.elapsed,
            "speed": self.speed,
            "state": self.state,
            "kills": self.kills,
            "near_misses": self.near_misses,
            "orbs": self.orbs,
            "rings": self.rings,
            "boost": self.ship.boost_energy,
            "boost_ratio": self.ship.boost_ratio,
            "boosting": self.ship.boosting,
            "base_speed": self.base_speed,
            "ring_stack": self.ring_stack,
            "ring_mul": 1.0 + self.ring_stack * RING_SPEED_STEP * self.ring_step_mul,
            "ring_hold": clamp(self.ring_timer / RING_SPEED_HOLD, 0.0, 1.0),
            "event_key": self.director.key,
            "event_label": self.director.label,
            "event_ratio": self.director.ratio,
            "event_intensity": self.director.intensity,
            "light_mul": self.mods.light_mul,
        }

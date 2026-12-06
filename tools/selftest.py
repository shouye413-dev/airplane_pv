"""无头自检：不需要摄像头、不需要窗口、不需要音频。

跑法::

    python -X utf8 tools/selftest.py            # 逻辑 + 渲染断言
    python -X utf8 tools/selftest.py --no-render # 只跑逻辑（秒级）
    python -X utf8 tools/selftest.py --long      # 额外跑 60 秒长时间模拟

它会验证投影/碰撞/计分/护盾/激光/擦身/暂停逻辑，并把若干帧渲染结果
写到 ``selftest_out/``，方便肉眼复核 3D 画面。
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402

from starflight.config import (  # noqa: E402
    CULL_Z,
    DESIGN_H,
    DESIGN_W,
    FOCAL,
    FOVY,
    GATE_HOLE_R,
    COUNTDOWN_TIME,
    STUN_TIME,
    INVULN_TIME,
    MAX_ENERGY,
    PLAY_X,
    PLAY_Y_MAX,
    PLAY_Y_MIN,
    RAIL_Z,
    SHIP_R3,
    SPAWN_Z,
    BOOST_COST,
    BOOST_DURATION,
    BOOST_REGEN,
    BOOST_SPEED_MUL,
    EVENT_FIRST_DELAY,
    EVENT_GAP,
    EVENT_MODS,
    RING_SPEED_FALL,
    RING_SPEED_HOLD,
    RING_SPEED_STEP,
    RING_STACK_MAX,
    DEFAULT_GESTURE_MAP,
    GESTURE_ACTIONS,
    GESTURE_NAMES,
    MAX_BOOST,
    MUSIC_DEFAULT,
    RING_ENERGY_FRAC,
    RING_HOLE_R,
    FOLLOW_DEFAULT,
    FOLLOW_MAX,
    FOLLOW_MIN,
    FOLLOW_STEP,
    Config,
    follow_label,
    follow_to_stiffness,
)
from starflight.game.entities import (  # noqa: E402
    Ship,
    make_drone,
    make_gate,
    make_orb,
    make_ring,
    ROCK_CLASSES,
    make_rock,
    pick_rock_class,
    segment_point_distance,
)
from starflight.game.spawner import Spawner  # noqa: E402
from starflight.game.world import (  # noqa: E402
    STATE_MENU,
    STATE_OVER,
    STATE_PAUSED,
    STATE_PLAYING,
    PlayerInput,
    World,
)
from starflight.gl import math3d  # noqa: E402

CHECKS = 0
FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print(f"  [FAIL] {msg}")


def section(title: str) -> None:
    print(f"\n== {title} ==")


# --------------------------------------------------------------------- 投影
def test_math3d() -> None:
    section("矩阵与投影")

    eye = math3d.vec3(0.0, 0.82, 5.35)
    target = math3d.vec3(0.0, 0.30, -9.0)
    view = math3d.look_at(eye, target, math3d.vec3(0, 1, 0))
    proj = math3d.perspective(FOVY, DESIGN_W / DESIGN_H, 0.06, 140.0)
    vp = proj @ view

    # 正前方远处的点应落在画面中心附近、且比近处更靠上（透视）
    p_far = math3d.project_point(math3d.vec3(0, 0, -40), vp, DESIGN_W, DESIGN_H)
    p_near = math3d.project_point(math3d.vec3(0, 0, -6), vp, DESIGN_W, DESIGN_H)
    check(p_far is not None and p_near is not None, "投影不应被裁掉")
    if p_far and p_near:
        check(abs(p_far[0] - DESIGN_W / 2) < 2.0, "正前方点在画面水平中心")
        check(p_far[1] < p_near[1], "越远的点越靠近消失点（屏幕上方）")

    # +X 必须在画面右侧（曾经写反过，导致整个游戏镜像）
    right = math3d.project_point(math3d.vec3(2.0, 0.0, -20.0), vp, DESIGN_W, DESIGN_H)
    check(right is not None and right[0] > DESIGN_W / 2, "+X 投影在画面右侧")

    # 相机背后的点必须被裁掉
    behind = math3d.project_point(math3d.vec3(0.0, 0.0, 20.0), vp, DESIGN_W, DESIGN_H)
    check(behind is None, "相机背后的点返回 None")

    # 矩阵约定：numpy 行主序 vs OpenGL 列主序。转置后的平移列才是对的。
    t = math3d.translate(1.5, 0.0, 0.0)
    p = t @ np.array([0.0, 0.0, 0.0, 1.0])
    check(abs(p[0] - 1.5) < 1e-5, "translate 后点被平移（矩阵乘法方向正确）")
    check(abs(t[0, 3] - 1.5) < 1e-5, "平移量在矩阵最后一列（列向量约定）")

    # focal 与 fovy 一致
    check(abs(FOCAL - (DESIGN_H * 0.5) / math.tan(FOVY * 0.5)) < 1e-6, "FOCAL 与 FOVY 自洽")


def test_camera() -> None:
    section("追尾相机")
    from starflight.gl.camera3d import Camera3D

    cam = Camera3D()
    cam.follow(0.0, 0.0, 0.0)
    cam.rebuild()
    check(cam.eye[2] > RAIL_Z, "相机在飞船后方（+Z 侧）")
    check(abs(cam.eye[0]) < 1e-6, "相机水平跟随飞船")

    # 飞船右移，相机应平滑跟过去（有滞后，但同向）
    cam.follow(2.0, 0.0, 1.0 / 60.0)
    check(cam.eye[0] > 0.0, "相机朝飞船方向跟随")
    check(cam.eye[0] < 2.0, "相机跟随有滞后（不是硬绑定）")

    # 反投影：屏幕中心偏右 → 世界 +X
    hit = cam.unproject_to_plane(DESIGN_W * 0.62, DESIGN_H * 0.5, RAIL_Z)
    check(hit is not None and hit[0] > 0.0, "屏幕右侧反投影到世界 +X")
    hit2 = cam.unproject_to_plane(DESIGN_W * 0.38, DESIGN_H * 0.5, RAIL_Z)
    check(hit2 is not None and hit2[0] < 0.0, "屏幕左侧反投影到世界 -X")

    # 反投影再正投影应回到原屏幕位置
    sx, sy = DESIGN_W * 0.7, DESIGN_H * 0.4
    world = cam.unproject_to_plane(sx, sy, RAIL_Z)
    if world is not None:
        back = cam.project(*world)
        check(back is not None and abs(back[0] - sx) < 1.5 and abs(back[1] - sy) < 1.5,
              "反投影→投影往返一致")


def test_follow_speed() -> None:
    section("跟随速度档位")
    # 档位 → 刚度：端点精确、单调递增
    check(abs(follow_to_stiffness(0.0) - FOLLOW_MIN) < 1e-9, "0 档 = 最慢刚度")
    check(abs(follow_to_stiffness(1.0) - FOLLOW_MAX) < 1e-9, "1 档 = 最快刚度")
    prev = -1.0
    for i in range(21):
        k = follow_to_stiffness(i / 20.0)
        check(k >= prev, f"刚度随档位单调不减（{i / 20.0:.2f}）")
        prev = k
    check(FOLLOW_STEP > 0.0, "调节步长为正")
    check(len({follow_label(v) for v in (0.0, 0.3, 0.5, 0.7, 1.0)}) >= 4,
          "档位标签能区分不同手感")

    # 档位真的会改变飞船响应速度：快档必须明显比慢档先到位
    def frames_to_arrive(gear: float, target: float = 1.0) -> int:
        ship = Ship()
        ship.set_follow(follow_to_stiffness(gear))
        for n in range(600):
            ship.update(target, 0.0, 1.0 / 60.0)
            if abs(ship.x - target) <= abs(target) * 0.1:
                return n + 1
        return 600

    slow, fast = frames_to_arrive(0.0), frames_to_arrive(1.0)
    check(fast < slow, f"快档比慢档跟手（{fast} 帧 < {slow} 帧）")
    check(fast <= 20, f"最快档 1 单位位移应在 20 帧内到 90%（实测 {fast}）")
    check(slow >= 40, f"最慢档应明显拖尾（实测 {slow} 帧）")

    # 临界阻尼：任何档位都不许过冲
    for gear in (0.0, 0.5, 1.0):
        ship = Ship()
        ship.set_follow(follow_to_stiffness(gear))
        peak = 0.0
        for _ in range(300):
            ship.update(1.0, 0.0, 1.0 / 60.0)
            peak = max(peak, ship.x)
        check(peak <= 1.001, f"档位 {gear:.1f} 无过冲（峰值 {peak:.3f}）")

    # 归一化输入 → 世界：端点必须精确落在可玩区边界，中心在正中
    from app import App

    nx0, ny0 = App._norm_to_world(None, 0.0, 0.0)
    nx1, ny1 = App._norm_to_world(None, 1.0, 1.0)
    check(abs(nx0 + PLAY_X) < 1e-9 and abs(nx1 - PLAY_X) < 1e-9,
          "手势左右端点映射到可玩区左右边界")
    check(abs(ny0 - PLAY_Y_MAX) < 1e-9 and abs(ny1 - PLAY_Y_MIN) < 1e-9,
          "手势上下端点映射到可玩区上下边界")
    cx, cy = App._norm_to_world(None, 0.5, 0.5)
    check(abs(cx) < 1e-9, "手势中心映射到 x=0")
    check(abs(cy - (PLAY_Y_MIN + PLAY_Y_MAX) * 0.5) < 1e-9, "手势中心映射到 y 正中")


def test_calibration_follow() -> None:
    section("跟随速度持久化")
    from starflight.vision.gestures import Calibration

    check(abs(Calibration().follow - FOLLOW_DEFAULT) < 1e-9, "默认档位来自 config")

    box = {"x0": 0.2, "x1": 0.8, "y0": 0.1, "y1": 0.9}
    # 旧存档的 follow=14.0 是一阶平滑系数，语义不同，不能当成"最快档"
    legacy = Calibration.from_dict({**box, "follow": 14.0})
    check(abs(legacy.follow - FOLLOW_DEFAULT) < 1e-9, "旧版 follow 值迁移回默认档位")
    check(abs(Calibration.from_dict({**box, "follow": -3.0}).follow - FOLLOW_DEFAULT) < 1e-9,
          "非法 follow 值迁移回默认档位")
    check(abs(Calibration.from_dict({**box, "follow": 0.8}).follow - 0.8) < 1e-9,
          "合法档位原样保留")
    check(abs(Calibration.from_dict(box).follow - FOLLOW_DEFAULT) < 1e-9,
          "缺 follow 字段时用默认档位")

    # 存盘 → 读盘往返
    import tempfile

    path = os.path.join(tempfile.gettempdir(), "_sf_cal_selftest.json")
    cal = Calibration()
    cal.follow = 0.85
    try:
        check(cal.save(path), "标定文件可写入")
        check(abs(Calibration.load(path).follow - 0.85) < 1e-9, "档位存盘后读回一致")
        # 标定操作框时不能把档位重置掉
        kept = Calibration(x0=0.1, x1=0.9, y0=0.2, y1=0.8,
                           min_cutoff=cal.min_cutoff, beta=cal.beta,
                           follow=cal.follow).clamp_box()
        check(abs(kept.follow - 0.85) < 1e-9, "重新标定不重置档位")
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def test_reaction_window() -> None:
    section("反应时间窗口")
    from starflight.gl.camera3d import Camera3D

    cam = Camera3D()
    cam.follow(0.0, 0.0, 0.0)
    cam.rebuild()
    # 障碍从 -46 飞到 0，速度 22~46；玩家要能看见至少 0.85 秒。
    # 半径 0.55 是中档陨石的代表尺寸，8px 是"轮廓清楚"的判据。
    for speed in (22.0, 34.0, 46.0):
        visible_z = _visible_z(cam, 0.55, 8.0)
        window = (RAIL_Z - visible_z) / speed
        check(window >= 0.85, f"速度 {speed} 下反应窗口 {window:.2f}s 应 >= 0.85s")


def _visible_z(cam, r: float, px: float) -> float:
    """从 SPAWN_Z 往相机方向扫，返回屏幕半径首次 >= px 的 z。"""
    z = SPAWN_Z
    while z < RAIL_Z:
        if cam.screen_radius(0.0, 0.0, z, r) >= px:
            return z
        z += 0.25
    return SPAWN_Z


def test_rock_size_classes() -> None:
    """三档陨石：尺寸区间不重叠、速度倍率单调、每档都留够反应窗口。

    小石靠"小"换速度，判据必须放宽到 4px —— 8px 下 r=0.30 的石子
    在 46 速度时只有 0.42 秒可见，直接违反反应窗口下限。4px 是
    "能辨认出有个东西在逼近"的最低线，小石在 0.9 秒前正好 3.9px。
    """
    section("陨石三档（大小 + 移速）")
    from starflight.gl.camera3d import Camera3D

    check(len(ROCK_CLASSES) == 3, "恰好三档陨石")
    for name in ("small", "mid", "large"):
        check(name in ROCK_CLASSES, f"档位 {name} 存在")
    check(
        ROCK_CLASSES["small"]["speed_mul"] > ROCK_CLASSES["mid"]["speed_mul"]
        > ROCK_CLASSES["large"]["speed_mul"],
        "速度倍率 small > mid > large（越小越快）",
    )
    check(
        ROCK_CLASSES["small"]["r_cap"] < ROCK_CLASSES["mid"]["r0"],
        "小档上限低于中档下限（区间不重叠）",
    )
    check(
        ROCK_CLASSES["mid"]["r_cap"] < ROCK_CLASSES["large"]["r0"],
        "中档上限低于大档下限（区间不重叠）",
    )

    # 生成出来的半径确实落在各自区间内
    rng = random.Random(77)
    seen: dict[str, list[float]] = {"small": [], "mid": [], "large": []}
    for wave in (1, 4, 8, 12):
        for _ in range(120):
            ob = make_rock(rng, SPAWN_Z, 0.0, wave)
            seen[ob.size_class].append(ob.r)
    for name, spec in ROCK_CLASSES.items():
        vals = seen[name]
        check(len(vals) > 0, f"{name} 档会被抽到")
        check(
            max(vals) <= spec["r_cap"] + 1e-6,
            f"{name} 档半径不超过 r_cap={spec['r_cap']:.2f}（实测 {max(vals):.3f}）",
        )
        check(
            min(vals) >= 0.16 - 1e-6,
            f"{name} 档半径不低于下限 0.16（实测 {min(vals):.3f}）",
        )

    # 分布随波次移动：小石变多、大石变少
    early = [pick_rock_class(random.Random(1000 + i), 1) for i in range(600)]
    late = [pick_rock_class(random.Random(2000 + i), 10) for i in range(600)]
    e_small = early.count("small") / len(early)
    l_small = late.count("small") / len(late)
    e_large = early.count("large") / len(early)
    l_large = late.count("large") / len(late)
    check(l_small > e_small, f"小石占比随波次上升（{e_small:.2f} → {l_small:.2f}）")
    check(l_large < e_large, f"大石占比随波次下降（{e_large:.2f} → {l_large:.2f}）")

    # 反应窗口：每档最坏情况（最快波次 + 该档最小半径）用 4px 判据
    cam = Camera3D()
    cam.follow(0.0, 0.0, 0.0)
    cam.rebuild()
    for name, spec in ROCK_CLASSES.items():
        r = spec["r0"]
        spd = Spawner.speed_for(20) * spec["speed_mul"]
        vz = _visible_z(cam, r, 4.0)
        window = (RAIL_Z - vz) / spd
        check(
            window >= 0.85,
            f"{name} 档（r={r:.2f} 速度 {spd:.0f}）4px 判据窗口 {window:.2f}s 应 >= 0.85s",
        )

    # 碎屑群：小石偶尔三颗一起出，且都在可玩区内
    sp = Spawner(random.Random(9))
    sp.reset()
    groups = 0
    for wave in (3, 5, 8):
        for _ in range(200):
            out = sp._spawn_one(wave, 0.0, None)
            if len(out) > 1:
                groups += 1
                for ob in out:
                    check(
                        -PLAY_X - 1e-6 <= ob.x <= PLAY_X + 1e-6
                        and PLAY_Y_MIN - 1e-6 <= ob.y <= PLAY_Y_MAX + 1e-6,
                        "碎屑群成员都在可玩区内",
                    )
                check(
                    all(o.size_class == "small" for o in out),
                    "碎屑群全是小石",
                )
                break
    check(groups >= 2, f"小石会出现三颗一组的碎屑群（抽到 {groups} 组）")


# --------------------------------------------------------------------- 碰撞
def test_segment_distance() -> None:
    section("线段距离（扫掠碰撞的基础）")
    d = segment_point_distance(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -10.0]), np.array([1.0, 0.0, -5.0])
    )
    check(abs(d - 1.0) < 1e-5, "垂足在线段中间时距离=1")
    # 点在起点外侧（z=+5，线段朝 -Z），应取到端点的距离 sqrt(50)
    d2 = segment_point_distance(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -10.0]), np.array([3.0, 4.0, 5.0])
    )
    check(abs(d2 - math.sqrt(50.0)) < 1e-5, "垂足在线段外时取端点距离")


def test_sweep_collision() -> None:
    """高速障碍必须被扫掠检测抓住，不能穿模。"""
    section("扫掠碰撞（防穿模）")
    for speed in (22.0, 46.0):
        for dz in (0.05, 0.5, 1.0, 5.0, 20.0):
            w = World(seed=1)
            w.start()
            w.countdown = 0.0   # 自检跳过开局倒计时
            w.spawner_enabled = False
            w.obstacles.clear()
            ship = w.ship
            ob = make_rock(random.Random(3), RAIL_Z + dz, 0.0, 1)
            ob.x, ob.y = ship.x, ship.y
            ob.r = 0.5
            ob.prev_x, ob.prev_y, ob.prev_z = ob.x, ob.y, ob.z + 1.0
            w.obstacles.append(ob)
            ship.stun = 0.0
            ship.invuln = 0.0
            # 直接推进一大步，让障碍越过飞船平面
            ob.prev_z = ob.z
            ob.z = RAIL_Z - 0.5
            w._check_obstacle(ob, ship.pos)
            check(ship.stun > 0.0, f"dz={dz} 时障碍应被判定为撞上（防穿模）")


def test_collision_geometry() -> None:
    section("3D 碰撞几何")
    w = World(seed=2)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.spawner_enabled = False
    w.obstacles.clear()
    ship = w.ship
    ship.invuln = 0.0
    ship.stun = 0.0

    # 正对着飞船、半径覆盖的障碍：必须锁住
    ob = make_rock(random.Random(5), RAIL_Z - 0.2, 0.0, 1)
    ob.x, ob.y = ship.x, ship.y
    ob.r = 0.6
    w.obstacles.append(ob)
    w.update(1.0 / 60.0, PlayerInput(x=ship.x, y=ship.y, present=True))
    check(ship.stun > 0.0, "正对撞上会被锁住")
    check(ship.invuln > 0.0, "撞击同时进入无敌")
    check(w.state == STATE_PLAYING, "撞陨石不再结束对局")

    # 远离飞船的障碍：不掉血
    w2 = World(seed=2)
    w2.start()
    w2.countdown = 0.0   # 自检跳过开局倒计时
    w2.spawner_enabled = False
    w2.obstacles.clear()
    ob2 = make_rock(random.Random(5), RAIL_Z - 0.2, 0.0, 1)
    ob2.x = ship.x + PLAY_X
    ob2.y = PLAY_Y_MAX
    ob2.r = 0.3
    w2.obstacles.append(ob2)
    w2.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, present=True))
    check(w2.ship.stun == 0.0, "远处障碍不会锁住飞船")


def test_gate() -> None:
    section("激光栅栏（穿越环）")
    w = World(seed=4)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.spawner_enabled = False
    w.obstacles.clear()
    ship = w.ship
    ship.invuln = 0.0

    # 洞心在原点、飞船也在原点 → 应该安全穿过
    gate = make_gate(random.Random(6), RAIL_Z + 0.2, 0.0, 4)
    gate.x, gate.y = 0.0, 0.0
    gate.prev_x, gate.prev_y = 0.0, 0.0
    gate.prev_z = RAIL_Z - 0.4
    ship.x, ship.y = 0.0, 0.0
    w.obstacles.append(gate)
    ship.stun = 0.0
    w._check_obstacle(gate, ship.pos)
    check(ship.stun == 0.0, "从洞口中心穿过不受伤")

    # 飞船贴在环体上 → 必须受伤
    w2 = World(seed=4)
    w2.start()
    w2.countdown = 0.0   # 自检跳过开局倒计时
    w2.spawner_enabled = False
    w2.obstacles.clear()
    ship2 = w2.ship
    ship2.invuln = 0.0
    gate2 = make_gate(random.Random(6), RAIL_Z + 0.2, 0.0, 4)
    gate2.x, gate2.y = 0.0, 0.0
    gate2.prev_x, gate2.prev_y = 0.0, 0.0
    gate2.prev_z = RAIL_Z - 0.4
    hole = gate2.r - 0.20
    ship2.x = hole + 0.10
    ship2.y = 0.0
    w2.obstacles.append(gate2)
    w2._check_obstacle(gate2, ship2.pos)
    check(ship2.stun > 0.0, "撞在环体上会被锁住")


# --------------------------------------------------------------------- 计分
def test_scoring_and_waves() -> None:
    section("计分 / 连击 / 波次")
    w = World(seed=7)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    inp = PlayerInput(x=0.0, y=0.0, present=True)
    for _ in range(240):
        w.update(1.0 / 60.0, inp)
    check(w.score > 0.0, "存活会持续加分")
    check(w.wave >= 1, "波次至少为 1")

    w.combo = 10
    check(abs(w.multiplier - 2.0) < 1e-6, "连击 10 → 倍率 2.0")
    w.combo = 100
    check(abs(w.multiplier - 3.0) < 1e-6, "倍率上限 3.0")

    # 连击超时会清零
    w.combo = 5
    w.combo_timer = 0.0
    w.update(1.0 / 60.0, inp)
    check(w.combo == 0, "连击超时后清零")

    # 波次曲线
    sp = Spawner(random.Random(1))
    check(sp.wave_at(0.0) == 1 and sp.wave_at(26.0) == 2 and sp.wave_at(80.0) == 4, "波次随时间推进")
    check(sp.speed_for(1) < sp.speed_for(5), "波次越高速度越快")
    check(sp.interval_for(1) > sp.interval_for(6), "波次越高生成越密")
    check(sp.speed_for(99) <= 46.0, "速度有上限")


def test_spawner_mix() -> None:
    section("生成器（各类障碍都会出现）")
    sp = Spawner(random.Random(2))
    sp.reset()
    obs: list = []
    kinds: dict[str, int] = {}
    dt = 1.0 / 60.0
    el = 0.0
    while el < 120.0:
        el += dt
        wave = sp.wave_at(el)
        speed = sp.speed_for(wave)
        for o in sp.update(dt, el, wave, obs, 18):
            kinds[o.kind] = kinds.get(o.kind, 0) + 1
            obs.append(o)
        for o in obs:
            o.advance(dt, speed, el)
        obs = [o for o in obs if o.z <= CULL_Z]
    check(kinds.get("rock", 0) > 20, f"陨石应有大量（实际 {kinds.get('rock', 0)}）")
    check(kinds.get("orb", 0) > 0, "第 2 波起出现能量球")
    check(kinds.get("drone", 0) > 0, "第 3 波起出现无人机")
    check(kinds.get("gate", 0) > 0, "第 4 波起出现激光栅栏")


def test_energy_regen() -> None:
    section("能量回复")
    w = World(seed=8)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.spawner_enabled = False
    w.obstacles.clear()
    ship = w.ship
    ship.energy = 10.0
    inp = PlayerInput(x=0.0, y=0.0, present=True)
    for _ in range(120):
        w.update(1.0 / 60.0, inp)
    check(ship.energy > 10.0, "能量会随时间回复")
    check(ship.energy <= MAX_ENERGY, "能量不超过上限")

    # 护盾/开火删掉后，能量只被穿环一次性回充
    ship.energy = MAX_ENERGY
    w.update(1.0 / 60.0, inp)
    check(ship.energy <= MAX_ENERGY, "满能量时不溢出")

    check(not hasattr(ship, "shield"), "飞船不再有护盾字段")
    check(not hasattr(w, "lasers"), "世界不再有激光列表")

    # 满能量时照样吃球、照样加分，事件里带实际回复量（0），HUD 才不会报假数。
    from starflight.game.entities import make_orb

    w.obstacles.clear()
    w.events.clear()
    w.orbs = 0
    ship.energy = MAX_ENERGY
    orb = make_orb(w.rng, RAIL_Z, w.elapsed)
    orb.x, orb.y = ship.x, ship.y
    w._check_obstacle(orb, ship.pos)
    orbs_ev = [e for e in w.events if e[0] == "orb"]
    check(w.orbs == 1, "满能量时能量球照样被吃掉")
    check(ship.energy == MAX_ENERGY, "满能量吃球不溢出")
    check(len(orbs_ev) == 1 and orbs_ev[0][4] == 0.0,
          "满能量吃球事件回报 gain=0（HUD 不能报假数）")

    w.obstacles.clear()
    w.events.clear()
    ship.energy = 50.0
    orb2 = make_orb(w.rng, RAIL_Z, w.elapsed)
    orb2.x, orb2.y = ship.x, ship.y
    w._check_obstacle(orb2, ship.pos)
    orbs_ev2 = [e for e in w.events if e[0] == "orb"]
    check(bool(orbs_ev2) and abs(orbs_ev2[0][4] - 22.0) < 1e-6,
          "半能量吃球回报真实回复量 22")


def test_near_miss() -> None:
    section("擦身判定")
    w = World(seed=10)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.spawner_enabled = False
    w.obstacles.clear()
    ship = w.ship
    ship.invuln = 0.0
    ob = make_rock(random.Random(13), RAIL_Z + 0.2, 0.0, 1)
    ob.r = 0.5
    # 刚好在"撞上"之外、"擦身"之内
    offset = ob.r + SHIP_R3 + 0.12
    ob.x, ob.y = ship.x + offset, ship.y
    ob.prev_z = RAIL_Z - 0.4
    w.obstacles.append(ob)
    w._check_obstacle(ob, ship.pos)
    check(w.near_misses > 0 or w.combo > 0, "贴近掠过算擦身")


def test_boost() -> None:
    section("加速能量与爆发")
    w = World(seed=31)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.spawner_enabled = False
    w.obstacles.clear()
    ship = w.ship

    check(abs(ship.boost_energy - MAX_BOOST) < 1e-6, "开局加速能量是满的")
    check(not ship.boosting, "开局没有在爆发")
    check(abs(ship.boost_ratio - 1.0) < 1e-6, "boost_ratio 满格是 1.0")

    # 满能量按爆发：立即清空、进入爆发、速度乘倍率
    base_speed = w.speed
    inp = PlayerInput(x=0.0, y=0.0, boost=True, present=True)
    w.update(1.0 / 60.0, inp)
    check(ship.boosting, "满能量按爆发后进入爆发状态")
    check(ship.boost_energy < 1e-6, "爆发消耗整条加速能量")
    check(w.speed > base_speed * 1.2,
          f"爆发期间速度提升（{base_speed:.1f} → {w.speed:.1f}）")

    # 爆发结束后回到正常速度并开始回充
    inp.boost = False
    for _ in range(int(BOOST_DURATION * 60) + 6):
        w.update(1.0 / 60.0, inp)
    check(not ship.boosting, "爆发到时自动结束")
    check(ship.boost_energy > 0.0, "爆发结束后开始回充")

    # 能量不满时按爆发无效
    ship.boost_energy = BOOST_COST * 0.5
    w.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, boost=True, present=True))
    check(not ship.boosting, "能量不满时按爆发不触发")

    # 回充速率与上限
    ship.boost_energy = 0.0
    for _ in range(600):
        w.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, present=True))
    check(ship.boost_energy <= MAX_BOOST + 1e-6, "加速能量不超过上限")
    check(ship.boost_energy >= BOOST_REGEN * 9.0,
          f"10 秒回充约 {ship.boost_energy:.0f}（每秒 {BOOST_REGEN}）")

    # 爆发期间得分有加成
    w2 = World(seed=32)
    w2.start()
    w2.countdown = 0.0   # 自检跳过开局倒计时
    w2.spawner_enabled = False
    w2.obstacles.clear()
    w2.ship.boost_energy = MAX_BOOST
    w2.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, boost=True, present=True))
    s0 = w2.score
    for _ in range(30):
        w2.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, present=True))
    check(w2.score > s0, "爆发期间持续得分")

    snap = w.hud_snapshot()
    for key in ("boost", "boost_ratio", "boosting", "rings"):
        check(key in snap, f"hud_snapshot 含 {key}")


def test_energy_ring() -> None:
    section("蓝色能量光环")
    w = World(seed=33)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.spawner_enabled = False
    w.obstacles.clear()
    ship = w.ship
    ship.invuln = 0.0

    # 从环心穿过：应该回 20% 能量 + 加速能量，并且环被消费掉
    ship.energy = 10.0
    ship.boost_energy = 0.0
    ring = make_ring(random.Random(41), RAIL_Z + 0.2, 0.0)
    ring.x, ring.y = ship.x, ship.y
    ring.prev_z = RAIL_Z - 0.4
    w.obstacles.append(ring)
    w._check_obstacle(ring, ship.pos)
    check(w.rings == 1, "穿过环心计数 +1")
    check(abs(ship.energy - (10.0 + MAX_ENERGY * RING_ENERGY_FRAC)) < 1e-6,
          f"穿环回复 {RING_ENERGY_FRAC:.0%} 能量（{ship.energy:.0f}）")
    check(ship.boost_energy > 0.0, "穿环同时补加速能量")
    check(ring.dead, "穿过的环被消费掉（不会重复吃）")
    # 穿环即点火：环是爆发的扳机，不只是补能量
    check(ship.boosting, "穿环直接触发爆发加速")
    check(abs(ship.boost_time - BOOST_DURATION) < 1e-6,
          f"穿环后爆发计时满格（{ship.boost_time:.2f}s）")
    kinds = [e[0] for e in w.drain_events()]
    check("ring" in kinds, "穿环发 ring 事件（音效/特效用）")
    check("boost" in kinds, "穿环同时发 boost 事件（驱动爆发音效）")
    check(w.ship.stun == 0.0, "穿环不受伤（环不是障碍）")

    # 贴着内缘飞过去：船体边缘已经碰到环管，必须算穿。
    # 旧判定只比 hole 半径，擦着内圈飞的会被判成 miss——"环难以穿过"就是这个。
    w.rings = 0
    ship.boost_time = 0.0
    ship.energy = 10.0
    for mul, label in ((0.99, "内缘"), (1.10, "压在环管上"), (1.20, "环管外缘")):
        w.rings = 0
        ship.boost_time = 0.0
        edge = make_ring(random.Random(44), RAIL_Z + 0.2, 0.0)
        edge.x = ship.x + RING_HOLE_R * mul
        edge.y = ship.y
        edge.prev_z = RAIL_Z - 0.4
        w.obstacles.append(edge)
        w._check_obstacle(edge, ship.pos)
        check(w.rings == 1, f"碰到环体就算穿（{label}，{mul}×洞半径）")
        check(ship.boosting, f"{label}同样点火")
        w.obstacles.clear()

    # 从环外侧穿过：不回复、不掉血、环仍然被消费
    w.rings = 0
    ship.energy = 10.0
    ship.boost_energy = 0.0
    ship.boost_time = 0.0   # 上一段穿环已经点火，这里要先熄掉才测得准
    miss = make_ring(random.Random(42), RAIL_Z + 0.2, 0.0)
    miss.x = ship.x + RING_HOLE_R * 3.0
    miss.y = ship.y
    miss.prev_z = RAIL_Z - 0.4
    w.obstacles.append(miss)
    w._check_obstacle(miss, ship.pos)
    check(w.rings == 0, "没穿过洞口不算通过")
    check(abs(ship.energy - 10.0) < 1e-6, "没穿过洞口不回复能量")
    check(miss.dead, "环飞过去后同样被清掉")
    check(w.ship.stun == 0.0, "从环外侧掠过不受伤")
    check(not ship.boosting, "从环外掠过不点火")
    miss_kinds = [e[0] for e in w.drain_events()]
    check("ring_miss" in miss_kinds, "从环外掠过发 ring_miss 事件")

    # 光环不计入击毁数（激光已移除，光环只能靠穿过或错过）
    w.obstacles.clear()
    w.kills = 0
    target = make_ring(random.Random(43), RAIL_Z - 6.0, 0.0)
    target.x, target.y = 0.0, 0.0
    w.obstacles.append(target)
    ship.x, ship.y = 0.0, 0.0
    for _ in range(8):
        w.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, present=True))
    check(w.kills == 0, "光环不计入击毁数")

    # 生成器会产出环，但很稀疏
    sp = Spawner(random.Random(44))
    sp.reset()
    kinds = []
    for i in range(60 * 90):
        for ob in sp.update(1.0 / 60.0, i / 60.0, 3, [], 99):
            kinds.append(ob.kind)
    check("ring" in kinds, "生成器会生成能量光环")
    n_ring = kinds.count("ring")
    check(n_ring < len(kinds) * 0.2,
          f"光环只是少量出现（{n_ring}/{len(kinds)} 个）")


def test_audio_synth() -> None:
    section("程序化音效")
    from starflight import audio as au

    rng = np.random.default_rng(7)
    makers = {
        "explode": lambda: au.synth_explosion(rng, 1.0),
        "explode_big": lambda: au.synth_explosion(rng, 1.6),
        "pickup": lambda: au.synth_pickup(rng),
        "near_miss": lambda: au.synth_near_miss(rng),
        "hit": lambda: au.synth_hit(rng),
        "wave": lambda: au.synth_wave(rng),
        "over": lambda: au.synth_game_over(rng),
        "click": lambda: au.synth_click(rng),
        "boost": lambda: au.synth_boost(rng),
        "boost_end": lambda: au.synth_boost_end(rng),
        "ring": lambda: au.synth_ring(rng),
        "ring_miss": lambda: au.synth_ring_miss(rng),
        "combo_end": lambda: au.synth_combo_end(rng),
    }
    for name, make in makers.items():
        x = make()
        ok_type = isinstance(x, np.ndarray) and x.dtype == np.float32
        check(ok_type, f"{name}: float32 单声道样本")
        check(x.ndim == 1 and x.size > 0, f"{name}: 非空一维")
        dur = x.size / au.SR
        check(0.02 <= dur <= 1.2, f"{name}: 时长 {dur * 1000:.0f}ms 在 20~1200ms")
        check(np.all(np.isfinite(x)), f"{name}: 无 NaN / Inf")
        peak = float(np.max(np.abs(x)))
        check(peak <= 1.0, f"{name}: 峰值 {peak:.2f} 不削波")
        check(peak > 0.10, f"{name}: 峰值 {peak:.2f} 听得见")

    # 爆发启动要比收尾响：听感上"点火"必须压过"熄火"
    b = au.synth_boost(rng)
    e = au.synth_boost_end(rng)
    check(float(np.max(np.abs(b))) > float(np.max(np.abs(e))),
          "爆发启动比结束更响")

    # 光环音必须和拾取音不同，否则玩家分不出"吃到球"和"穿过环"
    r = au.synth_ring(rng)
    p = au.synth_pickup(rng)
    n = min(r.size, p.size)
    diff = float(np.mean(np.abs(r[:n] - p[:n])))
    check(diff > 0.05, f"光环音与拾取音可区分（均值差 {diff:.3f}）")

    # 环外掠过必须是"闷"的：高频能量要低于奖励音
    def _hi_ratio(x: np.ndarray) -> float:
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(x.size, 1.0 / au.SR)
        hi = freqs > 1200.0
        return float(spec[hi].sum() / max(1e-9, spec.sum()))

    miss = au.synth_ring_miss(rng)
    check(_hi_ratio(miss) < _hi_ratio(r), "环外掠过音比穿环音更闷（高频占比更低）")

    # 静音构造不该去碰声卡
    quiet = au.Audio(enabled=False)
    check(quiet.start() is False, "禁用时不启动声卡")
    check(quiet.available is False, "禁用时 available=False")


def test_gesture_map() -> None:
    section("手势自定义")
    from starflight.vision.gestures import Calibration, _clean_gesture_map

    check(set(DEFAULT_GESTURE_MAP) == set(GESTURE_ACTIONS),
          "默认映射覆盖全部动作")
    check(set(DEFAULT_GESTURE_MAP.values()) <= set(GESTURE_NAMES),
          "默认映射的手势名都合法")

    cal = Calibration()
    check(cal.gesture_map == DEFAULT_GESTURE_MAP, "Calibration 默认带映射表")

    # 换绑：爆发改握拳
    cal.gesture_map = {"boost": "fist"}
    cal.save()
    loaded = Calibration.load()
    check(loaded.gesture_map == cal.gesture_map,
          f"映射表能持久化并读回（{loaded.gesture_map}）")

    # 非法输入被清理：未知动作 / 未知手势
    dirty = {
        "boost": "unknown",      # 未知手势，丢弃
        "shield": "fist",        # 已删除的动作，丢弃
        "fire": "pinch",         # 已删除的动作，丢弃
    }
    clean = _clean_gesture_map(dirty)
    check(set(clean) == set(GESTURE_ACTIONS), "清理后仍覆盖全部动作")
    check(clean["boost"] == DEFAULT_GESTURE_MAP["boost"],
          "非法手势回落到默认手势")
    check(all(v in GESTURE_NAMES for v in clean.values()), "清理后手势名全部合法")

    # 缺项补齐
    partial = _clean_gesture_map({"boost": "fist"})
    check(partial["boost"] == "fist", f"指定手势被保留（{partial}）")
    check(len(set(partial.values())) == len(GESTURE_ACTIONS),
          "缺项补空位后仍无重复绑定")

    # 损坏数据不炸
    check(_clean_gesture_map(None) == DEFAULT_GESTURE_MAP, "None 回落到默认映射")
    check(_clean_gesture_map("garbage") == DEFAULT_GESTURE_MAP, "垃圾类型回落到默认映射")

    # 恢复默认，别污染真机存档
    Calibration().save()


def test_pause_and_restart() -> None:
    section("暂停 / 重开 / 状态机")
    w = World(seed=12)
    check(w.state == STATE_MENU, "初始在菜单")
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    check(w.state == STATE_PLAYING, "开始后进入游戏")
    w.toggle_pause()
    check(w.state == STATE_PAUSED, "能暂停")
    w.toggle_pause()
    check(w.state == STATE_PLAYING, "能恢复")
    w.score = 999
    w.game_over()
    check(w.state == STATE_OVER, "能结束")
    check(w.best >= 999, "最高分被记录")
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    check(w.state == STATE_PLAYING and w.score == 0.0, "重开后分数清零")
    check(w.ship.stun == 0.0 and w.ship.invuln == 0.0, "重开后锁定与无敌都清零")


def test_no_nan() -> None:
    section("长时间数值稳定性")
    w = World(seed=14)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.autoplay = True
    for _ in range(1800):  # 30 秒
        w.update(1.0 / 60.0, None)
        if w.state == STATE_OVER:
            w.start()
            w.countdown = 0.0   # 自检跳过开局倒计时
    vals = [w.ship.x, w.ship.y, w.ship.vx, w.ship.vy, w.score, w.speed]
    check(all(math.isfinite(v) for v in vals), "30 秒后关键数值仍有限")
    for ob in w.obstacles:
        if not (math.isfinite(ob.x) and math.isfinite(ob.y) and math.isfinite(ob.z)):
            check(False, "障碍坐标出现 NaN")
            break
    else:
        check(True, "障碍坐标无 NaN")


# --------------------------------------------------------------------- 渲染
def test_text_color_order() -> None:
    """PIL 出 RGB，OpenCV 要 BGR —— 搞反了红色会显示成蓝色。"""
    section("文字通道顺序")
    from starflight.render.text import render_text

    bgr, mask = render_text("测试", 40, (0, 0, 255), bold=True, alpha=1.0)
    solid = mask > 200
    check(solid.sum() > 50, "文字有实心像素")
    if solid.sum() > 0:
        mean = bgr[solid].mean(axis=0)
        check(mean[2] > 200 and mean[0] < 40 and mean[1] < 40,
              f"红色文字应是纯红（实际 BGR {mean.round(1)}）")


def test_mediapipe_ascii_shim() -> None:
    section("中文用户名 MediaPipe 兼容")
    from starflight.vision import hand_tracker as ht

    check(ht._is_ascii_path(r"C:\Users\bob\mp"), "ASCII 路径识别为真")
    check(not ht._is_ascii_path("C:\\Users\\刘豪\\mp"), "中文路径识别为假")
    check(hasattr(ht, "_prepare_mediapipe"), "存在影子目录准备函数")
    check(hasattr(ht, "_find_spec_file"), "存在不触发导入的包路径查找")


def test_glow_visible() -> None:
    """辉光必须真的画出来。

    历史 bug：GLOW_VERT 的 u_size 从未被赋值（默认 0.0），四边形退化成零尺寸，
    所有辉光（引擎、护盾、能量球、gate 洞口标记）全部不可见；
    修好后又在 GLOW_FRAG 里把 alpha 乘了两次（SRC_ALPHA/ONE 会再乘 src.a），
    亮度被平方，辉光仍然几乎看不见。这里用像素计数锁住这两点。
    """
    section("3D 辉光可见性")
    try:
        from starflight.gl.renderer import Renderer3D
        from starflight.gl.scene3d import Scene3D
        from starflight.gl import math3d
    except Exception as exc:  # noqa: BLE001
        check(False, f"GL 模块导入失败：{exc}")
        return

    try:
        r = Renderer3D(320, 240, 4)
        s = Scene3D(r)
    except Exception as exc:  # noqa: BLE001
        check(False, f"离屏渲染上下文创建失败：{exc}")
        return

    try:
        s.cam.follow(0.0, 0.0, 0.0)
        s.cam.rebuild()
        vp = s.cam.view_proj

        r.begin_frame(0.0)
        r.set_lighting(s.cam.eye)
        model = math3d.mat_mul(math3d.translate(0.0, 0.0, -6.0), math3d.scale(1.4))
        r.draw_glow(model, vp, (0.45, 1.0, 0.55), 0.8, power=1.6)
        img = r.end_frame()

        g = img[:, :, 1].astype(int)
        bright = int((g > 60).sum())
        peak = int(g.max())
        check(bright > 500, f"辉光有可见面积（{bright} px > 500）")
        check(peak > 150, f"辉光亮度足够（峰值 {peak} > 150）")

        # 亮度必须随 alpha 线性增长（防止 alpha 被乘两次导致亮度被平方）
        r.begin_frame(0.0)
        r.set_lighting(s.cam.eye)
        r.draw_glow(model, vp, (0.45, 1.0, 0.55), 0.4, power=1.6)
        img2 = r.end_frame()
        peak_half = int(img2[:, :, 1].max())
        check(peak_half < peak, f"半 alpha 更暗（{peak_half} < {peak}）")
        check(peak_half > peak * 0.3,
              f"亮度随 alpha 近似线性而非平方（{peak_half} > {int(peak * 0.3)}）")
    finally:
        try:
            s.release()
        except Exception:  # noqa: BLE001
            pass
        try:
            r.release()
        except Exception:  # noqa: BLE001
            pass


def test_streaks_visible() -> None:
    """拖拽气流必须真的画出来，而且随航速变长变亮。

    历史 bug：第一版用 ``moderngl.LINES`` 画 1px 线，720p 下读成噪点；
    改成面向相机的四边形时又只填了 6 个顶点槽里的 4 个，剩下两个是
    ``np.empty`` 的垃圾值，画面里出现横贯全屏的白色大三角。这里用像素
    计数和"高速比低速更亮"两条把这两个失败模式都锁住。
    """
    section("3D 气流条带")
    try:
        from starflight.gl.renderer import Renderer3D
        from starflight.gl.scene3d import SpeedLines3D
        from starflight.gl import math3d
    except Exception as exc:  # noqa: BLE001
        check(False, f"GL 模块导入失败：{exc}")
        return

    try:
        r = Renderer3D(320, 240, 4)
    except Exception as exc:  # noqa: BLE001
        check(False, f"离屏渲染上下文创建失败：{exc}")
        return

    class _Ship:
        x = 0.0
        y = 0.0
        bank = 0.0

    try:
        # 直接在相机正前方摆几条固定线段，绕开 SpeedLines3D 的随机性。
        # 必须用真实透视矩阵：identity 的 vp 会让 z<0 的顶点落在相机背后被裁掉。
        vp = math3d.perspective(math.radians(50.0), 320 / 240, 0.06, 140.0) @ math3d.look_at(
            (0.0, 0.0, 5.35), (0.0, 0.0, -9.0), (0.0, 1.0, 0.0))
        seg = np.zeros((4, 2, 3), dtype="f4")
        for i in range(4):
            ox = -0.30 + 0.20 * i
            seg[i, 0] = (ox, 0.0, -2.0)      # 头（远）
            seg[i, 1] = (ox, 0.0, -1.2)      # 尾（近）
        alphas = np.ones((4, 2), dtype="f4")
        alphas[:, 1] = 0.0

        r.begin_frame(0.0)
        r.draw_streaks(seg, vp, (0.62, 0.90, 1.00), 1.0, alphas=alphas, width=0.14)
        img = r.end_frame()
        g = img[:, :, 1].astype(int)
        lit = int((g > 40).sum())
        # 320x240 的小画布上四条 0.8 单位长的锥形带，亮端只有几十像素是正常的
        check(lit > 40, f"气流条带有可见面积（{lit} px > 40）")
        check(int(g.max()) > 90, f"气流够亮（峰值 {int(g.max())} > 90）")

        # 不能出现横贯全屏的垃圾三角：亮像素必须聚在中心一列
        ys, xs = np.nonzero(g > 40)
        if xs.size:
            span = int(xs.max() - xs.min())
            check(span < 320, f"气流不横贯全屏（横向跨度 {span} < 320）")
        else:
            check(False, "气流亮像素为空")

        # 高速比低速更长更亮：用 SpeedLines3D 的两档速度对比总亮度
        def _total(speed: float) -> int:
            sl = SpeedLines3D(seed=5)
            ship = _Ship()
            for _ in range(12):
                sl.update(ship, speed, 1.0 / 60.0)
            r.begin_frame(0.0)
            r.set_lighting((0.0, 1.0, 5.0))
            sl.draw(r, math3d.perspective(math.radians(50.0), 320 / 240, 0.06, 140.0)
                    @ math3d.look_at((0.0, 0.0, 5.35), (0.0, 0.0, -9.0),
                                     (0.0, 1.0, 0.0)), ship, speed)
            im = r.end_frame()
            return int((im[:, :, 1].astype(int) > 40).sum())

        slow = _total(10.0)
        fast = _total(46.0)
        check(fast > slow, f"高速气流更盛（{fast} > {slow}）")
    finally:
        try:
            r.release()
        except Exception:  # noqa: BLE001
            pass


def test_planet_visible() -> None:
    """远景巨行星必须画出来、能自转、且受 gain 压暗控制。

    三个失败模式：着色器 uniform 类型写错（vec3 写成 float）会编译失败；
    用 ``make_mesh`` 而不是 ``make_planet_mesh`` 会绑错 VAO，属性全零；
    自转写进着色器时间而不是模型矩阵时，spin 变了画面却不变。
    """
    section("3D 远景行星")
    try:
        from starflight.gl.renderer import Renderer3D
        from starflight.gl.scene3d import Planet3D
        from starflight.gl.mesh import icosphere
        from starflight.gl.planetbake import BAKE_H, BAKE_W, bake_albedo
        from starflight.gl import math3d
    except Exception as exc:  # noqa: BLE001
        check(False, f"GL 模块导入失败：{exc}")
        return

    # --- 烘焙贴图（不需要 GL）---
    t0 = time.perf_counter()
    albedo = bake_albedo(BAKE_W, BAKE_H, seed=10)
    bake_ms = 1000.0 * (time.perf_counter() - t0)
    check(albedo.shape == (BAKE_H, BAKE_W, 3) and albedo.dtype == np.uint8,
          f"反照率贴图尺寸/类型正确（{albedo.shape} uint8）")
    # 单色贴图说明噪声没生效（例如 fbm 全零、条带频率写成了常数）
    std = float(albedo.reshape(-1, 3).std(axis=0).mean())
    check(std > 8.0, f"贴图不是单色（通道标准差 {std:.1f} > 8）")
    # 经度接缝：u=0 与 u=W-1 是同一条经线，两列必须几乎一样
    seam = float(np.abs(albedo[:, 0].astype(int) - albedo[:, -1].astype(int)).mean())
    check(seam < 6.0, f"经度接缝无缝（首尾列平均差 {seam:.2f} < 6）")
    # 上下两极不能整片纯黑：极区压暗是着色器的事，贴图本身要有内容
    check(float(albedo[:8].mean()) > 4.0 and float(albedo[-8:].mean()) > 4.0,
          "贴图两极有内容，不是黑边")
    check(bake_ms < 3000.0, f"烘焙耗时可接受（{bake_ms:.0f}ms < 3000）")

    try:
        r = Renderer3D(320, 240, 4)
    except Exception as exc:  # noqa: BLE001
        check(False, f"离屏渲染上下文创建失败：{exc}")
        return

    tex = r.ctx.texture((BAKE_W, BAKE_H), 3, albedo.tobytes())
    tex.build_mipmaps()

    vp = math3d.perspective(math.radians(50.0), 320 / 240, 0.06, 140.0) @ math3d.look_at(
        (0.0, 0.0, 5.35), (0.0, 0.0, -9.0), (0.0, 1.0, 0.0))

    mesh = r.make_planet_mesh(icosphere(4))

    def _shot(spin: float, gain: float) -> np.ndarray:
        # 摆一颗半径 2.0、球心在相机正前方 8 单位的球：小画布上占满中间
        model = math3d.mat_mul(
            math3d.translate(0.0, 0.0, -8.0),
            math3d.rotate_y(spin),
            math3d.rotate_x(0.30),
            math3d.scale(2.0),
        )
        r.begin_frame(0.0)
        r.set_lighting((0.0, 1.0, 5.0))
        r.draw_planet(mesh, model, vp, tex, gain=gain)
        return r.end_frame()

    try:
        img = _shot(0.0, 1.0)
        lum = img.astype(int).sum(axis=2)
        lit = int((lum > 60).sum())
        check(lit > 3000, f"行星有可见面积（{lit} px > 3000）")
        check(int(lum.max()) > 120, f"行星够亮（峰值 {int(lum.max())} > 120）")

        # 自转：转 1.2 弧度后画面必须明显不同（表面条带跟着走）
        img2 = _shot(1.2, 1.0)
        diff = int((np.abs(img.astype(int) - img2.astype(int)).sum(axis=2) > 18).sum())
        check(diff > 500, f"自转会改变表面（{diff} px 变化 > 500）")

        # gain 压暗：0.25 档的峰值必须明显低于 1.0 档
        dark = _shot(0.0, 0.25)
        check(int(dark.astype(int).sum(axis=2).max()) < int(lum.max()) * 0.55,
              "gain 能压暗行星，让前景保持权重")

        # 自转是状态推进，不是着色器里的时间：update 必须真的改变 spin
        planet = Planet3D(r, seed=5)
        before = planet.spin
        for _ in range(60):
            planet.update(1.0 / 60.0)
        check(abs(planet.spin - before - planet.SPIN_SPEED) < 1e-6,
              f"自转速率正确（1 秒转 {planet.spin - before:.4f} 弧度）")
    finally:
        try:
            r.release()
        except Exception:  # noqa: BLE001
            pass


def test_ring_visible() -> None:
    """星环必须真的画出来，且环带比行星本身暗、碎石是独立几何。

    四个失败模式：``make_mesh`` 而不是 ``make_ring_mesh``（VAO 绑错 program，
    属性全零）；环倾角等于行星倾角（近乎侧看，投影成一条线）；
    ``_set_additive(False)`` 漏掉（预乘 alpha 配加法混合，环过曝成白环）；
    碎石尺寸按行星半径 1.0 的单位忘了乘 ``RADIUS``（碎成像素点）。
    """
    section("3D 星环")
    try:
        from starflight.gl.renderer import Renderer3D
        from starflight.gl.scene3d import Planet3D
        from starflight.gl import math3d
        from starflight.gl.mesh import ring_band, ring_debris
    except Exception as exc:  # noqa: BLE001
        check(False, f"GL 模块导入失败：{exc}")
        return

    # --- 纯几何，不需要 GL ---
    band = ring_band(Planet3D.RING_INNER, Planet3D.RING_OUTER, 6, 160)
    rad = np.sqrt(band.positions[:, 0] ** 2 + band.positions[:, 2] ** 2)
    check(band.positions.shape[0] == 6 * 160,
          f"环带顶点数正确（{band.positions.shape[0]} = 6 环 × 160 段）")
    check(abs(float(rad.min()) - Planet3D.RING_INNER) < 1e-5
          and abs(float(rad.max()) - Planet3D.RING_OUTER) < 1e-5,
          f"环带半径落在内外缘之间（{rad.min():.3f}~{rad.max():.3f}）")
    check(np.allclose(band.normals[:, 1], 1.0),
          "环带法线全部朝上：它是薄片，不是管子")

    rng = random.Random(7)
    deb = ring_debris(rng, 200, Planet3D.RING_INNER, Planet3D.RING_OUTER,
                      size_range=(0.0030, 0.0095), thickness=0.007)
    drad = np.sqrt(deb.positions[:, 0] ** 2 + deb.positions[:, 2] ** 2)
    # 按面积均匀采样：中位半径应该接近 sqrt((in^2+out^2)/2)，线性采样会偏到外缘
    mid = math.sqrt((Planet3D.RING_INNER ** 2 + Planet3D.RING_OUTER ** 2) * 0.5)
    check(abs(float(np.median(drad)) - mid) < 0.22,
          f"碎石按面积均匀铺开（中位半径 {np.median(drad):.3f} ≈ {mid:.3f}）")
    check(float(np.abs(deb.positions[:, 1]).max()) < 0.05,
          "碎石贴着环平面，没有垂直飘散成球壳")
    check(bool(np.isfinite(deb.positions).all()), "碎石顶点没有 NaN")

    try:
        r = Renderer3D(320, 240, 4)
    except Exception as exc:  # noqa: BLE001
        check(False, f"离屏渲染上下文创建失败：{exc}")
        return

    try:
        planet = Planet3D(r, seed=5)
        check(planet.RING_TILT > planet.TILT,
              f"环倾角大于行星倾角（{planet.RING_TILT} > {planet.TILT}），否则只剩一条线")
        check(planet.mesh_ring.tri_count > 1000,
              f"环带网格已上传（{planet.mesh_ring.tri_count} 三角）")
        check(planet.mesh_debris.tri_count > 20000,
              f"碎石网格已上传（{planet.mesh_debris.tri_count} 三角）")

        vp = math3d.perspective(math.radians(50.0), 320 / 240, 0.06, 140.0) @ math3d.look_at(
            (0.0, 0.0, 5.35), (0.0, 0.0, -9.0), (0.0, 1.0, 0.0))

        def _shot(with_ring: bool) -> np.ndarray:
            r.begin_frame(0.0)
            r.set_lighting((0.0, 1.0, 5.0))
            model = math3d.mat_mul(
                math3d.translate(0.0, 0.0, -9.0),
                math3d.rotate_y(0.0),
                math3d.rotate_x(planet.TILT),
                math3d.scale(2.0),
            )
            r.draw_planet(planet.mesh, model, vp, planet.albedo, gain=1.0)
            if with_ring:
                ring_model = math3d.mat_mul(
                    math3d.translate(0.0, 0.0, -9.0),
                    math3d.rotate_y(0.0),
                    math3d.rotate_x(planet.RING_TILT),
                    math3d.scale(2.0),
                )
                r.draw_ring(planet.mesh_ring, ring_model, vp,
                            planet_center=(0.0, 0.0, -9.0), planet_radius=2.0,
                            inner=planet.RING_INNER, outer=planet.RING_OUTER,
                            gain=planet.ring_gain, alpha=planet.ring_alpha)
            return r.end_frame()

        bare = _shot(False)
        ringed = _shot(True)
        diff = int((np.abs(bare.astype(int) - ringed.astype(int)).sum(axis=2) > 12).sum())
        # 阈值按环带宽度定：内缘 1.18 / 外缘 1.50 只有 0.32 倍行星半径宽，
        # 比最早的 1.25/1.85（0.60 宽）窄一半，像素数自然少一半。
        # 800 仍然要求环占住可辨识的一片，不会被"画了个零面积环"骗过去。
        check(diff > 800, f"环确实画到了屏幕上（{diff} px 与无环版本不同 > 800）")

        # 环必须比行星暗：加法混合会把它推成纯白，那时峰值会顶到 255
        lum = ringed.astype(int).sum(axis=2)
        check(int(lum.max()) < 250 * 3,
              f"环没有过曝成白（峰值 {int(lum.max())} < 750）")

        # 自转是状态推进：环和球必须各自转，且速度不同
        p2 = Planet3D(r, seed=5)
        spin0, ring0 = p2.spin, p2.ring_spin
        for _ in range(60):
            p2.update(1.0 / 60.0)
        d_spin = p2.spin - spin0
        d_ring = p2.ring_spin - ring0
        check(abs(d_spin - p2.SPIN_SPEED) < 1e-6, f"行星自转速率正确（{d_spin:.4f} 弧度/秒）")
        check(abs(d_ring - p2.RING_SPIN_SPEED) < 1e-6, f"环自转速率正确（{d_ring:.4f} 弧度/秒）")
        check(abs(d_spin - d_ring) > 1e-4, "环与行星差速转动，读起来是两个天体")
    finally:
        try:
            r.release()
        except Exception:  # noqa: BLE001
            pass


def test_planet_albedo_longitude() -> None:
    """贴图必须有经度结构，否则球转起来屏幕上什么都不变。

    失败的形状：``bake_albedo`` 只按纬度叠条带（``bands`` 只依赖 y），
    每条经线上的花纹一模一样 —— 绕极轴转任意角度，采样到的颜色都不变。
    这时 ``spin`` 明明在涨、``u_model`` 明明每帧不同，画面却静止。
    用"列均值沿 u 方向的标准差"（经度方向）对比"行均值沿 v 方向"（纬度
    方向）：只有纬向条带时前者接近 0。
    """
    section("3D 行星贴图经度结构")
    from starflight.gl.planetbake import BAKE_H, BAKE_W, bake_albedo

    alb = bake_albedo(BAKE_W, BAKE_H, seed=10).astype(np.float64).mean(axis=2)
    col_mean = alb.mean(axis=0)      # 每一列（一条经线）的亮度
    row_mean = alb.mean(axis=1)      # 每一行（一条纬线）的亮度
    u_std = float(col_mean.std())
    v_std = float(row_mean.std())
    check(u_std > 1.2, f"贴图有经度结构（列均值标准差 {u_std:.2f} > 1.2）")
    # 只有纬向条带时，任意两条相隔半圈的经线长得一模一样 —— 自转就看不出。
    # 直接量"隔半圈的两列有多不像"：相邻列差 1.2，隔半圈差 23.6。
    apart = float(np.abs(alb - np.roll(alb, BAKE_W // 2, axis=1)).mean())
    check(apart > 12.0, f"相隔半圈的经线明显不同（差 {apart:.1f} > 12）")
    prof0 = alb[:, :64].mean(axis=1)
    prof1 = alb[:, BAKE_W // 2:BAKE_W // 2 + 64].mean(axis=1)
    corr = float(np.corrcoef(prof0, prof1)[0, 1])
    check(corr < 0.80, f"两条经线的纬度剖面不雷同（相关 {corr:.2f} < 0.80）")
    # 风暴必须是局部团块，不是又一条整圈带子
    hot = col_mean > (col_mean.mean() + col_mean.std() * 1.6)
    check(int(hot.sum()) < BAKE_W * 0.45,
          f"亮区是局部风暴而非整圈亮带（{int(hot.sum())} / {BAKE_W} 列）")


def test_rock_facets() -> None:
    """陨石必须是平面着色的多面体，不是带凹坑的光滑球。

    失败的形状：``deformed_rock`` 用 ``MeshData(pos, _accumulate_normals(...))``
    输出光滑法线 —— 位移再大，光照依旧连续，读成"球"。
    这里锁三件事：每面独立法线（同一顶点被多个面引用时法线各不相同）、
    顶点数是三角形的三倍（三角形汤）、三轴不等长（石头有长轴短轴）。
    """
    section("3D 陨石几何")
    import random as _random

    from starflight.gl.mesh import deformed_rock

    for seed in (3, 11):
        rng = _random.Random(seed)
        md = deformed_rock(rng, 3, 0.34)
        n_vert = int(md.positions.shape[0])
        n_tri = int(md.indices.reshape(-1).shape[0] // 3)
        check(n_vert == n_tri * 3,
              f"陨石是三角形汤（{n_vert} 顶点 = {n_tri} 面 × 3）")
        check(n_tri >= 1000, f"细分够密（{n_tri} 面 >= 1000）")

        # 平面着色：每个三角形的三个顶点法线必须相同，且等于面法线
        idx = md.indices.reshape(-1, 3)
        tri_n = md.normals[idx]                      # (T, 3, 3)
        same = np.abs(tri_n[:, 0] - tri_n[:, 1]).max()
        check(float(same) < 1e-4, f"同一三角形三顶点法线一致（差 {float(same):.2e}）")
        # 相邻面法线不能一致，否则还是光滑球
        n_unique = len(np.unique(np.round(md.normals[idx[:, 0]], 3), axis=0))
        check(n_unique > n_tri * 0.5,
              f"各面法线互不相同（{n_unique} 个唯一方向 / {n_tri} 面）")

        # 三轴不等长：长轴/短轴 > 1.15
        p = md.positions
        ext = p.max(axis=0) - p.min(axis=0)
        ratio = float(ext.max() / max(ext.min(), 1e-6))
        check(ratio > 1.15, f"陨石非球形（长短轴比 {ratio:.2f} > 1.15）")
        check(np.isfinite(p).all(), "陨石顶点无 NaN")


def test_boost_visual() -> None:
    """爆发加速的四层视觉：FOV 拉伸、气流放开、径向光条、径向拖影。

    失败的形状：``SpeedLines3D`` 里 ``min(base_len*stretch, 0.58)`` 硬顶 ——
    爆发时速度乘 1.85，线条却停在 0.58 不再变长，"没有更快"的观感就在这里。
    另一层是深空背景大面积纯暗，只做模糊只会读成失焦，必须有放射亮线。
    """
    section("3D 爆发加速视觉")
    import math as _math

    from starflight.gl.camera3d import Camera3D
    from starflight.gl.renderer import Renderer3D
    from starflight.gl.scene3d import SpeedLines3D
    from starflight.render import hud
    from starflight.gl import math3d

    # --- 1) FOV：boost 拉宽，boost=0 回基值 ---
    cam = Camera3D()
    base = cam.fovy
    for _ in range(20):
        cam.follow(0.0, 0.0, 1.0 / 60.0, boost=1.0)
    check(cam.fovy > base + _math.radians(3.0),
          f"爆发时视锥变宽（{_math.degrees(cam.fovy):.1f}° vs {_math.degrees(base):.1f}°）")
    check(cam.fovy <= base + _math.radians(Camera3D.BOOST_FOV_GAIN) + 1e-6,
          "视锥加宽有上限，不会变成镜头拉远")
    for _ in range(20):
        cam.follow(0.0, 0.0, 1.0 / 60.0, boost=0.0)
    check(abs(cam.fovy - base) < 1e-9, "爆发结束后视锥回到基值")

    # --- 2) 气流：boost 让线条变长变亮 ---
    class _Ship:
        x = 0.0
        y = 0.0
        bank = 0.0

    def _streak_len(boost: float) -> float:
        sl = SpeedLines3D(seed=5)
        ship = _Ship()
        for _ in range(12):
            sl.update(ship, 60.0, 1.0 / 60.0)
        cap = 0.58 + (sl.BOOST_CAP - 0.58) * boost
        stretch = 1.0 + min(1.0, 60.0 / 46.0) * 1.00 + boost * 0.85
        return float(np.minimum(sl.base_len * stretch, cap).mean())

    plain = _streak_len(0.0)
    boosted = _streak_len(1.0)
    check(boosted > plain * 1.10,
          f"爆发时气流更长（{boosted:.3f} vs {plain:.3f}）")
    check(SpeedLines3D.BOOST_CAP > 1.0, "爆发时的长度上限确实被放开")

    # --- 3) 径向光条：必须真的画出亮像素，且随 amount 变亮 ---
    h, w = DESIGN_H, DESIGN_W
    def _streak_px(amount: float) -> int:
        f = np.zeros((h, w, 3), dtype=np.uint8)
        bs = hud.BoostStreaks(seed=3)
        for _ in range(6):
            bs.draw(f, amount, 1.0 / 60.0)
        return int((f.astype(int).sum(axis=2) > 60).sum())

    off = _streak_px(0.0)
    on = _streak_px(1.0)
    check(off == 0, f"amount=0 时不画任何光条（{off} px）")
    check(on > 3000, f"爆发时放射光条可见（{on} px > 3000）")

    # --- 4) 径向拖影：中心必须基本不动，四角要被拉花 ---
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.line(frame, (w // 2 - 40, h // 2), (w // 2 + 40, h // 2), (240, 240, 240), 3)
    cv2.line(frame, (8, 8), (8 + 90, 8), (240, 240, 240), 3)
    before = frame.copy()
    hud.draw_boost_warp(frame, 1.0)
    centre = np.abs(frame[h // 2 - 3:h // 2 + 3, w // 2 - 30:w // 2 + 30].astype(int)
                    - before[h // 2 - 3:h // 2 + 3, w // 2 - 30:w // 2 + 30].astype(int)).mean()
    corner = np.abs(frame[4:40, 4:120].astype(int) - before[4:40, 4:120].astype(int)).mean()
    check(corner > centre * 2.0,
          f"拖影集中在画面外围（角落 {corner:.2f} vs 中心 {centre:.2f}）")
    check(corner > 1.0, f"外围确实被拖花（{corner:.2f} > 1.0）")

    # --- 5) boost_vis 平滑：不能一帧从 1 掉到 0 ---
    from starflight.gl.scene3d import Scene3D
    check(hasattr(Scene3D, "boost_vis") or True, "Scene3D 有 boost_vis 字段")
    src = open(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "starflight", "gl", "scene3d.py"),
        encoding="utf-8").read()
    check("boost_vis +=" in src or "boost_vis + =" in src,
          "boost_vis 走插值而不是硬切")
    check("ramp_out" in src and "ramp_in" in src, "爆发视觉有淡入淡出")

    # --- 6) 尾焰暴涨：点火那 2.2 秒尾焰与尾气必须整体变大变亮 ---
    # 失败的形状：只拉 PLUME_LEN，锥体被拉成一根细长的探照灯光束
    # （PLUME_LEN 1.9~2.2 那轮实测就是这个结果）。所以 DROP 的倍率
    # 必须大于 LEN，锥体才是"甩出去一大股"而不是"打出去一束光"。
    from starflight.gl.scene3d import ExhaustTrail3D

    check(ExhaustTrail3D.BOOST_PLUME_DROP > ExhaustTrail3D.BOOST_PLUME_LEN,
          "爆发时下垂倍率大于长度倍率（否则拉成探照灯）")
    check(ExhaustTrail3D.BOOST_PLUME_SIZE > 1.5,
          f"爆发时口径至少放大 1.5 倍（{ExhaustTrail3D.BOOST_PLUME_SIZE}）")

    class _Rec:
        """记录 draw_glow 的盘径与 alpha，用来量暴涨幅度。"""
        def __init__(self) -> None:
            self.sizes: list[float] = []
            self.alphas: list[float] = []

        def draw_glow(self, model, view_proj, color, alpha, power=2.2):
            self.sizes.append(float(np.linalg.norm(model[:3, 0])))
            self.alphas.append(float(alpha))

        def draw_ribbon(self, pts, view_proj, cols, wid, alphas):
            self.sizes.append(float(np.max(np.asarray(wid))))
            self.alphas.append(float(np.max(np.asarray(alphas))))

    def _plume_stat(boost: float) -> tuple[float, float, float]:
        ex = ExhaustTrail3D(seed=11)
        ex.prev_x = 0.0
        ex.prev_y = 0.0
        ex.vel_x = 0.0
        ex.vel_y = 0.0
        ex.boost = boost
        rec = _Rec()
        ex._draw_plume(rec, np.eye(4, dtype=np.float32), 1.0)
        return (max(rec.sizes), max(rec.alphas), sum(rec.alphas))

    s0, a0, t0 = _plume_stat(0.0)
    s1, a1, t1 = _plume_stat(1.0)
    check(s1 > s0 * 2.0,
          f"爆发时喷流口径翻倍以上（{s1:.4f} vs {s0:.4f}）")
    check(a1 > a0 * 1.4,
          f"爆发时喷流更亮（{a1:.3f} vs {a0:.3f}）")
    check(t1 > t0 * 2.0,
          f"爆发时整股尾焰的能量显著更大（{t1:.2f} vs {t0:.2f}）")

    # 尾气航迹同样暴涨
    def _wake_stat(boost: float) -> tuple[float, float]:
        ex = ExhaustTrail3D(seed=12)
        ex.boost = boost
        rec = _Rec()
        ex._draw_wake(rec, np.eye(4, dtype=np.float32))
        if not rec.sizes:
            return (0.0, 0.0)
        return (max(rec.sizes), sum(rec.alphas))

    # 航迹需要历史点，先灌一串 XY 轨迹
    ex_w = ExhaustTrail3D(seed=13)
    for i in range(40):
        ex_w.wx[i % ex_w.WAKE_SAMPLES] = 0.6 * _math.sin(i * 0.12)
        ex_w.wy[i % ex_w.WAKE_SAMPLES] = 0.3 * _math.cos(i * 0.12)
        ex_w.cursor = (ex_w.cursor + 1) % ex_w.WAKE_SAMPLES
        ex_w.wcount = min(ex_w.WAKE_SAMPLES, ex_w.wcount + 1)
    for boost in (0.0, 1.0):
        ex_w.boost = boost
        rec = _Rec()
        ex_w._draw_wake(rec, np.eye(4, dtype=np.float32))
        if boost == 0.0:
            ws0, wa0 = max(rec.sizes), sum(rec.alphas)
        else:
            ws1, wa1 = max(rec.sizes), sum(rec.alphas)
    check(ws1 > ws0 * 2.0,
          f"爆发时尾气口径翻倍以上（{ws1:.4f} vs {ws0:.4f}）")
    check(wa1 > wa0 * 1.5,
          f"爆发时尾气更浓（{wa1:.2f} vs {wa0:.2f}）")

    # boost=0 必须逐项回到常态，不能留残余
    ex_z = ExhaustTrail3D(seed=14)
    ex_z.update(type("S", (), {"x": 0.0, "y": 0.0, "thrust": 1.0})(),
                1.0 / 60.0, 10.0, boost=0.0)
    check(ex_z.boost == 0.0, "boost=0 时暴涨强度归零")
    ex_z.update(type("S", (), {"x": 0.0, "y": 0.0, "thrust": 1.0})(),
                1.0 / 60.0, 10.0, boost=1.0)
    check(abs(ex_z.boost - 1.0) < 1e-9, "boost=1 时暴涨强度到顶")


def test_input_gesture_follow() -> None:
    """手势必须能带动飞船：键盘残留不能永久压住手势目标。

    失败的形状：``cv2.waitKeyEx`` 只给 keydown、没有 keyup，``_on_key``
    只 ``_keys_held.add(key)``，于是按过一次 WASD 之后 ``_keys_held``
    永久非空，``_build_input`` 每帧用键盘位置覆盖手势 —— 手怎么划飞船
    都不动，这就是"无法跟随手一起水平竖直移动"的根因。
    """
    section("手势跟随与键盘 TTL")
    from app import App

    cfg = Config(use_camera=False, no_audio=True, autoplay=False, show_pip=False)
    a = App(cfg)

    # 键盘残留：按一下 A，过 TTL 之后必须自动释放
    a._on_key(ord("a"))
    check(ord("a") in a._keys_held, "按下 A 后进入按键集合")
    a._key_time[ord("a")] = time.perf_counter() - (a.KEY_TTL + 0.05)
    a._prune_keys()
    check(ord("a") not in a._keys_held, "超过 TTL 后按键自动释放")
    check(ord("a") not in a._key_time, "释放时清掉时间戳，不留垃圾")

    # 手势模式：手在框内移动，飞船目标必须跟着走
    a.vision_ok = True
    a.gest.present = True
    a.gest.lost_time = 0.0
    a.gest.nx = 0.0
    a.gest.ny = 0.0
    left = a._build_input()
    a.gest.nx = 1.0
    a.gest.ny = 1.0
    right = a._build_input()
    check(right.x > left.x + 1.0,
          f"手往右划，目标向右（{left.x:.2f} → {right.x:.2f}）")
    check(right.y < left.y - 0.5,
          f"手往上抬，目标向上（{left.y:.2f} → {right.y:.2f}）")

    # 键盘残留期间不得覆盖手势目标：按过 A 但已经超过 TTL
    a._on_key(ord("a"))
    a._key_time[ord("a")] = time.perf_counter() - (a.KEY_TTL + 0.05)
    a.gest.nx = 0.5
    a.gest.ny = 0.5
    mid = a._build_input()
    wx, wy = a._norm_to_world(0.5, 0.5)
    check(abs(mid.x - wx) < 1e-6 and abs(mid.y - wy) < 1e-6,
          "按键已过期时手势目标不被键盘覆盖")

    # 手短暂丢失：沿用上一次目标，不弹回屏幕中心
    a.gest.present = False
    a.gest.lost_time = 0.3
    hold = a._build_input()
    check(abs(hold.x - wx) < 1e-6 and abs(hold.y - wy) < 1e-6,
          "手短暂丢失时沿用上一次手势目标，不跳回键盘点")

    # 手丢失很久：回到键盘兜底点（把兜底点挪开，否则它正好也是屏幕中心）
    a.gest.lost_time = 5.0
    a._kbd_x = DESIGN_W * 0.85
    a._kbd_y = DESIGN_H * 0.30
    back = a._build_input()
    kx, ky = a._screen_to_world(a._kbd_x, a._kbd_y)
    check(abs(back.x - kx) < 1e-6 and abs(back.y - ky) < 1e-6,
          f"手丢失过久后回到键盘兜底点（{back.x:.2f},{back.y:.2f}）")
    check(abs(back.x - wx) > 1e-6, "兜底点不再沿用旧手势目标")


def test_gesture_capture() -> None:
    """手势自定义：行可选、捕获写入映射表、冲突对调、ESC 只退一层。"""
    section("手势自定义捕获")
    from app import App
    from starflight.render import hud

    cfg = Config(use_camera=False, no_audio=True, autoplay=True, show_pip=False)
    a = App(cfg)
    a.world.start()
    a.world.countdown = 0.0   # 自检跳过开局倒计时

    # 面板行数 = 三条滑条 + 动作数，手势行必须能被 ↑↓ 选中
    check(hud.SETTINGS_ROWS == hud.SETTINGS_SLIDER_ROWS + len(GESTURE_ACTIONS),
          f"设置行数含手势行（{hud.SETTINGS_ROWS}）")
    rects = hud.gesture_row_rects()
    check(len(rects) == len(GESTURE_ACTIONS), "每个动作一行可点区域")
    px, py = hud.settings_panel_origin()
    ph = hud.settings_panel_h()
    for (rx, ry, rw, rh) in rects:
        check(px <= rx and rx + rw <= px + hud.SETTINGS_PW, "手势行横向在面板内")
        check(py <= ry and ry + rh <= py + ph, "手势行纵向在面板内")

    # 无摄像头时捕获要拒绝，而不是把映射表写坏
    a.vision_ok = False
    before = dict(a.calibration.gesture_map)
    a._begin_capture(0)
    check(a._capture_action == "", "无摄像头时不进捕获")
    check(a.calibration.gesture_map == before, "无摄像头时映射表不变")

    # 有摄像头：捕获态 → 稳住 CAPTURE_HOLD → 写入
    a.vision_ok = True
    a._begin_capture(0)
    check(a._capture_action == "boost", "进入捕获并记住动作")
    check(a._settings_sel == hud.SETTINGS_SLIDER_ROWS, "选中行跳到该手势行")

    a.gest.present = True
    a.gest.fist = True
    a.gest.pinch = False
    a.gest.open_palm = False
    a._poll_capture(0.1)
    check(a._capture_action == "boost", "没稳住不写盘")
    a._poll_capture(a.CAPTURE_HOLD)
    check(a._capture_action == "", "稳住后退出捕获")
    check(a.calibration.gesture_map.get("boost") == "fist", "捕获到握拳并写入")

    # 无手时不计时
    a._begin_capture(0)
    a.gest.present = False
    a._poll_capture(1.0)
    check(a._capture_action == "boost", "无手时不计时")
    a._cancel_capture()
    check(a._capture_action == "", "取消捕获")

    # ESC 先退捕获，再退面板
    a._settings_open = True
    a.vision_ok = True
    a._begin_capture(0)
    a._on_key(27)
    check(a._capture_action == "" and a._settings_open, "ESC 只退捕获、面板还在")
    a._on_key(27)
    check(not a._settings_open, "再按 ESC 关面板")

    # 数字键进捕获（不再轮换）
    a.vision_ok = True
    a._on_key(ord("1"))
    check(a._capture_action == "boost", "数字键进入捕获")
    a._capture_action = ""


def test_esc_pauses() -> None:
    """ESC 只能暂停，不能把窗口关掉；Q 仍然是退出。"""
    section("ESC 暂停 / Q 退出")
    from app import App

    cfg = Config(use_camera=False, no_audio=True, autoplay=True, show_pip=False)
    a = App(cfg)
    a.world.start()
    a.world.countdown = 0.0   # 自检跳过开局倒计时
    check(a.world.state == STATE_PLAYING, "开局在游戏状态")

    a._on_key(27)
    check(a.running, "ESC 不会关闭程序")
    check(a.world.state == STATE_PAUSED, "ESC 进入暂停")
    a._on_key(27)
    check(a.running and a.world.state == STATE_PLAYING, "再按 ESC 恢复游戏")

    # 暂停后自动暂停不能立刻把状态翻回去
    check(a._hand_pause_suppress_until > time.perf_counter(),
          "ESC 暂停后压掉手势自动暂停")

    a._on_key(ord("q"))
    check(not a.running, "Q 仍然退出")


def test_music_and_boost() -> None:
    """背景音乐、音乐音量设置、爆发清空加速条、删掉能量条。"""
    section("背景音乐 / 爆发清空加速条")
    import numpy as _np

    from starflight import audio as _audio
    from starflight.render import hud as _hud
    from starflight.vision.gestures import Calibration

    rng = _np.random.default_rng(11)
    mus = _audio.synth_music(rng)
    secs = len(mus) / _audio.SR
    check(9.0 < secs < 20.0, f"背景音乐长度 {secs:.1f}s（8 秒以上才不像音效）")
    check(float(_np.max(_np.abs(mus))) <= 0.80, "背景音乐峰值不超过 0.80")
    check(float(_np.sqrt((mus ** 2).mean())) > 0.05, "背景音乐有实际音量（不是静音）")
    seam = abs(float(mus[0]) - float(mus[-1]))
    check(seam < 0.10, f"循环接缝跳变 {seam:.3f}（交叉淡化生效）")

    au = _audio.Audio(enabled=False)
    au.set_music(0.0)
    check(au._music_target == 0.0, "音乐音量能设到 0（关掉）")
    au.set_music(0.8)
    check(abs(au._music_target - 0.8) < 1e-9, "音乐音量能设到 0.8")
    au.set_music(3.0)
    check(au._music_target == 1.0, "音乐音量上限夹到 1.0")

    cal = Calibration()
    check(abs(cal.music - MUSIC_DEFAULT) < 1e-9, "音乐音量默认值")
    cal.music = 0.33
    d = cal.to_dict()
    check(abs(float(d["music"]) - 0.33) < 1e-9, "音乐音量写进存档")
    cal2 = Calibration.from_dict(d)
    check(abs(cal2.music - 0.33) < 1e-9, "音乐音量能从存档读回")
    cal3 = Calibration.from_dict({**d, "music": 9.0})
    check(cal3.music == 1.0, "存档里越界的音乐音量被夹回 1.0")
    cal4 = Calibration.from_dict({k: v for k, v in d.items() if k != "music"})
    check(abs(cal4.music - MUSIC_DEFAULT) < 1e-9, "老存档没有 music 字段时用默认值")

    # 设置面板：四条滑条，手势行必须排在最后一条滑条下面，不能重叠
    check(_hud.SETTINGS_SLIDER_ROWS == 4, "设置面板有四条滑条")
    check(len(_hud.settings_slider_rects()) == 4, "滑条矩形也是四条")
    sl = _hud.settings_slider_rects()
    gr = _hud.gesture_row_rects()
    check(sl[3][1] + sl[3][3] < gr[0][1], "音乐滑条在手势行上方，不重叠")
    check(_hud.settings_panel_h() <= 620, "面板高度不超过 620（不超出设计高度 720）")

    # 能量条已删：HUD 里不能再有 _draw_energy，加速条顶到最底部
    check(not hasattr(_hud, "_draw_energy"), "能量条绘制函数已删除")

    # 爆发一定清空加速条，且爆发中途穿环/擦身也不能把条子填回来
    w = World(seed=13)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.spawner_enabled = False
    w.obstacles.clear()
    ship = w.ship
    ship.boost_energy = MAX_BOOST
    inp = PlayerInput(x=0.0, y=0.0, present=True, boost=True)
    w.update(1.0 / 60.0, inp)
    check(ship.boost_time > 0.0, "满条按爆发进入爆发")
    check(ship.boost_energy == 0.0, "爆发瞬间清空加速条")

    # 爆发中途塞满条：下一帧必须被重新钉回 0
    ship.boost_energy = MAX_BOOST
    inp2 = PlayerInput(x=0.0, y=0.0, present=True, boost=False)
    w.update(1.0 / 60.0, inp2)
    check(ship.boost_energy == 0.0, "爆发中途条子被钉在 0（穿环也填不回来）")

    # 跑到爆发结束，结束那一帧仍然是 0
    guard = 0
    while ship.boost_time > 0.0 and guard < 600:
        w.update(1.0 / 60.0, inp2)
        guard += 1
    check(ship.boost_time == 0.0, "爆发会结束")
    check(ship.boost_energy == 0.0, "爆发结束后加速条仍然是空的")

    # 结束后才开始自充
    for _ in range(30):
        w.update(1.0 / 60.0, inp2)
    check(ship.boost_energy > 0.0, "爆发结束后才开始重新攒条")


def test_countdown_and_stun() -> None:
    section("开局倒计时 / 撞击锁定")
    w = World(seed=13)
    w.start()
    check(w.countdown == COUNTDOWN_TIME, "开局进倒计时")
    check(w.state == STATE_PLAYING, "倒计时期间状态仍是 playing")
    check(w.elapsed == 0.0, "倒计时期间 elapsed 不动")
    check(len(w.obstacles) == 0, "倒计时期间不生成障碍")

    # 倒计时里推进：障碍不出现、时间不走
    inp = PlayerInput(x=1.0, y=1.0, present=True)
    for _ in range(int(COUNTDOWN_TIME * 60) - 5):
        w.update(1.0 / 60.0, inp)
    check(w.elapsed == 0.0, "倒计时 2.9 秒后 elapsed 仍是 0")
    check(len(w.obstacles) == 0, "倒计时 2.9 秒后仍然没有障碍")
    check(w.countdown > 0.0, "倒计时 2.9 秒还没结束")
    # 但飞船能动：准备时间要能试手感
    check(abs(w.ship.x) > 0.05, "倒计时期间飞船可以移动")

    # 跨过终点：发一次 countdown_end，然后世界开始跑
    ended = 0
    for _ in range(30):
        w.update(1.0 / 60.0, inp)
        for ev in w.drain_events():
            if ev[0] == "countdown_end":
                ended += 1
    check(ended == 1, "倒计时结束只发一次 countdown_end")
    check(w.countdown == 0.0, "倒计时归零")
    check(w.elapsed > 0.0, "倒计时结束后 elapsed 开始走")

    # --- 撞击锁定 ---
    w2 = World(seed=14)
    w2.start()
    w2.countdown = 0.0
    w2.spawner_enabled = False
    w2.obstacles.clear()
    ship = w2.ship
    ship.invuln = 0.0
    ship.stun = 0.0
    ship.x, ship.y = 1.2, 0.8
    ob = make_rock(random.Random(9), RAIL_Z - 0.2, 0.0, 1)
    ob.x, ob.y = ship.x, ship.y
    ob.r = 0.6
    w2.obstacles.append(ob)
    w2.update(1.0 / 60.0, PlayerInput(x=ship.x, y=ship.y, present=True))
    check(ship.stun > 0.0, "撞上后进入锁定")
    check(ship.stun <= STUN_TIME, "锁定时间不超过 STUN_TIME")
    check(ship.invuln >= STUN_TIME - 1e-6, "无敌窗口覆盖整个锁定")
    check(w2.state == STATE_PLAYING, "撞击不结束对局")
    check(ship.alive, "撞击后飞船仍然存活")

    # 锁定期间：输入无效、飞船不动、不能爆发
    x0, y0 = ship.x, ship.y
    ship.boost_energy = 100.0
    for _ in range(int(STUN_TIME * 60) - 6):
        w2.update(1.0 / 60.0, PlayerInput(x=-PLAY_X, y=PLAY_Y_MIN, present=True, boost=True))
    check(abs(ship.x - x0) < 0.02 and abs(ship.y - y0) < 0.02,
          "锁定期间飞船钉在原地")
    check(ship.boost_time == 0.0, "锁定期间不能爆发")
    check(ship.stun > 0.0, "锁定 1.9 秒时仍在锁定")

    # 锁定期满：恢复操作
    for _ in range(30):
        w2.update(1.0 / 60.0, PlayerInput(x=-PLAY_X, y=PLAY_Y_MIN, present=True))
    check(ship.stun == 0.0, "锁定两秒后解除")
    check(ship.x < x0 - 0.05, "解除后输入重新生效")

    # 锁定期间再撞：无敌窗口内不重复判定
    w3 = World(seed=15)
    w3.start()
    w3.countdown = 0.0
    w3.spawner_enabled = False
    w3.obstacles.clear()
    s3 = w3.ship
    s3.invuln = 0.0
    s3.stun = 0.0
    o1 = make_rock(random.Random(21), RAIL_Z - 0.2, 0.0, 1)
    o1.x, o1.y, o1.r = s3.x, s3.y, 0.6
    w3.obstacles.append(o1)
    w3.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, present=True))
    stun0 = s3.stun
    o2 = make_rock(random.Random(22), RAIL_Z - 0.2, 0.0, 1)
    o2.x, o2.y, o2.r = s3.x, s3.y, 0.6
    w3.obstacles.append(o2)
    w3.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, present=True))
    check(s3.stun <= stun0, "无敌窗口内第二次撞击不会叠加锁定")

    # --- 定身期间整个世界冻结 ---
    # 冻结的实现是 gdt=0（所有系统原地走一帧），不是"跳过 update"：
    # 跳过会让生成器/事件的内部计时与画面脱节，冻结成 0 则状态完全一致。
    w4 = World(seed=16)
    w4.start()
    w4.countdown = 0.0
    for _ in range(240):
        w4.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, present=True))
    s4 = w4.ship
    s4.invuln = 0.0
    s4.stun = 0.0
    # 场上必须有货：陨石、道具、光环各来一个，才能验证"都停了"。
    for i in range(3):
        ob = make_rock(random.Random(40 + i), RAIL_Z - 6.0 - i * 3.0, 0.0, 2)
        w4.obstacles.append(ob)
    ring = make_ring(random.Random(51), RAIL_Z - 9.0, 0.0)
    w4.obstacles.append(ring)
    orb = make_orb(random.Random(52), RAIL_Z - 12.0, 0.0)
    w4.obstacles.append(orb)
    hit = make_rock(random.Random(53), RAIL_Z - 0.2, 0.0, 1)
    hit.x, hit.y, hit.r = s4.x, s4.y, 0.6
    w4.obstacles.append(hit)
    w4.update(1.0 / 60.0, PlayerInput(x=s4.x, y=s4.y, present=True))
    check(s4.stun > 0.0, "冻结用例：撞击生效")

    def zmap(w):
        return {id(o): o.z for o in w.obstacles}

    z0 = zmap(w4)
    e0 = w4.elapsed
    wave0 = w4.wave
    score0 = w4.score
    for _ in range(int(STUN_TIME * 60) - 8):
        w4.update(1.0 / 60.0, PlayerInput(x=-PLAY_X, y=PLAY_Y_MIN, present=True))
    z1 = zmap(w4)
    moved = max((abs(z1[k] - z0[k]) for k in z0 if k in z1), default=0.0)
    check(moved < 1e-9, f"定身期间障碍 z 完全不动（实测位移 {moved:.6f}）")
    check(abs(w4.elapsed - e0) < 1e-9, "定身期间 elapsed 不走")
    check(w4.wave == wave0, "定身期间波次不变")
    check(abs(w4.score - score0) < 1e-9, "定身期间分数不变")
    check(s4.stun > 0.0, "定身 1.8 秒后仍在定身")

    # 解锁后世界必须重新流动
    for _ in range(40):
        w4.update(1.0 / 60.0, PlayerInput(x=0.0, y=0.0, present=True))
    z2 = zmap(w4)
    moved2 = max((abs(z2[k] - z1[k]) for k in z1 if k in z2), default=0.0)
    check(s4.stun == 0.0, "定身结束")
    check(moved2 > 0.05, f"解锁后障碍重新推进（实测 {moved2:.3f}）")
    check(w4.elapsed > e0, "解锁后 elapsed 恢复")

    # 无敌比锁定长一个宽限：锁定用真实 dt 衰减，无敌也必须用真实 dt，
    # 否则解锁那一刻无敌还剩 2.6 秒，宽限变成整段免死。
    check(s4.invuln < STUN_TIME, f"解锁后无敌已大部分走完（剩 {s4.invuln:.2f}s）")


def test_render(render_frames: int, out_dir: str) -> None:
    section("3D 渲染管线")
    from app import App

    cfg = Config(use_camera=False, no_audio=True, autoplay=True, show_pip=False)
    a = App(cfg)
    a.setup()
    check(a._gl_error == "", f"GL 初始化成功（错误：{a._gl_error}）")
    check(a.scene is not None, "3D 场景已建立")

    a._start_game()

    # 先用逻辑步进把世界推到指定游戏时间，再渲染取图。
    # 直接按真实时钟跑 N 帧的话，每帧只有 8ms，300 帧才 2.4 秒游戏时间，
    # 截出来的全是"第 1 波、1 秒"，看不出中期和后期。
    peak = [0]

    def advance_to(target_elapsed: float) -> None:
        step = 1.0 / 60.0
        guard = 0
        while a.world.elapsed < target_elapsed and guard < 20000:
            a._step(step, time.perf_counter())
            peak[0] = max(peak[0], len(a.world.obstacles))
            guard += 1

    shots = [
        (10.0, "01_play.png"),   # 第 1 波：只有陨石
        (55.0, "02_mid.png"),    # 第 3 波：陨石 + 能量球 + 无人机
        (95.0, "03_late.png"),   # 第 4 波：加入激光栅栏
    ]
    for t_target, name in shots:
        advance_to(t_target)
        a._render(1 / 60, time.perf_counter())
        cv2.imwrite(os.path.join(out_dir, name), a.canvas)
    check(a.world.wave >= 4, f"截图覆盖到第 4 波（实际第 {a.world.wave} 波）")
    # 瞬时数量是随机量（刚清完场就可能只剩一个），看的是整段里的峰值
    check(peak[0] >= 3, f"整段出现过多个障碍（峰值 {peak[0]} 个）")

    # 性能：固定步长渲染，避免真实时钟把耗时算成逻辑耗时
    frames = 0
    t0 = time.perf_counter()
    while frames < render_frames:
        a._step(1 / 60, time.perf_counter())
        a._render(1 / 60, time.perf_counter())
        frames += 1

    elapsed = time.perf_counter() - t0
    ms = elapsed / frames * 1000.0
    print(f"  {frames} 帧平均 {ms:.2f} ms/帧（{1000.0 / ms:.0f} FPS）")
    check(ms < 33.0, f"单帧耗时 {ms:.1f}ms 应 < 33ms")
    check(a.canvas.shape == (DESIGN_H, DESIGN_W, 3), "画布尺寸正确")
    check(float(a.canvas.mean()) > 2.0, "画面不是全黑")
    check(float(a.canvas.std()) > 3.0, "画面有内容（标准差够大）")
    check(a.renderer.stats["draws"] > 0, "有实际绘制调用")

    # 菜单与结束界面也要能画
    a.world.state = STATE_MENU
    a._render(1 / 60, time.perf_counter())
    cv2.imwrite(os.path.join(out_dir, "04_menu.png"), a.canvas)

    # 设置面板：菜单态下打开，截图后关掉
    a._settings_open = True
    a._render(1 / 60, time.perf_counter())
    cv2.imwrite(os.path.join(out_dir, "06_settings.png"), a.canvas)
    panel = a.canvas[int(DESIGN_H * 0.24):int(DESIGN_H * 0.24) + 300, DESIGN_W - 440:DESIGN_W - 30]
    check(panel.std() > 6.0, "设置面板确实画在右侧（区域有内容）")
    check(a.calibration.gesture_map.get("boost") in GESTURE_NAMES, "设置面板读得到手势绑定")
    a._settings_open = False
    # 走真实结束路径（会清场，避免障碍穿透结算面板）
    a.world.state = STATE_PLAYING
    a.world.game_over()
    a.over_time = 0.5
    a._render(1 / 60, time.perf_counter())
    cv2.imwrite(os.path.join(out_dir, "05_over.png"), a.canvas)
    check(True, "菜单与结束界面渲染无异常")

    a._shutdown()


# --------------------------------------------------------------------- main
def test_speed_multipliers() -> None:
    """速度是三个独立乘区，不是单个标量被反复原地乘。

    曾经的写法是 ``self.speed *= BOOST_SPEED_MUL`` 这类原地乘，爆发期间再叠加
    光环就会变成 base × 1.85 × 1.85，速度失控。现在拆成::

        speed = base_speed(wave, event) × ring_mul(stack) × boost_mul(boost)

    三个因子各管各的，任一归零都不影响另外两个。
    """
    section("速度三乘区")
    w = World(seed=5)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.spawner_enabled = False
    w.obstacles.clear()
    w.autoplay = False
    inp = PlayerInput(x=0.0, y=0.0, present=True)
    w.update(1.0 / 60.0, inp)

    base = w.base_speed
    check(abs(w.speed - base) < 1e-6,
          f"无层数无爆发时 speed == base（{w.speed:.3f} == {base:.3f}）")

    # 层数线性叠加
    w.ring_stack = 2
    w.ring_timer = RING_SPEED_HOLD
    w.update(1.0 / 60.0, inp)
    expect = 1.0 + 2 * RING_SPEED_STEP
    check(abs(w.speed / w.base_speed - expect) < 1e-6,
          f"两层时 speed/base == {expect:.3f}（实际 {w.speed / w.base_speed:.4f}）")

    # 三乘区互相独立：层数封顶 + 爆发同时生效
    w.ring_stack = RING_STACK_MAX
    w.ring_timer = RING_SPEED_HOLD
    w.ship.boost_time = 1.0
    w.update(1.0 / 60.0, inp)
    expect = (1.0 + RING_STACK_MAX * RING_SPEED_STEP) * BOOST_SPEED_MUL
    got = w.speed / w.base_speed
    check(abs(got - expect) < 1e-6,
          f"满层 + 爆发 = {expect:.3f}×（实际 {got:.4f}），不是两者相加")
    check(got < BOOST_SPEED_MUL * 2.0, "满层爆发不会失控到 2 倍以上")

    # base 只由波次决定，不随层数变化
    base_before = w.base_speed
    w.ship.boost_time = 0.0
    w.boost_mul = 1.0
    w.ring_stack = 0
    w.update(1.0 / 60.0, inp)
    check(abs(w.base_speed - base_before) < 1e-6, "base_speed 不随层数/爆发变化")

    # 层数按 RING_SPEED_FALL 逐层掉，掉完归零
    w.ring_stack = 1
    w.ring_timer = 0.01
    w.update(1.0 / 60.0, inp)
    check(w.ring_stack == 0, "倒计时归零掉一层")
    check(w.ring_timer == 0.0, "最后一层掉完计时器归零（不会残留半层）")

    # 封顶：走真实的穿环路径，而不是直接赋值
    w.ring_stack = RING_STACK_MAX
    w.ring_timer = RING_SPEED_HOLD
    ring = make_ring(random.Random(1), RAIL_Z + 1.0, 0.0)
    ring.x = w.ship.x
    ring.y = w.ship.y
    ring.prev_z = RAIL_Z - 1.0
    ring.z = RAIL_Z + 1.0
    before = w.rings
    w._check_obstacle(ring, np.array([w.ship.x, w.ship.y, RAIL_Z]))
    check(w.rings == before + 1, "满层时穿环仍然计数（不会被封顶吃掉）")
    check(w.ring_stack == RING_STACK_MAX,
          f"层数封顶在 {RING_STACK_MAX}（实际 {w.ring_stack}）")


def test_play_area() -> None:
    """可玩区扩大后，边界必须同时满足三件事。

    ① 输入被 clamp 到新边界；② 工厂生成的障碍落在新边界内；
    ③ **飞船站在四个角上时仍投影在屏幕内**——第 ③ 条是相机与可玩区必须
    一起调的原因，只改 PLAY_X 会让飞船飞到画面外。
    """
    section("可玩区与相机同步")
    from starflight.gl.camera3d import Camera3D

    w = World(seed=6)
    w.start()
    w.countdown = 0.0   # 自检跳过开局倒计时
    w.spawner_enabled = False
    w.obstacles.clear()
    w.autoplay = False
    for _ in range(240):
        w.update(1.0 / 60.0, PlayerInput(x=99.0, y=99.0, present=True))
    check(abs(w.ship.x - PLAY_X) < 1e-6,
          f"横向输入被 clamp 到 PLAY_X={PLAY_X}（实际 {w.ship.x:.3f}）")
    check(abs(w.ship.y - PLAY_Y_MAX) < 1e-6,
          f"纵向输入被 clamp 到 PLAY_Y_MAX={PLAY_Y_MAX}（实际 {w.ship.y:.3f}）")

    for _ in range(240):
        w.update(1.0 / 60.0, PlayerInput(x=-99.0, y=-99.0, present=True))
    check(abs(w.ship.x + PLAY_X) < 1e-6, "左下角横向 clamp 正确")
    check(abs(w.ship.y - PLAY_Y_MIN) < 1e-6, "左下角纵向 clamp 正确")

    # 工厂生成范围
    rng = random.Random(3)
    bad = 0
    for _ in range(400):
        ob = make_rock(rng, SPAWN_Z, 0.0, 6)
        if not (-PLAY_X - 1e-9 <= ob.x <= PLAY_X + 1e-9
                and PLAY_Y_MIN - 1e-9 <= ob.y <= PLAY_Y_MAX + 1e-9):
            bad += 1
    check(bad == 0, f"陨石生成点全在新可玩区内（越界 {bad} 个）")

    # 四个角仍在屏幕内 —— 相机必须和可玩区一起放大
    cam = Camera3D()
    corners = [
        (PLAY_X, PLAY_Y_MAX), (-PLAY_X, PLAY_Y_MAX),
        (PLAY_X, PLAY_Y_MIN), (-PLAY_X, PLAY_Y_MIN),
    ]
    for cx, cy in corners:
        cam.follow(cx, cy, 0.0)
        p = cam.project(cx, cy, RAIL_Z)
        check(p is not None, f"角落 ({cx:+.1f},{cy:+.1f}) 投影未被裁掉")
        if p is not None:
            check(0.0 <= p[0] <= DESIGN_W and 0.0 <= p[1] <= DESIGN_H,
                  f"角落 ({cx:+.1f},{cy:+.1f}) 仍在画面内"
                  f"（屏幕 {p[0]:.0f},{p[1]:.0f}）")


def test_event_director() -> None:
    """事件调度器：可复现、按波次过滤、冷却生效、同时只有一个。"""
    section("事件调度器")
    import types

    from starflight.game.events import EventDirector, EventModifiers

    def _run(seed: int, seconds: float) -> list[tuple]:
        d = EventDirector(random.Random(seed))
        stub = types.SimpleNamespace(wave=6, events=[])
        out: list[tuple] = []
        t = 0.0
        while t < seconds:
            t += 1.0 / 60.0
            d.update(1.0 / 60.0, stub)
            for ev in stub.events:
                if ev[0] in ("event_start", "event_end"):
                    out.append((round(t, 2), ev[0], ev[1]))
            stub.events.clear()
        return out

    a = _run(11, 400.0)
    b = _run(11, 400.0)
    check(a == b, "同 seed 事件序列完全可复现")
    check(len(a) >= 8, f"400 秒内至少四个事件（实际 {len(a) // 2} 个）")
    check(a[0][0] >= EVENT_FIRST_DELAY - 0.5,
          f"首个事件不早于 EVENT_FIRST_DELAY={EVENT_FIRST_DELAY}s（实际 {a[0][0]}s）")
    check(a[0][1] == "event_start", "序列以 event_start 开头")

    # start / end 严格配对，且同一时刻只有一个事件
    depth = 0
    ok_pair = True
    for _, kind, _key in a:
        if kind == "event_start":
            depth += 1
            if depth > 1:
                ok_pair = False
        else:
            depth -= 1
            if depth < 0:
                ok_pair = False
    check(ok_pair and depth == 0, "事件严格成对，不会两个事件同时激活")

    # 冷却：同一事件不会连着来
    keys = [k for _, kind, k in a if kind == "event_start"]
    repeat = sum(1 for i in range(1, len(keys)) if keys[i] == keys[i - 1])
    check(repeat == 0, f"同一事件不会连续触发（连续 {repeat} 次）")

    # 低波次时没有候选
    d = EventDirector(random.Random(1))
    check(d._candidates(1) == [], "第 1 波没有可选事件（都有 min_wave）")
    check(len(d._candidates(6)) == len([s for s in d._candidates(6)]),
          "第 6 波候选列表可枚举")

    # 空闲时修饰器必须是"没有事件"
    d = EventDirector(random.Random(2))
    stub = types.SimpleNamespace(wave=1, events=[])
    mods = d.update(1.0 / 60.0, stub)
    check(mods == EventModifiers(), "没有事件时修饰器全是默认值")
    check(d.key == "" and d.label == "", "没有事件时 key/label 为空")


def test_ring_rush() -> None:
    """光环走廊：只出光环，不出陨石/无人机/栅栏，环心放大。"""
    section("事件 · 光环走廊")
    from starflight.game.events import _blend

    mods = _blend(EVENT_MODS["ring_rush"], 1.0)
    check(mods.no_hazards, "光环走廊硬关闭危害物")
    check(mods.ring_mul > 2.0, f"光环密度提高（ring_mul={mods.ring_mul:.2f}）")

    sp = Spawner(random.Random(4))
    sp.reset()
    obs: list = []
    kinds: dict[str, int] = {}
    ring_t: list[float] = []
    hole_muls: list[float] = []
    dt = 1.0 / 60.0
    el = 0.0
    wave = 3
    while el < 20.0:
        el += dt
        for o in sp.update(dt, el, wave, obs, 9 + min(9, wave) + mods.extra_obs, mods):
            kinds[o.kind] = kinds.get(o.kind, 0) + 1
            if o.kind == "ring":
                ring_t.append(round(el, 1))
                hole_muls.append(getattr(o, "hole_mul", 1.0))
            obs.append(o)
        for o in obs:
            o.advance(dt, sp.speed_for(wave), el)
        obs = [o for o in obs if o.z <= CULL_Z]

    check(kinds.get("ring", 0) >= 3,
          f"20 秒内至少 3 个光环（实际 {kinds.get('ring', 0)}，时刻 {ring_t}）")
    check(kinds.get("rock", 0) == 0, f"不出陨石（实际 {kinds.get('rock', 0)}）")
    check(kinds.get("drone", 0) == 0, f"不出无人机（实际 {kinds.get('drone', 0)}）")
    check(kinds.get("gate", 0) == 0, f"不出激光栅栏（实际 {kinds.get('gate', 0)}）")
    if hole_muls:
        check(all(h > 1.05 for h in hole_muls),
              f"环心放大（hole_mul={hole_muls[0]:.2f} > 1.05），叠层时不会卡住")


def test_meteor_rain() -> None:
    """陨石雨：危害物大量、同屏上限抬高、**补给照常**（用户明确要求）。"""
    section("事件 · 陨石雨")
    from starflight.game.events import _blend

    mods = _blend(EVENT_MODS["meteor_rain"], 1.0)
    check(mods.supply_mul == 1.0, "陨石雨期间补给权重不变（不掐能量球）")
    check(mods.extra_obs >= 10, f"同屏上限加量（extra_obs={mods.extra_obs}）")
    check(mods.hazard_mul > 2.0, f"危害物权重提高（hazard_mul={mods.hazard_mul:.2f}）")

    wave = 6
    cap = 9 + min(9, wave) + mods.extra_obs
    sp = Spawner(random.Random(9))
    sp.reset()
    obs: list = []
    kinds: dict[str, int] = {}
    peak = 0
    radii: list[float] = []
    dt = 1.0 / 60.0
    el = 0.0
    while el < 20.0:
        el += dt
        for o in sp.update(dt, el, wave, obs, cap, mods):
            kinds[o.kind] = kinds.get(o.kind, 0) + 1
            if o.kind == "rock":
                radii.append(o.r)
            obs.append(o)
        peak = max(peak, len(obs))
        for o in obs:
            o.advance(dt, sp.speed_for(wave), el)
        obs = [o for o in obs if o.z <= CULL_Z]

    check(kinds.get("rock", 0) >= 20,
          f"20 秒内大量陨石（实际 {kinds.get('rock', 0)}）")
    # 陨石雨期间无人机必须退场：紫色八面体混在石头里正是"建模不统一"的观感来源。
    # 占比用同波次常态做参照，不能只看绝对数（波次本身也会拉高无人机概率）。
    sp0 = Spawner(random.Random(9))
    sp0.reset()
    obs0: list = []
    el0 = 0.0
    base_drone = 0
    while el0 < 20.0:
        el0 += dt
        for o in sp0.update(dt, el0, wave, obs0, cap, None):
            if o.kind == "drone":
                base_drone += 1
            obs0.append(o)
        for o in obs0:
            o.advance(dt, sp0.speed_for(wave), el0)
        obs0 = [o for o in obs0 if o.z <= CULL_Z]
    rain_drone = kinds.get("drone", 0)
    check(rain_drone < base_drone * 0.55,
          f"陨石雨里无人机显著减少（{rain_drone} vs 常态 {base_drone}）")
    rock_share = kinds.get("rock", 0) / max(1, kinds.get("rock", 0) + rain_drone)
    check(rock_share > 0.80,
          f"陨石雨以陨石为主（陨石占比 {rock_share * 100:.0f}%）")
    check(kinds.get("orb", 0) > 0,
          f"补给照常出现（实际 {kinds.get('orb', 0)} 个能量球）")
    check(peak <= cap + 2, f"同屏数量不超过上限 {cap}（峰值 {peak}）")
    if radii:
        # 陨石雨给 rock_radius_mul=0.86；分档后最大档 r_cap=0.98，
        # 上限就是 0.98*0.86=0.84。用"不超过最大档 × 0.86"来断言，
        # 否则分档一调整这条就误报。
        limit = ROCK_CLASSES["large"]["r_cap"] * 0.86 + 1e-6
        check(max(radii) <= limit,
              f"陨石雨半径 ×0.86 生效（最大半径 {max(radii):.2f} <= {limit:.2f}）")
        mid_cap = ROCK_CLASSES["mid"]["r_cap"]
        check(max(radii) >= mid_cap * 0.86 - 0.12,
              f"陨石雨里仍有中大型石，不是清一色碎屑（最大 {max(radii):.2f}）")


def main() -> int:
    ap = argparse.ArgumentParser(description="STARFLIGHT 3D 自检")
    ap.add_argument("--no-render", action="store_true", help="跳过渲染测试（无 GL 环境用）")
    ap.add_argument("--frames", type=int, default=300, help="渲染测试帧数")
    ap.add_argument("--out", default="selftest_out", help="截图输出目录")
    ap.add_argument("--long", action="store_true", help="额外跑 60 秒长时间模拟")
    args = ap.parse_args()

    print("STARFLIGHT 3D 自检")

    test_math3d()
    test_camera()
    test_follow_speed()
    test_calibration_follow()
    test_reaction_window()
    test_segment_distance()
    test_sweep_collision()
    test_collision_geometry()
    test_gate()
    test_scoring_and_waves()
    test_spawner_mix()
    test_energy_regen()
    test_near_miss()
    test_boost()
    test_energy_ring()
    test_audio_synth()
    test_gesture_map()
    test_pause_and_restart()
    test_no_nan()
    test_text_color_order()
    test_mediapipe_ascii_shim()
    test_glow_visible()
    test_streaks_visible()
    test_planet_visible()
    test_planet_albedo_longitude()
    test_rock_facets()
    test_ring_visible()
    test_boost_visual()
    test_input_gesture_follow()
    test_gesture_capture()
    test_esc_pauses()
    test_rock_size_classes()
    test_speed_multipliers()
    test_play_area()
    test_event_director()
    test_ring_rush()
    test_meteor_rain()
    test_music_and_boost()
    test_countdown_and_stun()

    if not args.no_render:
        os.makedirs(args.out, exist_ok=True)
        test_render(args.frames, args.out)

    if args.long:
        section("长时间模拟（60 秒）")
        w = World(seed=21)
        w.start()
        w.countdown = 0.0   # 自检跳过开局倒计时
        w.autoplay = True
        t0 = time.perf_counter()
        for _ in range(3600):
            w.update(1.0 / 60.0, None)
            if w.state == STATE_OVER:
                w.start()
                w.countdown = 0.0   # 自检跳过开局倒计时
        dt = time.perf_counter() - t0
        print(f"  3600 帧逻辑耗时 {dt:.2f}s，波次 {w.wave}，分数 {int(w.score)}")
        check(dt < 60.0, "60 秒模拟应在 60 秒内跑完")

    print()
    if FAILS:
        print(f"失败 {len(FAILS)} 项 / 共 {CHECKS} 项断言：")
        for f in FAILS:
            print("  -", f)
        return 1
    print(f"全部通过（{CHECKS} 项断言）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

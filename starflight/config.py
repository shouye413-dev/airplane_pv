"""全局配置、调色板与 3D 世界尺度常量。

渲染分两层：
* **3D 层** 由 OpenGL（moderngl）离屏渲染，真透视相机 + 深度缓冲 + 光照；
* **2D 层** 由 OpenCV 把 HUD / 中文文字 / 摄像头画中画叠上去。

世界坐标约定（右手系）：飞船朝 **+Z** 飞行，相机在飞船后方的 -Z 处看向 +Z，
所以障碍物 z 从 SPAWN_Z 递减到 0 就是"飞过来"。x 向右，y 向上。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

# ---------------------------------------------------------------- 路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_PATH = os.path.join(PROJECT_ROOT, "save.json")
CALIBRATION_PATH = os.path.join(PROJECT_ROOT, "calibration.json")
MP_SHIM_DIR = os.path.join(PROJECT_ROOT, ".mp_shim")

# ---------------------------------------------------------------- 画布
DESIGN_W = 1280
DESIGN_H = 720

# ---------------------------------------------------------------- 3D 相机
# 追尾视角：相机在飞船后上方，略微俯视，跟随飞船做部分位移（产生视差）。
CAM_BACK = 6.10          # 相机在飞船后方的距离
CAM_HEIGHT = 0.95        # 相机离飞船平面的高度
CAM_LOOK_AHEAD = 9.0     # 视线目标的前方距离
CAM_LOOK_Y = 0.34        # 视线目标的高度
# 可玩区放大到 ±4.30 / -1.85~2.85 之后，跟随比例必须一起抬：
# 0.24/0.16 时飞船飞到四角会**被屏幕切掉半个机身**（实测左上角溢出 51px）。
# 0.48/0.44 把整机留在画内（最窄余量 40px），横向仍能移动 682px；
# 视角保持 56°——再宽下去 46 速度的障碍反应窗口会跌破 0.85s。
CAM_FOLLOW_X = 0.48      # 相机跟随飞船横向位移的比例（1=完全跟随，0=固定）
CAM_FOLLOW_Y = 0.44      # 纵向同理：纵向可玩区比原来宽 1.65 倍，跟随不够就切船
FOVY = math.radians(56.0)

# 像素焦距（由 FOVY 反推），用于 3D→屏幕 的 HUD 锚定
FOCAL = (DESIGN_H * 0.5) / math.tan(FOVY * 0.5)

# ---------------------------------------------------------------- 世界尺度
# 右手系：+X 右、+Y 上、飞船朝 -Z 飞（标准 OpenGL 相机方向）。
# 障碍物在 z = SPAWN_Z（远处负数）生成，z 递增飞向飞船所在的 z = RAIL_Z，
# 越过相机后到 CULL_Z 剔除。
RAIL_Z = 0.0             # 飞船所在的"轨道"平面
SPAWN_Z = -46.0          # 障碍生成处（世界 z）
CULL_Z = 1.8             # 越过飞船后剔除（相机在 +Z 5.35 处，太晚剔除会
                         # 让障碍在贴近相机时被投影成铺满屏幕的巨物）
PLAY_X = 4.30            # 飞船横向活动半径（世界单位）
PLAY_Y_MIN = -1.85
PLAY_Y_MAX = 2.85
SHIP_R3 = 0.175          # 飞船碰撞半径（世界单位）
NEAR_MISS_R3 = 0.42      # 擦身判定的额外半径
GATE_HOLE_R = 1.42       # 闸门洞口半径
GATE_TUBE_R = 0.20       # 闸门环的管半径


# ---------------------------------------------------------------- 跟随速度
# 玩家可调的"跟随速度"是一个 0..1 的档位，映射成飞船弹簧刚度。
# 刚度越大，飞船越贴手；越小，越像有惯性的大船（会拖出弧线）。
FOLLOW_DEFAULT = 0.55    # 默认档位（介于"跟得上"和"有重量"之间）
FOLLOW_MIN = 20.0        # 档位 0 → 刚度（明显拖尾）
FOLLOW_MAX = 260.0       # 档位 1 → 刚度（几乎硬跟手）
FOLLOW_STEP = 0.05       # 每次按键调节的步长

# 手势滤波器的两个手感参数，和跟随速度一起做成可调项。
# OneEuro 的 min_cutoff 控制"静止时抖不抖"，beta 控制"动起来跟不跟手"：
# min_cutoff 越小越平滑但延迟越大；beta 越大快速移动时越贴手，过大就会抖。
SMOOTH_MIN = 0.30        # 平滑档位 0 → min_cutoff
SMOOTH_MAX = 4.00        # 平滑档位 1 → min_cutoff
SMOOTH_STEP = 0.10       # 每次调节的 min_cutoff 步长
RESPONSE_MAX = 0.30      # 响应档位 1 → beta
RESPONSE_STEP = 0.010    # 每次调节的 beta 步长
MUSIC_STEP = 0.05        # 音乐音量滑条一次按的步长
MUSIC_DEFAULT = 0.55     # 背景音乐默认音量


def follow_to_stiffness(follow: float) -> float:
    """档位(0..1) → 弹簧刚度。

    用几何插值而不是线性：低档位区间的刚度变化必须更细腻，否则从
    "拖尾"直接跳到"很硬"，玩家调不出中间手感。
    """
    v = 0.0 if follow < 0.0 else (1.0 if follow > 1.0 else float(follow))
    # 0 → FOLLOW_MIN，1 → FOLLOW_MAX，指数 2 让低档位更细腻
    return FOLLOW_MIN + (FOLLOW_MAX - FOLLOW_MIN) * (v * v)


def follow_label(follow: float) -> str:
    """档位 → 中文标签（设置界面显示用）。"""
    v = 0.0 if follow < 0.0 else (1.0 if follow > 1.0 else float(follow))
    if v < 0.15:
        return "很慢"
    if v < 0.35:
        return "偏慢"
    if v < 0.62:
        return "适中"
    if v < 0.85:
        return "偏快"
    return "很快"


# ---------------------------------------------------------------- 调色板（BGR）
PALETTE = {
    "space": (14, 6, 5),            # 近黑深蓝
    "space_hi": (34, 14, 18),       # 背景亮部
    "nebula_a": (120, 40, 92),      # 品红
    "nebula_b": (110, 92, 34),      # 青蓝
    "nebula_c": (60, 30, 150),      # 紫
    "cyan": (255, 240, 80),         # 主色：青
    "cyan_dim": (150, 140, 45),
    "magenta": (170, 60, 255),      # 品红
    "amber": (60, 190, 255),        # 琥珀（警告/能量）
    "green": (120, 255, 150),       # 安全/缺口
    "blue": (255, 78, 26),          # 能量光环：纯蓝（BGR，蓝通道拉满）
    "blue_hi": (255, 132, 58),      # 光环亮边
    "red": (70, 70, 255),           # 危险
    "red_deep": (30, 30, 150),
    "white": (245, 245, 245),
    "grey": (150, 150, 150),
    "rock": (120, 120, 128),        # 陨石基色
    "rock_dark": (70, 70, 78),
}

# ---------------------------------------------------------------- 玩法数值
# 船体耐久删掉了：撞陨石不再扣血、也不再结束对局，代价改成"原地锁死两秒"。
# 无血量的理由——三条命让玩家把陨石当消耗品，撞两下继续飞；锁两秒是真疼，
# 因为它把位置和时间一起拿走了，而且每一次都疼。
COUNTDOWN_TIME = 3.0          # 开局倒计时（秒）
STUN_TIME = 2.0               # 撞击后原地锁定时间（秒），期间不可操作
# 无敌必须比锁定长一点：两者等长时，解除锁定的那一帧无敌同时归零，
# 如果飞船正贴着一颗陨石，下一帧立刻又被锁死——连撞成连续锁死。
HIT_GRACE = 0.6               # 解锁之后额外的无敌宽限（秒）
INVULN_TIME = STUN_TIME + HIT_GRACE
MAX_ENERGY = 100.0
ENERGY_REGEN = 6.0            # 每秒自回
NEAR_MISS_BONUS = 50
NEAR_MISS_RANGE = 46.0        # （2D 遗留）擦身判定的屏幕像素
COMBO_TIMEOUT = 4.0
WAVE_TIME = 25.0              # 每波时长（秒）

# ---------------------------------------------------------------- 加速能量
# 与"能量"（护盾/激光共用）完全独立的一条资源：只用来做爆发加速。
# 分开放的理由：护盾和激光已经抢同一条能量条，再把加速塞进去，玩家每次
# 想爆发都得先关盾、停火攒条，操作会变成"不敢用能力"的负反馈。
MAX_BOOST = 100.0             # 加速能量上限
BOOST_REGEN = 9.0             # 每秒自充（约 11 秒从空到满）
BOOST_RING_GAIN = 45.0        # 蓝色能量光环一次补的量
BOOST_NEAR_MISS_GAIN = 6.0    # 擦身奖励的加速能量
BOOST_KILL_GAIN = 8.0         # 击毁无人机的加速能量
BOOST_DURATION = 2.2          # 一次爆发的持续时间（秒）
BOOST_SPEED_MUL = 1.85        # 爆发期间障碍迎面速度倍率
BOOST_SCORE_MUL = 1.5         # 爆发期间的得分倍率（额外乘在连击倍率上）
BOOST_COST = MAX_BOOST        # 触发一次爆发消耗的能量（满条才能放）

# ---------------------------------------------------------------- 能量光环
# 蓝色光环是"穿过加分"的通道，不是障碍：撞不到、不用绕，飞过去就有收益。
RING_HOLE_R = 0.92            # 光环内半径（可穿过的洞）
RING_TUBE_R = 0.075           # 光环管半径
RING_ENERGY_FRAC = 0.20       # 穿过一次恢复的"能量"比例（需求：20%）
RING_INTERVAL = (14.0, 22.0)  # 出现间隔（秒），"少量出现"

# ---------------------------------------------------------------- 光环叠速
# 穿环除了点火，还会叠一层"基准速增益"。层数独立于爆发乘区，两者相乘——
# 如果把它们塞进同一个 self.speed 原地乘，事件期间会变成 base×1.85×1.85。
RING_SPEED_STEP = 0.18        # 每层 +18% 基准速
RING_STACK_MAX = 4            # 封顶 4 层 → 1.72×
RING_SPEED_HOLD = 3.0         # 穿环后层数保持（秒）
RING_SPEED_FALL = 0.9         # 超时后每 0.9 秒掉一层

# ---------------------------------------------------------------- 游戏事件
# 事件不生成东西，只改修饰器：生成器、世界、渲染层各读同一个 EventModifiers。
EVENT_FIRST_DELAY = 32.0      # 开局多久后可能来第一个事件（秒）
EVENT_GAP = (18.0, 30.0)      # 两个事件之间的空窗（秒）
EVENT_FADE = 0.6              # 事件强度淡入/淡出（秒）

EVENT_SPECS = (
    # key, 中文名, 时长, 权重, 最短波次, 冷却
    ("ring_rush", "光环走廊", 14.0, 3.0, 2, 26.0),
    ("meteor_rain", "陨石雨", 16.0, 3.0, 3, 30.0),
    ("ion_storm", "离子风暴", 12.0, 2.0, 4, 34.0),
    ("dark_zone", "暗区", 13.0, 2.0, 5, 36.0),
    ("overdrive", "超载", 10.0, 2.0, 5, 40.0),
    ("salvage_run", "补给潮", 12.0, 2.0, 2, 28.0),
)

EVENT_LABEL = {spec[0]: spec[1] for spec in EVENT_SPECS}

# 每个事件的修饰器目标值：事件激活时的"满强度"取值，淡入淡出在它与默认值之间插值。
EVENT_MODS = {
    "ring_rush": dict(
        hazard_mul=0.0, no_hazards=True, ring_mul=2.6, supply_mul=0.35
    ),
    "meteor_rain": dict(
        hazard_mul=2.8, spawn_mul=1.9, extra_obs=10,
        supply_mul=1.0, score_mul=1.25,
        rock_radius_mul=0.86, drift_mul=0.6,
    ),
    "ion_storm": dict(
        drift_mul=1.8, drift_freq_mul=1.35, speed_mul=1.08,
        score_mul=1.2, supply_mul=0.7,
    ),
    "dark_zone": dict(
        light_mul=0.35, score_mul=1.35, supply_mul=1.15,
    ),
    "overdrive": dict(
        speed_mul=1.30, score_mul=1.6, spawn_mul=1.35, ring_step_mul=2.0,
    ),
    "salvage_run": dict(
        supply_mul=3.0, hazard_mul=0.55, score_mul=0.85,
    ),
}

# HUD 横幅配色（BGR），与事件主题对应
EVENT_COLOR = {
    "ring_rush": (255, 150, 40),
    "meteor_rain": (70, 70, 255),
    "ion_storm": (255, 220, 120),
    "dark_zone": (200, 90, 220),
    "overdrive": (60, 170, 255),
    "salvage_run": (120, 255, 150),
}

# ---------------------------------------------------------------- 手势动作
# 只有一个游戏动作（爆发），可绑到三种手势里的任意一个。
# 另外两个手势留空——绑定表必须保持三条互不重复，切换时才不会撞车。
GESTURE_ACTIONS = ("boost",)
GESTURE_ACTION_LABEL = {"boost": "爆发"}
GESTURE_NAMES = ("fist", "pinch", "open_palm")
GESTURE_NAME_LABEL = {"fist": "握拳", "pinch": "捏合", "open_palm": "张掌"}
DEFAULT_GESTURE_MAP = {"boost": "open_palm"}


@dataclass
class Config:
    """运行期配置（由 main.py 解析命令行生成）。"""

    width: int = DESIGN_W
    height: int = DESIGN_H
    fullscreen: bool = False
    fps: int = 60
    camera_index: int = 0
    use_camera: bool = True
    mirror: bool = True
    show_pip: bool = True
    debug: bool = False
    record: str | None = None
    seed: int | None = None
    autoplay: bool = False
    force_calibrate: bool = False
    no_audio: bool = False
    msaa: int = 4
    follow: float = FOLLOW_DEFAULT
    # True 表示命令行显式给了 --follow，此时存档里的值不能覆盖它
    follow_override: bool = False

    @property
    def title(self) -> str:
        return "星际穿越 STARFLIGHT 3D"

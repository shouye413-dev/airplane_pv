"""3D 场景装配：把游戏实体翻译成 GPU 绘制调用。

这里只负责"画"，不碰规则。所有位置来自 ``world``，相机来自 ``Camera3D``。
零素材：陨石、无人机、飞船、闸门、激光弹全部是程序化网格（见 ``mesh.py``）。
"""

from __future__ import annotations

import math
import random

import moderngl
import numpy as np

from ..config import (
    BOOST_DURATION,
    CULL_Z,
    GATE_HOLE_R,
    GATE_TUBE_R,
    PALETTE,
    PLAY_X,
    PLAY_Y_MAX,
    PLAY_Y_MIN,
    RAIL_Z,
    RING_HOLE_R,
    RING_TUBE_R,
    SPAWN_Z,
)
from ..mathx import clamp01
from . import math3d
from .camera3d import Camera3D
from .planetbake import BAKE_H, BAKE_W, bake_albedo
from .mesh import (
    SHIP_NOZZLES,
    SHIP_TIPS,
    MeshData,
    deformed_rock,
    icosphere,
    octahedron,
    ring_band,
    ring_debris,
    ship_parts,
    torus,
)
from .renderer import Mesh3D, Renderer3D, bgr_to_rgb01

# 飞船绘制缩放。网格局部尺寸约 1.26 单位宽、1.40 单位长，乘 1.30 后
# 在游戏相机（CAM_BACK=5.35）下约占屏幕 248×95 像素——再大就会挡住前方
# 障碍，再小则机翼、垂尾、双喷口这些结构在 720p 下糊成一团。
SHIP_SCALE = 1.30


def _rgb(name: str) -> tuple[float, float, float]:
    return bgr_to_rgb01(PALETTE[name])


# ---------------------------------------------------------------- 3D 粒子
class Particles3D:
    """世界空间的粒子：撞击碎屑、引擎尾焰、护盾火花。

    用点精灵绘制（加法混合），每个粒子只是一个位置 + 速度 + 寿命。
    """

    __slots__ = ("pos", "vel", "life", "max_life", "size", "color", "drag", "count", "cap")

    def __init__(self, cap: int = 900) -> None:
        self.cap = cap
        self.count = 0
        self.pos = np.zeros((cap, 3), dtype=np.float32)
        self.vel = np.zeros((cap, 3), dtype=np.float32)
        self.life = np.zeros(cap, dtype=np.float32)
        self.max_life = np.ones(cap, dtype=np.float32)
        self.size = np.zeros(cap, dtype=np.float32)
        self.color = np.zeros((cap, 3), dtype=np.float32)
        self.drag = np.zeros(cap, dtype=np.float32)

    def clear(self) -> None:
        self.count = 0

    def _add(self, p, v, life, size, color, drag) -> None:
        if self.count >= self.cap:
            # 满了就覆盖最老的（索引 0 视为最老，靠 _compact 保持顺序）
            i = 0
        else:
            i = self.count
            self.count += 1
        self.pos[i] = p
        self.vel[i] = v
        self.life[i] = life
        self.max_life[i] = life
        self.size[i] = size
        self.color[i] = color
        self.drag[i] = drag

    def burst(self, p, n: int = 18, speed: float = 3.2, color=None, life: float = 0.6,
              size: float = 0.10, drag: float = 2.2) -> None:
        col = np.asarray(color if color is not None else _rgb("amber"), dtype=np.float32)
        rng = random.Random()
        for _ in range(n):
            d = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)],
                         dtype=np.float32)
            nrm = float(np.linalg.norm(d))
            d = d / nrm if nrm > 1e-6 else np.array([0, 1, 0], dtype=np.float32)
            self._add(np.asarray(p, dtype=np.float32),
                      d * speed * rng.uniform(0.35, 1.0),
                      life * rng.uniform(0.6, 1.3), size * rng.uniform(0.6, 1.5),
                      col, drag)

    def trail(self, p, v, color=None, size: float = 0.07, life: float = 0.22) -> None:
        col = np.asarray(color if color is not None else _rgb("cyan"), dtype=np.float32)
        self._add(np.asarray(p, dtype=np.float32), np.asarray(v, dtype=np.float32),
                  life, size, col, 1.4)

    def update(self, dt: float, drift: float = 0.0) -> None:
        if self.count == 0:
            return
        n = self.count
        self.life[:n] -= dt
        self.vel[:n] += np.array([0.0, 0.0, drift * dt], dtype=np.float32)
        damp = np.clip(1.0 - self.drag[:n] * dt, 0.0, 1.0)[:, None]
        self.vel[:n] *= damp
        self.pos[:n] += self.vel[:n] * dt
        alive = self.life[:n] > 0.0
        if alive.all():
            return
        idx = np.nonzero(alive)[0]
        m = idx.size
        for arr in (self.pos, self.vel, self.life, self.max_life, self.size,
                    self.color, self.drag):
            arr[:m] = arr[idx]
        self.count = m

    def draw(self, r: Renderer3D, view_proj: np.ndarray, dim: float = 1.0) -> None:
        if self.count == 0:
            return
        n = self.count
        t = np.clip(self.life[:n] / np.maximum(self.max_life[:n], 1e-4), 0.0, 1.0)
        # 按颜色分组绘制（同色才能一次 draw_points）
        cols = self.color[:n]
        uniq, inv = np.unique(np.round(cols, 2), axis=0, return_inverse=True)
        for gi, col in enumerate(uniq):
            sel = np.nonzero(inv == gi)[0]
            if sel.size == 0:
                continue
            sizes = self.size[sel] * (0.35 + 0.65 * t[sel])
            alpha = float(np.clip(t[sel].mean() * 1.4, 0.05, 1.0))
            r.draw_points(self.pos[sel], sizes, view_proj,
                          tuple(float(c) for c in col), alpha * dim,
                          soft=1.6, point_scale=320.0)


# ---------------------------------------------------------------- 星空
class Starfield3D:
    """真正的三维星场：星星有世界坐标，飞过去时自然产生透视视差。"""

    def __init__(self, count: int = 900, seed: int = 7) -> None:
        rng = random.Random(seed)
        self.count = count
        self.pos = np.zeros((count, 3), dtype=np.float32)
        self.size = np.zeros(count, dtype=np.float32)
        self.depth = np.zeros(count, dtype=np.float32)
        for i in range(count):
            self._respawn(i, rng, initial=True)
        self._rng = rng

    def _respawn(self, i: int, rng: random.Random, initial: bool = False) -> None:
        # 极坐标撒点，保证靠近视野中轴的密度更高
        ang = rng.uniform(0, math.tau)
        rad = math.sqrt(rng.random())
        spread_x = 26.0
        spread_y = 17.0
        self.pos[i, 0] = math.cos(ang) * rad * spread_x
        self.pos[i, 1] = math.sin(ang) * rad * spread_y
        self.pos[i, 2] = rng.uniform(SPAWN_Z - 70.0, RAIL_Z - 2.0) if not initial else \
            rng.uniform(SPAWN_Z - 70.0, RAIL_Z - 2.0)
        self.size[i] = rng.uniform(0.10, 0.42)
        self.depth[i] = rng.uniform(0.4, 1.0)

    def update(self, dt: float, speed: float) -> None:
        self.pos[:, 2] += speed * dt
        over = self.pos[:, 2] > RAIL_Z + 4.0
        if over.any():
            for i in np.nonzero(over)[0]:
                self._respawn(int(i), self._rng)

    def draw(self, r: Renderer3D, view_proj: np.ndarray, dim: float = 1.0) -> None:
        # 近处更亮更大
        r.draw_points(self.pos, self.size, view_proj, (1.0, 0.97, 0.92), 0.9 * dim,
                      soft=1.0, point_scale=320.0)


class SpeedLines3D:
    """拖拽气流：从翼尖、喷口、垂尾拖出来的短促流线。

    不用粒子——粒子是爆发式的点，读起来像碎屑。速度感来自**连续的长条**：
    每条气流钉在船体的某个锚点上，朝船后（+Z，也就是相机方向）拖出一小段
    流线，头亮尾暗，航速越高拉得越长。

    长度必须压在 0.15~0.45 世界单位。相机就在船后 5.35 处，流线一旦拉到
    1 单位以上，投影出来就是贯穿半个屏幕的长线，整屏读成"曲速跳跃"而不是
    贴着船身的气流。短促的断续线才像空气被船体撕开。

    气流中心对船做滞后跟随（``k = dt*6``）：船急转时气流被甩在外侧，
    这个滞后就是"拖拽"的由来——完全同步的话气流会像焊在船上的贴纸。
    """

    COUNT = 64

    def __init__(self, seed: int = 17) -> None:
        rng = random.Random(seed)
        n = self.COUNT
        self.n = n
        self.ox = np.zeros(n, dtype=np.float32)
        self.oy = np.zeros(n, dtype=np.float32)
        self.z = np.zeros(n, dtype=np.float32)
        self.base_len = np.zeros(n, dtype=np.float32)
        self.bright = np.zeros(n, dtype=np.float32)

        # 锚点：翼尖、喷口、垂尾顶端——真实会拉出涡流的位置。
        # 全部乘 SHIP_SCALE 换成世界单位。
        anchors: list[tuple[float, float]] = []
        for tx, ty, _tz in SHIP_TIPS:
            anchors.append((tx * SHIP_SCALE, ty * SHIP_SCALE))
        for nx, ny, _nz in SHIP_NOZZLES:
            anchors.append((nx * SHIP_SCALE, ny * SHIP_SCALE))
        # 垂尾顶端（_FIN_SPAN 最外站位：y=0.232, xo=0.198）
        for sign in (-1.0, 1.0):
            anchors.append((sign * 0.198 * SHIP_SCALE, 0.232 * SHIP_SCALE))

        for i in range(n):
            if i < len(anchors) * 3:
                ax, ay = anchors[i % len(anchors)]
                self.ox[i] = ax + rng.uniform(-0.07, 0.07)
                self.oy[i] = ay + rng.uniform(-0.06, 0.06)
                self.bright[i] = rng.uniform(0.80, 1.00)
            else:
                ang = rng.uniform(0.0, math.tau)
                # 半径贴着船体：撒到 ±1.0 单位外就变成全屏"曲速线"，
                # 读不出是被船拖出来的气流
                rad = rng.uniform(0.30, 0.78)
                self.ox[i] = math.cos(ang) * rad
                # y 方向压扁：可玩区是宽屏的，圆形环带在 16:9 下会显得两头空
                self.oy[i] = math.sin(ang) * rad * 0.55
                self.bright[i] = rng.uniform(0.18, 0.42)
            # 头部从船身略前一点开始，往相机方向拖
            self.z[i] = rng.uniform(-1.10, 0.35)
            self.base_len[i] = rng.uniform(0.18, 0.50)

        self._rng = rng
        self.cx = 0.0
        self.cy = 0.0

    def reset(self) -> None:
        for i in range(self.n):
            self.z[i] = self._rng.uniform(-1.10, 0.35)

    def update(self, ship, speed: float, dt: float) -> None:
        k = min(1.0, dt * 6.0)
        self.cx += (ship.x - self.cx) * k
        self.cy += (ship.y - self.cy) * k

        # 流线沿 +Z 流走（与迎面而来的星点同向，都是"世界向后掠"）
        self.z += speed * dt
        over = self.z > 1.30
        if over.any():
            for i in np.nonzero(over)[0]:
                self.z[i] = self._rng.uniform(-1.15, -0.75)

    # 爆发加速时气流的上限必须放开：常速封顶 0.58 是为了不让线条读成
    # 曲速跳跃，但爆发正是要这个效果。分两档——常速封顶 0.58，爆发时
    # 放宽到 BOOST_CAP，并把整体亮度提上去。
    BOOST_CAP = 1.35
    BOOST_ALPHA = 0.78

    def draw(self, r: Renderer3D, view_proj: np.ndarray, ship, speed: float,
             boost: float = 0.0) -> None:
        if self.n == 0:
            return
        # 机身侧倾时气流跟着侧滑：只做竖向剪切，整体旋转会让远处的
        # 气流被甩出画面
        shear = ship.bank * 0.22
        hx = self.cx + self.ox
        hy = self.cy + self.oy + self.ox * shear

        b = min(1.0, max(0.0, float(boost)))
        # 航速越高拉得越长，但硬性封顶：超过 0.5 单位就读成曲速线
        stretch = 1.0 + min(1.0, max(0.0, speed) / 46.0) * 1.00
        # 爆发时长度上限从 0.58 线性放开到 BOOST_CAP，同时再乘一点拉伸
        cap = 0.58 + (self.BOOST_CAP - 0.58) * b
        stretch += b * 0.85
        length = np.minimum(self.base_len * stretch, cap)

        z_head = self.z
        z_tail = z_head + length

        # 尾端向外扩散一点，让流线呈喇叭形而不是平行板
        spread = 0.10
        tx = self.cx + self.ox * (1.0 + spread)
        ty = self.cy + self.oy * (1.0 + spread) + self.ox * shear * 0.8

        seg = np.empty((self.n, 2, 3), dtype="f4")
        seg[:, 0, 0] = hx
        seg[:, 0, 1] = hy
        seg[:, 0, 2] = z_head
        seg[:, 1, 0] = tx
        seg[:, 1, 1] = ty
        seg[:, 1, 2] = z_tail

        # 淡出：刚生成的（z 靠前）最亮，流到相机附近淡掉
        life = np.clip((1.30 - z_head) / 1.60, 0.0, 1.0)
        # 越靠近相机越暗：否则贴脸的几条会糊满半个屏幕
        life *= np.clip((1.30 - z_head) / 0.90, 0.0, 1.0)
        speed_gain = min(1.0, max(0.0, speed) / 26.0)
        a = self.bright * life * speed_gain * (0.46 + (self.BOOST_ALPHA - 0.46) * b)

        alphas = np.empty((self.n, 2), dtype="f4")
        alphas[:, 0] = a
        alphas[:, 1] = 0.0
        # 爆发时条带略微加宽：只在长度上做文章的话，投影压缩下看不出变化
        r.draw_streaks(seg, view_proj, (0.62, 0.90, 1.00), 1.0,
                       alphas=alphas, width=0.013 + 0.006 * b)


# ---------------------------------------------------------------- 尾气
class ExhaustTrail3D:
    """飞船尾气：每个喷口一叠朝相机张开的辉光圆盘，外加一条极淡的航迹。

    为什么不是条带：追尾视角里喷流沿 +Z 正好指向相机（相机在 z=5.35），
    条带投影后纵向只剩几像素，横向全靠宽度撑——宽了是一块横板，窄了
    看不见。实测十几组参数（W1 0.022~0.10、DROP 0.06~0.36、LIFE 0.35~
    1.05、ALPHA 0.38~1.35）都跳不出这个死结。圆盘不是这样：``draw_glow``
    的几何是朝向相机的 ±1 方块，大小烘进 model 的 scale，一叠逐渐变大
    变淡的圆盘在加法混合下天然有体积，读得出"从喷口喷出来的一股气"。

    两层：

    * **喷流**——每喷口 ``PLUME_N`` 个圆盘，沿 -Z 排开、逐渐变大、亮度
      快速衰减。颜色白热 → 琥珀 → 冷蓝：暖色只在出口后很短一段，再长
      整条泛棕、读成"一根木头插在机翼上"；引擎辉光是青色，后半段必须
      跟着冷下去，两者才是一套光。
    * **航迹**——沿飞船的 XY 历史路径画一条连续亮芯（``draw_streaks``），
      外面套一层同样路径的冷色软雾（``draw_glow``）。这一层负责"飞过之后
      留下的东西"；没有它就是两根挂在喷口上的火焰，没有"飞行之后"。

    航迹必须走 XY 路径，不能只沿 Z 堆圆盘：追尾视角里 Z 方向的位移投影后
    只缩成一点，堆多少都是同一坨。
    """

    # ---- 喷流 ----
    # 圆盘个数。少了下游出现台阶（相邻盘间距大于盘径就有缝），
    # 多了纯属浪费填充率。
    PLUME_N = 16
    # 喷流沿 -Z 的总长（世界单位）。-Z 是画面深处：沿它排开的圆盘会
    # 在屏幕上往下、往里收，读得出纵深。沿 +Z（朝相机）排会被投影压成
    # 一根横带，拉长就变"两盏探照灯"。
    PLUME_LEN = 0.36
    # 尾端相对喷口的下沉量（世界单位，负 Y）。气体比船慢、比船重，
    # 离开喷口后是往下掉的。屏幕下垂像素 = DROP * focal / w。
    PLUME_DROP = 0.24
    # 尾端向本侧散开的量：左喷口往左、右喷口往右，形成 V 形。
    PLUME_SPREAD = 0.05
    # 根部与尾端的盘径。根部必须比喷口喇叭略大，否则中间漏一个黑点。
    PLUME_SIZE0 = 0.055
    PLUME_SIZE1 = 0.16
    # 基准亮度。加法混合下 0.62 压过船体的青色描边而不糊成一片。
    PLUME_ALPHA = 0.70
    # 亮度随 t 的衰减指数。1.9 让前 1/3 吃掉大部分亮度，尾部干净收掉。
    PLUME_POW = 1.7
    # 圆盘自身的高斯衰减指数（越大越"实心"）。
    PLUME_POWER = 1.8
    # 侧向速度把喷流吹弯的系数。船横移时尾气应该朝反方向甩，
    # 否则读成"两根焊在机翼上的灯管"。
    PLUME_BEND = 0.16

    # ---- 航迹 ----
    # 一层亮芯 + 一层软雾，都沿飞船的 XY 历史路径走。
    # 关键：路径在 XY 平面上，投影后屏幕长度是真实的；沿 Z 堆的圆盘
    # 在追尾视角里只会缩成一点，这就是"航迹永远看不见"的原因。
    WAKE_STEP = 0.013        # 采样间隔（秒），和帧率解耦
    WAKE_SAMPLES = 30        # 环形缓冲长度（约 0.39 秒历史）
    WAKE_DROOP = 0.15        # 尾端下沉（世界单位），越旧越往下垂
    WAKE_RECEDE = 0.08       # 尾端往画面近处退（+Z 朝相机）
    # 亮芯：draw_ribbon 的连续条带（共享顶点 + 逐顶点色）。width 是半宽
    # 世界单位，头端窄尾端宽——气体一离开喷口就膨胀。
    WAKE_CORE_W0 = 0.018
    WAKE_CORE_W1 = 0.062
    WAKE_CORE_ALPHA = 0.44
    WAKE_CORE_POW = 1.28
    WAKE_CORE_COL = (0.92, 0.95, 1.00)
    # 软包络：沿同一路径撒的大而淡的冷色圆盘，给亮芯一圈体积。
    WAKE_PUFF_N = 22
    WAKE_PUFF_SIZE0 = 0.048
    WAKE_PUFF_SIZE1 = 0.180
    WAKE_PUFF_ALPHA = 0.22
    WAKE_PUFF_POW = 1.28
    WAKE_PUFF_POWER = 1.8
    WAKE_PUFF_COL = (0.64, 0.76, 1.00)

    # ---- 爆发暴涨 ----
    # 爆发时尾焰整体放大。这里全部是 b=1 时的**倍率**，b=0 时逐项回到 1.0，
    # 所以常态的观感由上面那组常量决定，这一组只负责"点火那 2.2 秒"。
    #
    # 为什么长度和下垂要一起放大：只拉长度会把锥体拉成一根细长的探照灯
    # 光束（早先 PLUME_LEN 1.9~2.2 那轮实测就是这个结果），而气体离开喷口
    # 是往下掉的，DROP/LEN 的比例必须跟着涨——DROP 涨得比 LEN 更快，锥体
    # 才是"甩出去一大股"，不是"打出去一束光"。
    BOOST_PLUME_LEN = 3.40      # 喷流长度
    BOOST_PLUME_DROP = 3.60     # 尾端下垂（> LEN 倍率，越爆发越往下砸）
    BOOST_PLUME_SIZE = 3.40     # 盘径（口径）——"庞大"主要靠这一项
    BOOST_PLUME_ALPHA = 2.10    # 亮度
    BOOST_PLUME_SPREAD = 2.60   # V 形张角
    BOOST_PLUME_BEND = 2.00     # 侧向吹弯
    BOOST_WAKE_WID = 2.60       # 航迹亮芯半宽
    BOOST_WAKE_ALPHA = 1.90     # 航迹亮芯亮度
    BOOST_WAKE_PUFF = 2.60      # 航迹软雾口径
    BOOST_WAKE_PUFF_ALPHA = 2.00  # 航迹软雾亮度

    # 喷流颜色沿 t 的取样点：(归一化距离, RGB)。
    RAMP = (
        (0.00, (1.00, 0.99, 0.94)),
        (0.08, (1.00, 0.94, 0.78)),
        (0.20, (1.00, 0.84, 0.58)),
        (0.36, (1.00, 0.74, 0.50)),
        (0.55, (0.92, 0.72, 0.76)),
        (0.78, (0.64, 0.72, 0.96)),
        (1.00, (0.44, 0.58, 0.92)),
    )

    def __init__(self, seed: int = 37) -> None:
        self.thrust = 0.7
        self.speed = 0.0
        # 爆发强度（0..1，由 Scene3D.boost_vis 灌进来）。尾焰的暴涨全部
        # 由它插值，所以点火是"长出来"的，熄火是"收回去"的，不会硬切。
        self.boost = 0.0
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.acc = 0.0
        self.cursor = 0
        self.wcount = 0
        self.wx = np.zeros(self.WAKE_SAMPLES, dtype="f8")
        self.wy = np.zeros(self.WAKE_SAMPLES, dtype="f8")
        # 条带顶点缓冲：按最大点数一次分配，draw 里只写不重建。
        n = self.WAKE_SAMPLES
        self._wk_pts = np.empty((n, 3), dtype="f4")
        self._wk_col = np.empty((n, 3), dtype="f4")
        self._wk_wid = np.empty(n, dtype="f4")
        self._wk_alp = np.empty(n, dtype="f4")
        # 逐盘颜色预表：draw 里不再每帧插值，16 个盘直接查表。
        u = np.linspace(0.0, 1.0, self.PLUME_N)
        tbl = self._ramp(u)
        self.plume_cols = [tuple(float(v) for v in row) for row in tbl]

    def reset(self) -> None:
        self.acc = 0.0
        self.cursor = 0
        self.wcount = 0
        self.vel_x = 0.0
        self.vel_y = 0.0

    def update(self, ship, dt: float, speed: float = 0.0,
               boost: float = 0.0) -> None:
        if dt <= 0.0:
            return
        self.thrust = float(getattr(ship, "thrust", 0.7))
        self.speed = float(speed)
        self.boost = max(0.0, min(1.0, float(boost)))

        # 横向速度：喷流被侧向气流吹弯。必须用平滑值——逐帧差分会把
        # 手势的微抖放大，整条羽流跟着抖，读成两根在颤的灯管。
        px, py = self.prev_x, self.prev_y
        k = min(1.0, dt * 9.0)
        self.vel_x += ((ship.x - px) / dt - self.vel_x) * k
        self.vel_y += ((ship.y - py) / dt - self.vel_y) * k
        self.prev_x = ship.x
        self.prev_y = ship.y

        # 航迹采样：固定间隔，掉帧时补多点，长度才和帧率无关。
        self.acc += dt
        while self.acc >= self.WAKE_STEP:
            self.acc -= self.WAKE_STEP
            self.wx[self.cursor] = ship.x
            self.wy[self.cursor] = ship.y
            self.cursor = (self.cursor + 1) % self.WAKE_SAMPLES
            self.wcount = min(self.WAKE_SAMPLES, self.wcount + 1)

    def draw(self, r, view_proj) -> None:
        e = max(0.35, min(1.0, self.thrust))
        self._draw_wake(r, view_proj)
        self._draw_plume(r, view_proj, e)

    def _draw_plume(self, r, view_proj, e: float) -> None:
        n = self.PLUME_N
        last = n - 1.0
        b = self.boost
        # 倍率逐项插值：b=0 时下面每一项都是 1.0，走的就是常态那套参数。
        mL = 1.0 + (self.BOOST_PLUME_LEN - 1.0) * b
        mD = 1.0 + (self.BOOST_PLUME_DROP - 1.0) * b
        mS = 1.0 + (self.BOOST_PLUME_SIZE - 1.0) * b
        mA = 1.0 + (self.BOOST_PLUME_ALPHA - 1.0) * b
        mSp = 1.0 + (self.BOOST_PLUME_SPREAD - 1.0) * b
        mB = 1.0 + (self.BOOST_PLUME_BEND - 1.0) * b
        bend_x = float(np.clip(self.vel_x * self.PLUME_BEND * mB, -0.34, 0.34))
        bend_y = float(np.clip(self.vel_y * self.PLUME_BEND * mB * 0.6,
                               -0.24, 0.24))
        length = self.PLUME_LEN * (0.45 + 0.55 * e) * mL
        s0 = self.PLUME_SIZE0 * mS
        s1 = self.PLUME_SIZE1 * mS
        drop = self.PLUME_DROP * mD
        spread = self.PLUME_SPREAD * mSp
        amp = self.PLUME_ALPHA * (0.42 + 0.58 * e) * mA

        for k, (nx, ny, nz) in enumerate(SHIP_NOZZLES):
            # 与 draw_ship 里喷口辉光同一套局部→世界推导：喷流根部必须
            # 正好接在喇叭口上，错开就会浮在机身旁边。
            ox = self.prev_x - nx * SHIP_SCALE
            oy = self.prev_y + ny * SHIP_SCALE
            oz = RAIL_Z - nz * SHIP_SCALE
            sg = 1.0 if nx >= 0.0 else -1.0
            for i in range(n):
                t = i / last
                z = oz + length * t ** 0.82
                x = ox + sg * spread * t ** 1.5 - bend_x * t ** 1.3
                y = oy - drop * t ** 1.25 - bend_y * t ** 1.3
                size = s0 + (s1 - s0) * t ** 1.15
                a = amp * (1.0 - t) ** self.PLUME_POW
                r.draw_glow(math3d.translate(x, y, z) @ math3d.scale(size),
                            view_proj, self.plume_cols[i], a,
                            power=self.PLUME_POWER)

    def _wake_xy(self, j: int) -> tuple[float, float]:
        """取航迹第 j 个采样点（j=0 是最新），越旧越往下沉一点。"""
        slot = (self.cursor - 1 - j) % self.WAKE_SAMPLES
        return float(self.wx[slot]), float(self.wy[slot])

    def _draw_wake(self, r, view_proj) -> None:
        m = self.wcount
        if m < 4:
            return
        hi = m - 1
        n = min(self.WAKE_SAMPLES - 1, m - 1)
        if n < 3:
            return
        last = float(n - 1)

        pts = self._wk_pts
        cols = self._wk_col
        wid = self._wk_wid
        al = self._wk_alp

        b = self.boost
        mW = 1.0 + (self.BOOST_WAKE_WID - 1.0) * b
        mA = 1.0 + (self.BOOST_WAKE_ALPHA - 1.0) * b
        mP = 1.0 + (self.BOOST_WAKE_PUFF - 1.0) * b
        mPA = 1.0 + (self.BOOST_WAKE_PUFF_ALPHA - 1.0) * b

        for nx, ny, nz in SHIP_NOZZLES:
            bx = -nx * SHIP_SCALE
            by = ny * SHIP_SCALE
            bz = RAIL_Z - nz * SHIP_SCALE
            c0 = self.WAKE_CORE_COL

            # 亮芯：一条共享顶点的连续条带，头亮尾淡、头窄尾宽。
            # 分段画（每段独立四边形）会在交界处留亮度台阶，读成竹节；
            # 逐顶点插值才是一根连续的气柱。
            for k in range(n):
                t = k / last
                hx, hy = self._wake_xy(k)
                pts[k] = (hx + bx, hy + by - self.WAKE_DROOP * t,
                          bz + self.WAKE_RECEDE * t)
                cols[k] = (c0[0] - 0.50 * t, c0[1] - 0.44 * t, c0[2] - 0.08 * t)
                wid[k] = (self.WAKE_CORE_W0 + (self.WAKE_CORE_W1 -
                                               self.WAKE_CORE_W0) * t ** 1.05) * mW
                al[k] = (self.WAKE_CORE_ALPHA * (1.0 - t) ** self.WAKE_CORE_POW
                         * mA)
            r.draw_ribbon(pts[:n], view_proj, cols[:n], wid[:n], al[:n])

            # 软包络：沿同一路径撒圆盘。采样点按 t 铺满整段历史（不是只取
            # 头 WAKE_PUFF_N 个），否则雾只有亮芯的前半截，尾部光秃。
            npf = self.WAKE_PUFF_N
            plast = float(npf - 1)
            pc = self.WAKE_PUFF_COL
            for j in range(npf):
                t = j / plast
                hx, hy = self._wake_xy(int(round(t * hi)))
                size = (self.WAKE_PUFF_SIZE0 + (self.WAKE_PUFF_SIZE1 -
                                                self.WAKE_PUFF_SIZE0) * t ** 1.05) * mP
                a = (self.WAKE_PUFF_ALPHA * (1.0 - t) ** self.WAKE_PUFF_POW
                     * mPA)
                if a <= 0.003:
                    continue
                col = (pc[0] - 0.26 * t, pc[1] - 0.22 * t, pc[2] - 0.06 * t)
                r.draw_glow(math3d.translate(hx + bx,
                                             hy + by - self.WAKE_DROOP * t,
                                             bz + self.WAKE_RECEDE * t)
                            @ math3d.scale(size),
                            view_proj, col, a, power=self.WAKE_PUFF_POWER)

    def _ramp(self, u: np.ndarray) -> np.ndarray:
        """归一化距离 → 颜色：白热 → 琥珀 → 冷蓝，逐点线性插值。"""
        stops = np.array([c for _, c in self.RAMP], dtype="f4")
        pos = np.array([p for p, _ in self.RAMP], dtype="f4")
        out = np.empty((u.shape[0], 3), dtype="f4")
        for ch in range(3):
            out[:, ch] = np.interp(u, pos, stops[:, ch])
        return out


# ---------------------------------------------------------------- 巨行星
class Planet3D:
    """远景巨行星：固定在世界远端的巨型球，绕自身极轴极慢自转。

    位置刻意偏左下、大到一半出画——它是"作战地图"的地标，不是主体。
    深度上它在所有障碍之后（z 更负），所以永远不会挡住要躲的东西。
    """

    # 世界坐标位置与半径。相机在 (0, 0.82, 5.35) 附近，所以这里离得足够远。
    # 位置偏左下：右下是画中画默认位置，左下角 y>600 被能量/加速条占，
    # 所以球心放到屏幕外很远，只留右上一段弧在画面里——半出画才读得出
    # "巨大"，整颗球进画反而像个贴纸。
    #
    # 半径 26 -> 46（屏幕直径 620 -> 734 像素），同时把球心从左上搬到
    # 左下并推远（z -62 -> -90）。放大的陷阱：只把球心往左/下推会立刻
    # 盖住飞船（球盘右缘往屏幕中心长），必须同时把球心往远处推，让角
    # 半径涨得比屏幕半径慢。
    #
    # 实测（相机固定，focal 772.02）：球心投影 (225, 658)、屏幕半径 367，
    # 即球盘占 x -142..592、y 291..1025，覆盖屏幕 45.9%，右缘 592 距
    # 飞船（640, 450）还有 48 像素，球盘不压飞船。
    # 参考：R=50 @ (-58,-44,-96) 直径 750 但右缘 580 更贴飞船；
    # R=36 @ (-40,-24,-76) 直径只有 676，左下角压不住画面。
    POS = (-52.0, -40.0, -90.0)
    RADIUS = 52.0
    # 自转速度：0.035 时约 3 分钟一圈，肉眼几乎看不出在动（加上原来的
    # 贴图采样 bug，用户直接读成"星球不转"）。0.070 是 90 秒一圈——
    # 盯着看 2~3 秒就能看见花纹在横移，又不至于像陀螺。
    SPIN_SPEED = 0.070
    TILT = 0.30                 # 极轴倾角
    # 整体压暗，让飞船和障碍保持前景权重。0.50 时球面大半落在 15~35 的
    # 夜面区间，自转只有 3.6% 像素在变，读成"不动"；0.62 是亮度与前景
    # 权重的平衡点，自转可见度提到 7% 左右。
    GAIN = 0.62

    # 星环：以行星半径为 1.0 的单位。内缘 1.18 留出空隙，外缘 1.50。
    # 球半径涨到 46 之后，原来的 1.25/1.85 换算成世界半径是 85，投影出去
    # 铺满全屏、碎石带斜拉到飞船上方，喧宾夺主。收窄到 1.18/1.50 之后
    # 环只绕出球体右上方一小段，和球盘形成主次。
    RING_INNER = 1.18
    RING_OUTER = 1.50
    # 环自己倾得比行星多，否则近乎侧看只剩一条线。实测倾角与环的屏幕
    # 覆盖像素数：0.56 -> 6305、0.95 -> 73945、1.20 -> 111304、
    # 1.45 -> 118983。1.20 弧度（约 69 度）时环张开成明显的椭圆，
    # 再大就变成一个大圆盘，读不出"环"了。
    RING_TILT = 1.20
    RING_SPIN_SPEED = 0.042     # 比行星自转慢：差速转动让环读起来是独立天体
    # 碎石数量从 1500 降到 900：球放大后每颗碎石在屏幕上也跟着变大，
    # 1500 颗会糊成一条实心带。
    RING_DEBRIS = 900

    def __init__(self, renderer: Renderer3D, seed: int = 5) -> None:
        self.mesh = renderer.make_planet_mesh(icosphere(4))
        self.spin = float(seed) * 0.37
        self.gain = self.GAIN

        # 反照率贴图：启动时烘焙一次（约 430ms），之后每帧只采样。
        # 球放大到 768px 后，着色器里 3 个八度的噪声撑不住这个尺度，
        # 加八度又太贵（5 个八度每帧多 6ms），所以改成贴图。
        albedo = bake_albedo(BAKE_W, BAKE_H, seed=seed + 3)
        self.albedo = renderer.ctx.texture((BAKE_W, BAKE_H), 3, albedo.tobytes())
        self.albedo.build_mipmaps()
        self.albedo.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        # 经度接缝：u 方向必须 wrap，否则球背面会出现一条硬边
        self.albedo.repeat_x = True
        self.albedo.repeat_y = False

        # 气态巨行星配色：暖褐 + 冷蓝条带，和场景的紫红星空拉开
        self.band_a = (0.58, 0.40, 0.28)
        self.band_b = (0.20, 0.15, 0.15)
        self.rim_color = (0.34, 0.52, 0.86)
        self.sky_color = (0.16, 0.21, 0.36)
        # 行星专用太阳方向：场景主光几乎正对相机，而球心在屏幕外左下、
        # 我们只看到球的右上部，用 y 为正的光才有明暗交界线。
        # 实测球盘区域平均亮度/亮像素占比：y 为负的那组 -> 15.7 / 0.5%
        # （整块打成夜面），这一组 -> 37.6 / 12.3%。
        self.planet_light = (-0.20, 0.85, 0.49)

        # 环带与碎石共用同一个随机源：碎石分布的疏密和环带噪声不是一回事，
        # 但同一个 seed 保证每次启动看到的是同一片环。
        rng = random.Random(seed * 7919 + 13)
        self.mesh_ring = renderer.make_ring_mesh(
            ring_band(self.RING_INNER, self.RING_OUTER, 6, 160))
        # 碎石尺寸按"行星半径=1.0"计：0.0016~0.0042 换算到世界单位是
        # 0.07~0.19，比原来的 0.14~0.44 小一半，否则碎石带比环还宽。
        self.mesh_debris = renderer.make_mesh(
            ring_debris(rng, self.RING_DEBRIS, self.RING_INNER, self.RING_OUTER,
                        size_range=(0.0016, 0.0042), thickness=0.004))
        self.ring_spin = float(seed) * 1.13
        self.ring_color_a = (0.80, 0.70, 0.56)
        self.ring_color_b = (0.24, 0.20, 0.18)
        self.ring_gain = 0.92
        self.ring_alpha = 0.88

    def update(self, dt: float) -> None:
        self.spin += dt * self.SPIN_SPEED
        self.ring_spin += dt * self.RING_SPIN_SPEED

    def _ring_model(self) -> np.ndarray:
        # 环面在网格的 XZ 平面上，跟着行星一起倾，但绕自己的法线转。
        return math3d.mat_mul(
            math3d.translate(*self.POS),
            math3d.rotate_y(self.ring_spin),
            math3d.rotate_x(self.RING_TILT),
            math3d.scale(self.RADIUS),
        )

    def draw(self, r: Renderer3D, view_proj: np.ndarray) -> None:
        model = math3d.mat_mul(
            math3d.translate(*self.POS),
            math3d.rotate_y(self.spin),
            math3d.rotate_x(self.TILT),
            math3d.scale(self.RADIUS),
        )
        r.draw_planet(self.mesh, model, view_proj, self.albedo,
                      band_a=self.band_a, band_b=self.band_b,
                      rim_color=self.rim_color, sky_color=self.sky_color,
                      planet_light=self.planet_light, gain=self.gain)

        # 行星先画、环后画：深度测试自己会把环挡在球后面的那半段剔掉，
        # 剩下的前半段盖在球面上——这就是土星环的正确读法，不需要排序。
        ring_model = self._ring_model()
        r.draw_ring(self.mesh_ring, ring_model, view_proj,
                    planet_center=self.POS,
                    planet_radius=self.RADIUS,
                    inner=self.RING_INNER,
                    outer=self.RING_OUTER,
                    color_a=self.ring_color_a,
                    color_b=self.ring_color_b,
                    planet_light=self.planet_light,
                    gain=self.ring_gain,
                    alpha=self.ring_alpha)

        # 碎石走普通 lit 通道：它们是实体，要有自己的明暗面。
        r.draw_mesh(self.mesh_debris, ring_model, view_proj,
                    color=(0.30, 0.26, 0.23),
                    emissive=(0.010, 0.009, 0.008),
                    rim=(0.62, 0.60, 0.70),
                    rim_power=2.4,
                    specular=0.25,
                    alpha=0.95)


# ---------------------------------------------------------------- 场景
class Scene3D:
    """持有全部 GPU 资源，每帧按顺序绘制世界。"""

    def __init__(self, renderer: Renderer3D, seed: int = 3) -> None:
        self.r = renderer
        self.rng = random.Random(seed)
        self.cam = Camera3D()

        # --- 网格 ---
        parts = ship_parts()
        self.mesh_hull = renderer.make_mesh(parts["hull"])
        self.mesh_wing = renderer.make_mesh(parts["wing"])
        self.mesh_cockpit = renderer.make_mesh(parts["cockpit"])
        self.mesh_engine = renderer.make_mesh(parts["engine"])
        self.mesh_trim = renderer.make_mesh(parts["trim"])
        self.mesh_drone = renderer.make_mesh(octahedron())
        self.mesh_orb = renderer.make_mesh(icosphere(2))
        # 陨石用几种不同变形，避免所有石头长得一样
        self.mesh_rocks = [renderer.make_mesh(deformed_rock(self.rng, 3, 0.34)) for _ in range(6)]
        # 闸门环面：主半径 = 洞半径 + 管半径，正好让内壁贴住洞口
        self.mesh_gate = renderer.make_mesh(
            torus(GATE_HOLE_R + GATE_TUBE_R, GATE_TUBE_R, major_seg=64, minor_seg=10)
        )
        # 蓝色能量光环：管比闸门细，环更小，一眼能和红色栅栏分开
        self.mesh_energy_ring = renderer.make_mesh(
            torus(RING_HOLE_R + RING_TUBE_R, RING_TUBE_R, major_seg=72, minor_seg=12)
        )

        self.stars = Starfield3D(900, seed=seed + 11)
        self.particles = Particles3D(900)
        self.speed_lines = SpeedLines3D(seed=seed + 29)
        self.exhaust = ExhaustTrail3D(seed=seed + 37)
        self.planet = Planet3D(renderer, seed=seed + 41)

        # 颜色（RGB 0..1）
        # 飞船配色：钢蓝装甲 + 青色发光饰条 + 琥珀推进器。
        # 基色不能压到 0.07 以下：0.086 的基色在 ambient 0.30 + 主光下
        # 顶多算出 0.11 的线性值，转成 8 位就是 28——整块装甲落在背景亮度
        # 区间里，翼面和机身全糊成一片黑剪影，棱面一个都看不见。
        # 0.20~0.26 的基色能算出 50~90 的中间调，棱面之间的明暗差才读得出来；
        # 相对饰条（自发光 ~200）仍然是暗部，"暗装甲 + 亮光带"的对比不变。
        self.c_ship = (0.200, 0.250, 0.310)
        self.c_ship_rim = _rgb("cyan")
        self.c_wing = (0.165, 0.205, 0.255)
        self.c_wing_rim = (0.30, 0.86, 1.00)
        self.c_cockpit = (0.050, 0.140, 0.200)
        self.c_engine = _rgb("amber")
        self.c_trim = (0.16, 0.92, 1.00)
        self.c_rock = _rgb("rock")
        self.c_rock_rim = _rgb("grey")
        # 三档陨石各有自己的基色与边缘光：小的偏冷偏亮（快、轻），
        # 大的偏暗偏暖（慢、沉）。只靠尺寸区分在暗背景里不够——
        # 小石在 0.9 秒外只有 4px，边缘光比轮廓更早能被读到。
        self.c_rock_face = {
            "small": ((0.54, 0.55, 0.53), (0.70, 0.80, 1.00), 2.2, 0.50),
            "mid": (self.c_rock, self.c_rock_rim, 2.8, 0.30),
            "large": ((0.42, 0.40, 0.37), (0.94, 0.74, 0.54), 3.4, 0.26),
        }
        # 无人机机体用深紫而不是亮洋红：红眼是它的威胁提示，
        # 机体若是同色系的高饱和洋红，眼睛在视觉上完全分不出来。
        self.c_drone = (0.26, 0.09, 0.34)
        self.c_orb = _rgb("green")
        self.c_gate = _rgb("red")
        self.c_gate_edge = _rgb("green")
        # 能量光环：蓝=可以穿、有收益；和红=必须躲的栅栏构成一对颜色语义
        self.c_ring = _rgb("blue")
        self.c_ring_hi = _rgb("blue_hi")

        self._light_ready = False
        # 爆发加速的视觉强度（0..1，平滑过）：FOV 拉伸、气流放开、
        # 全屏径向拖影都由它驱动。必须平滑——boost_time 到 0 那一帧
        # 会从 1 直接掉到 0，不插值画面会"啪"地缩回去。
        self.boost_vis = 0.0
        # 事件亮度（暗区事件压到 0.35）：背景星云、星野、粒子都乘它。
        # 不乘障碍自发光——暗区里陨石轮廓还得看得见，否则是"全黑一片"。
        self.light_vis = 1.0

    # ------------------------------------------------------------ 每帧
    def begin(self, time_s: float, ship, dt: float, light_mul: float = 1.0) -> None:
        target = 0.0
        if getattr(ship, "boost_time", 0.0) > 0.0:
            # 前 0.18 秒淡入、最后 0.35 秒淡出，中间满强度
            ramp_in = min(1.0, (BOOST_DURATION - ship.boost_time) / 0.18)
            ramp_out = min(1.0, ship.boost_time / 0.35)
            target = min(ramp_in, ramp_out)
        # dt == 0 是"世界冻结"（撞击定身）：所有平滑量原地保持，
        # 相机只重建矩阵不移动——否则会瞬间吸附到跟随目标，定身开始
        # 那一帧镜头猛地一跳，读成"画面闪了一下"。
        if dt > 0.0:
            k = min(1.0, dt * 10.0)
            self.boost_vis += (target - self.boost_vis) * k
            if self.boost_vis < 0.002:
                self.boost_vis = 0.0
            kl = min(1.0, dt * 2.4)
            self.light_vis += (max(0.15, min(1.0, light_mul)) - self.light_vis) * kl
            self.cam.follow(ship.x, ship.y, dt, boost=self.boost_vis)
        else:
            self.cam.rebuild()
        self.r.begin_frame(time_s, dim=self.light_vis)
        self.r.set_lighting(self.cam.eye, ambient=0.30 * (0.55 + 0.45 * self.light_vis))

    def draw_world(self, world, time_s: float, dt: float, obstacles: bool = True) -> None:
        """画除飞船之外的所有东西（障碍、激光、星空、粒子）。

        ``obstacles=False`` 用于菜单：只留星空与粒子，别让障碍飘到标题文字上。
        """
        vp = self.cam.view_proj

        # 行星在最底层：它比所有障碍都远，深度缓冲保证它不遮挡任何东西。
        self.planet.update(dt)
        self.planet.draw(self.r, vp)

        self.stars.update(dt, world.speed)
        self.stars.draw(self.r, vp, dim=self.light_vis)

        if obstacles:
            # 远的先画（画家算法，其实有深度缓冲兜底，但排序省 overdraw）
            for ob in sorted(world.obstacles, key=lambda o: o.z):
                self._draw_obstacle(ob, time_s)

        self.particles.update(dt, drift=world.speed * 0.6)
        self.particles.draw(self.r, vp, dim=self.light_vis)

        # 尾气：世界空间历史轨迹带。画在气流线之前，让气流压在它上面。
        self.exhaust.update(world.ship, dt, world.speed,
                            boost=self.boost_vis)
        self.exhaust.draw(self.r, vp)

        # 拖拽气流：画在粒子上层，贴着船体流过去。菜单里也留一点，
        # 让演示船看起来是在飞而不是浮着。
        ship = world.ship
        self.speed_lines.update(ship, world.speed, dt)
        self.speed_lines.draw(self.r, vp, ship, world.speed, boost=self.boost_vis)

    def draw_ship(self, ship, world, time_s: float) -> None:
        if not ship.alive:
            return
        vp = self.cam.view_proj

        model = math3d.mat_mul(
            math3d.translate(ship.x, ship.y, RAIL_Z),
            math3d.rotate_z(ship.bank),
            math3d.rotate_x(ship.pitch),
            math3d.rotate_y(math.pi),      # 网格机头朝 +Z，翻到 -Z（飞行方向）
            math3d.scale(SHIP_SCALE),
        )
        flash = 0.0
        if ship.invuln > 0.0:
            # 无敌帧闪烁
            flash = 0.35 * (0.5 + 0.5 * math.sin(time_s * 42.0))
        # 装甲：暗钢蓝 + 冷青边缘光，高光收窄（棱线断开成硬边高光）
        self.r.draw_mesh(self.mesh_hull, model, vp, self.c_ship,
                         emissive=(0.006, 0.012, 0.020),
                         rim=self.c_ship_rim, rim_power=7.5, specular=0.55,
                         flash=flash)
        # 翼面：比机身更暗更哑光，靠边缘光勾出薄翼轮廓
        self.r.draw_mesh(self.mesh_wing, model, vp, self.c_wing,
                         emissive=(0.005, 0.010, 0.016),
                         rim=self.c_wing_rim, rim_power=8.5, specular=0.30,
                         flash=flash)
        # 座舱罩：自发光玻璃，越靠机头越亮
        self.r.draw_mesh(self.mesh_cockpit, model, vp, self.c_cockpit,
                         emissive=(0.008, 0.034, 0.052), rim=(0.34, 0.80, 1.0),
                         rim_power=4.6, specular=1.0)
        # 发光饰条：几乎纯自发光，随推力脉动，并随航速整体提亮
        # （速度越高饰条越亮，配合尾部的气流条带把"在飞"这件事讲清楚）
        speed_gain = min(1.0, world.speed / 46.0)
        trim_pulse = (0.86 + 0.14 * math.sin(time_s * 7.5)) * (0.72 + 0.46 * speed_gain)
        self.r.draw_mesh(self.mesh_trim, model, vp, (0.02, 0.05, 0.07),
                         emissive=(0.18 * trim_pulse, 0.80 * trim_pulse,
                                   1.00 * trim_pulse),
                         rim=self.c_trim, rim_power=1.0, specular=0.0)

        # 引擎：喷口网格已经烘在机尾，直接用 model（旧版引擎是原点处的椭球，
        # 才需要额外平移，改造后若还平移会把喷口推到机身中段）
        e = ship.thrust
        # 喷口本体只给一点点自发光：整块高亮会渲成一块饱和黄圆片，正对
        # 相机时读成"机翼上长了个黄球"。真正该亮的是喷口里的芯和后面的尾焰。
        # 喷口外壳走"深色金属 + 青色边缘光"，和船体同族；暖色只留给里面的芯。
        # 早先用琥珀色 rim，锥面被染成一块饱和棕盘，正是之前"尾部两个棕圆盘"
        # 的来源。喷口改成开口喇叭后，冷色壳 + 内部暖芯才有纵深。
        # 喇叭内壁给一点暖自发光：外壁朝外，只有内壁在船尾视角下可见，
        # 纯深色金属会让喷口读成两个黑洞。暖色只到"热金属"的程度，
        # 再亮就整圈泛黄，变成一颗黄圆盘。
        self.r.draw_mesh(self.mesh_engine, model, vp, (0.012, 0.014, 0.018),
                         emissive=(0.016, 0.008, 0.004),
                         rim=(0.34, 0.66, 0.92), rim_power=3.2, specular=1.0)

        # 喷口：白热芯 + 唇部冷光。羽流（拖尾）由 ExhaustTrail3D 负责，
        # 这里只画出口本身——出口是一个点，尾焰是一条带，两者别混。
        # 位置由 SHIP_NOZZLES（网格局部坐标）经 rotate_y(pi)+scale 推得：
        #   world = (ship.x - nx*S, ship.y + ny*S, RAIL_Z - nz*S)
        # 早先手写 RAIL_Z±0.30 都试过：+0.30 是糊住机翼根的两团大黄球，
        # -0.30 更糟——那是船体前方，尾焰整个浮在机身下面。
        for nx, ny, nz in SHIP_NOZZLES:
            bx = ship.x - nx * SHIP_SCALE
            by = ship.y + ny * SHIP_SCALE
            bz = RAIL_Z - nz * SHIP_SCALE
            # 白热芯：缩在喇叭口内侧（局部 0.034 口径，取 0.022 半径），
            # 太大就会把整个喷口吞掉，看起来是"一颗黄球"而不是喷流。
            # 所有尾焰尺寸都要乘 SHIP_SCALE：飞船放大后喷口口径也跟着放大，
            # 写死的常量会让焰芯缩成一个 6 像素的点，喇叭口读成一个黑洞。
            # 爆发时出口自己也要胀开：尾焰暴涨而出口不变，会读成
            # "火焰和喷口脱节"。倍率跟 ExhaustTrail3D 的喷流倍率同源。
            mb = self.boost_vis
            m_core = 1.0 + 1.90 * mb
            core = math3d.mat_mul(
                math3d.translate(bx, by, bz - 0.020 * SHIP_SCALE),
                math3d.scale((0.050 + 0.014 * e) * SHIP_SCALE * m_core),
            )
            self.r.draw_glow(core, vp, (1.0, 0.86, 0.62),
                             min(1.0, 1.0 * e * (1.0 + 0.55 * mb)), power=1.7)
            # 喇叭口唇部一圈冷光，把出口的圆边勾出来（否则敞口会糊成一个洞）
            lip = math3d.mat_mul(
                math3d.translate(bx, by, bz - 0.004 * SHIP_SCALE),
                math3d.scale((0.058 + 0.010 * e) * SHIP_SCALE
                             * (1.0 + 0.85 * mb)),
            )
            self.r.draw_glow(lip, vp, (0.34, 0.72, 1.0),
                             0.34 * e * (1.0 + 0.90 * mb), power=2.2)
            # 羽流本体交给 ExhaustTrail3D（世界空间历史轨迹带）。
            # 这里只留喷口自身的白热芯和唇光：它们是"出口"，不是"尾焰"，
            # 叠在这里的辉光片一旦离开喷口就会和羽流根部打架。

        # 翼尖航行灯：左红右绿，低频闪烁——老式飞机有，未来飞船也该有。
        # 位置同样从网格（SHIP_TIPS）推导：手写常量很容易把灯放到翼尖外侧的空中。
        blink = 0.55 + 0.45 * math.sin(time_s * 3.1)
        for (tx, ty, tz), col in zip(SHIP_TIPS,
                                     ((1.0, 0.22, 0.16), (0.25, 1.0, 0.45))):
            nm = math3d.mat_mul(
                math3d.translate(ship.x - tx * SHIP_SCALE,
                                 ship.y + ty * SHIP_SCALE,
                                 RAIL_Z - tz * SHIP_SCALE),
                math3d.scale((0.016 + 0.007 * blink) * SHIP_SCALE),
            )
            self.r.draw_glow(nm, vp, col, 0.85 * blink, power=1.6)


    def end(self) -> np.ndarray:
        return self.r.end_frame()

    # ------------------------------------------------------------ 各实体
    def _draw_obstacle(self, ob, time_s: float) -> None:
        vp = self.cam.view_proj
        base = math3d.translate(ob.x, ob.y, ob.z)
        # 越过飞船后淡出：障碍一路飞到相机跟前（z=CULL_Z）时屏幕半径已经
        # 有一两百像素，直接消失会像"闪了一下"。用最后一段距离做 alpha 渐隐。
        fade = 1.0
        if ob.z > RAIL_Z:
            fade = 1.0 - clamp01((ob.z - RAIL_Z) / max(CULL_Z - RAIL_Z, 0.001))
            if fade <= 0.02:
                return

        if ob.kind == "rock":
            rot = math3d.mat_mul(
                math3d.rotate_x(float(ob.rot[0])),
                math3d.rotate_y(float(ob.rot[1])),
                math3d.rotate_z(float(ob.rot[2])),
            )
            mesh = self.mesh_rocks[ob.seed % len(self.mesh_rocks)]
            model = math3d.mat_mul(base, rot, math3d.scale(ob.r * ob.scale))
            face, rim_col, rim_pow, spec = self.c_rock_face.get(
                getattr(ob, "size_class", ""), self.c_rock_face["mid"]
            )
            self.r.draw_mesh(mesh, model, vp, face, rim=rim_col,
                             rim_power=rim_pow, specular=spec,
                             flash=ob.flash, alpha=fade)

        elif ob.kind == "drone":
            rot = math3d.mat_mul(
                math3d.rotate_y(float(ob.rot[1])),
                math3d.rotate_x(float(ob.rot[1]) * 0.6),
            )
            model = math3d.mat_mul(base, rot, math3d.scale(ob.r * 1.55))
            self.r.draw_mesh(self.mesh_drone, model, vp, self.c_drone,
                             emissive=(0.16, 0.03, 0.20), rim=(0.85, 0.30, 1.0),
                             rim_power=2.2, specular=0.9, flash=ob.flash, alpha=fade)
            # 红眼：朝相机方向偏一点并放大，否则会被八面体本体深度遮挡而看不见
            eye = math3d.mat_mul(
                math3d.translate(ob.x, ob.y, ob.z + ob.r * 1.15),
                math3d.scale(ob.r * 0.95),
            )
            self.r.draw_glow(eye, vp, (1.0, 0.18, 0.14), 1.0 * fade, power=1.3)

        elif ob.kind == "orb":
            pulse = 1.0 + 0.10 * math.sin(time_s * 6.0 + ob.seed)
            model = math3d.mat_mul(
                base,
                math3d.rotate_y(float(ob.rot[1])),
                math3d.scale(ob.r * pulse),
            )
            self.r.draw_mesh(self.mesh_orb, model, vp, self.c_orb,
                             emissive=(0.18, 0.55, 0.20), rim=self.c_orb,
                             rim_power=1.6, specular=1.0, alpha=fade)
            self.r.draw_glow(math3d.mat_mul(base, math3d.scale(ob.r * 3.6 * pulse)), vp,
                             (0.45, 1.0, 0.55), 0.34 * fade, power=1.5)

        elif ob.kind == "ring":
            # 蓝色能量光环：不碰撞，穿过去就回能量。
            # 视觉上必须一眼和红色激光栅栏分开，所以：更细的管、冷蓝自发光、
            # 内圈一圈更亮的边、外加一层大范围辉光——读起来是"通道"而不是"墙"。
            pulse = 1.0 + 0.055 * math.sin(time_s * 4.2 + ob.seed)
            rot = math3d.mat_mul(
                math3d.rotate_y(float(ob.rot[1])),
                math3d.rotate_z(math.sin(time_s * 0.9 + ob.seed) * 0.16),
            )
            model = math3d.mat_mul(base, rot, math3d.scale(pulse))
            # 蓝色必须留蓝：emissive 抬高会先烧成青白，再高就是纯白环，
            # 和激光栅栏的红色、护盾的青色都分不开。压住绿通道是关键。
            self.r.draw_mesh(self.mesh_energy_ring, model, vp, self.c_ring,
                             emissive=(0.04, 0.10, 0.78), rim=self.c_ring,
                             rim_power=1.5, specular=0.25, alpha=fade)
            # 内圈亮边：贴着洞口的一圈高光，告诉玩家"从这里穿"
            k_inner = (RING_HOLE_R - RING_TUBE_R * 0.55) / (RING_HOLE_R + RING_TUBE_R)
            inner = math3d.mat_mul(
                math3d.translate(ob.x, ob.y, ob.z + RING_TUBE_R * 0.9),
                math3d.scale(k_inner * pulse),
            )
            self.r.draw_mesh(self.mesh_energy_ring, inner, vp, self.c_ring_hi,
                             emissive=(0.10, 0.26, 1.05), rim=self.c_ring_hi,
                             rim_power=1.2, specular=0.0, alpha=0.85 * fade)
            # 环心一片薄雾：不加的话中间是空的，读不出"可以穿"
            self.r.draw_glow(math3d.mat_mul(base, math3d.scale(RING_HOLE_R * 1.45)),
                             vp, (0.14, 0.34, 1.0), 0.34 * fade, power=1.9)

        elif ob.kind == "gate":
            # 洞半径随波次收缩（ob.r = hole + GATE_TUBE_R），而网格是按
            # GATE_HOLE_R 烘焙的固定尺寸。必须按比例缩放，否则高波次时
            # 画出来的洞比实际可穿越的洞大，玩家会撞在"看不见的墙"上。
            base_hole = GATE_HOLE_R
            hole = max(0.35, ob.r - GATE_TUBE_R)
            k_scale = hole / base_hole
            model = math3d.mat_mul(base, math3d.scale(k_scale))
            self.r.draw_mesh(self.mesh_gate, model, vp, self.c_gate,
                             emissive=(0.42, 0.05, 0.04), rim=self.c_gate,
                             rim_power=1.8, specular=0.55, flash=ob.flash, alpha=fade)

            # 洞口内缘的绿色细环：告诉玩家"这里能穿过去"。
            # 早先用 12 个辉光点排在洞缘上，但点只有 ~5px 且正好压在环面
            # 管身上被深度遮挡，实际完全看不见。改成复用环面网格、缩到洞
            # 内缘并染成亮绿，形成一条连续的内圈高亮边。
            k_green = (hole - GATE_TUBE_R * 0.85) / (GATE_HOLE_R + GATE_TUBE_R)
            if k_green > 0.05:
                inner = math3d.mat_mul(
                    math3d.translate(ob.x, ob.y, ob.z + GATE_TUBE_R * 0.9),
                    math3d.scale(k_green),
                )
                self.r.draw_mesh(self.mesh_gate, inner, vp, self.c_gate_edge,
                                 emissive=(0.30, 1.15, 0.45), rim=self.c_gate_edge,
                                 rim_power=1.4, specular=0.0, alpha=0.95 * fade)

    # ------------------------------------------------------------ 特效接口
    def explode_at(self, x: float, y: float, z: float, scale: float = 1.0,
                   color=None) -> None:
        self.particles.burst((x, y, z), n=int(14 + 16 * scale),
                             speed=2.4 + 2.6 * scale, color=color,
                             life=0.45 + 0.25 * scale, size=0.09 * (0.8 + scale))

    def release(self) -> None:
        for m in (self.mesh_hull, self.mesh_wing, self.mesh_cockpit, self.mesh_engine,
                  self.mesh_trim,
                  self.mesh_drone, self.mesh_orb, self.mesh_gate,
                  self.mesh_energy_ring,
                  self.planet.mesh, self.planet.mesh_ring, self.planet.mesh_debris,
                  *self.mesh_rocks):
            try:
                m.release()
            except Exception:
                pass
        try:
            self.planet.albedo.release()
        except Exception:
            pass

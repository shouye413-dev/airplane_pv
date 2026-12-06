"""程序化网格生成：所有几何体都在内存里算出来，不依赖任何模型文件。

约定：**不依赖三角形绕序**。渲染时关闭背面剔除，片元着色器用
``gl_FrontFacing`` 翻转法线做双面光照，所以下面定义面时只需保证顶点正确，
不必纠结顺时针/逆时针。这样能消除一整类"某些面看不见"的 bug。
"""

from __future__ import annotations

import math
import random

import numpy as np


class MeshData:
    """CPU 侧的网格数据：位置 + 法线 + 索引（全部 float32/uint32）。"""

    __slots__ = ("positions", "normals", "indices")

    def __init__(self, positions: np.ndarray, normals: np.ndarray, indices: np.ndarray | None = None):
        self.positions = np.ascontiguousarray(positions, dtype="f4").reshape(-1, 3)
        self.normals = np.ascontiguousarray(normals, dtype="f4").reshape(-1, 3)
        if indices is None:
            indices = np.arange(self.positions.shape[0], dtype="u4")
        self.indices = np.ascontiguousarray(indices, dtype="u4")

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def index_count(self) -> int:
        return int(self.indices.shape[0])

    @property
    def tri_count(self) -> int:
        return int(self.indices.shape[0]) // 3


# ---------------------------------------------------------------- 法线工具
def _accumulate_normals(positions: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """按面积加权的顶点法线（用于光滑曲面）。"""
    tris = positions.reshape(-1, 3)[indices.reshape(-1, 3)]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    out = np.zeros_like(positions, dtype=np.float64)
    idx = indices.reshape(-1, 3)
    for k in range(3):
        np.add.at(out, idx[:, k], fn)
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(n, 1e-12)).astype("f4")


def from_triangles(tris) -> MeshData:
    """三角形列表 → 平面着色网格（每个面独立法线，棱角分明）。"""
    arr = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    fn = np.cross(arr[:, 1] - arr[:, 0], arr[:, 2] - arr[:, 0])
    ln = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(ln, 1e-12)
    pos = arr.reshape(-1, 3)
    nor = np.repeat(fn, 3, axis=0)
    return MeshData(pos, nor)


# ---------------------------------------------------------------- 球体
def _icosahedron() -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    t = (1.0 + math.sqrt(5.0)) * 0.5
    verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    norm = 1.0 / math.sqrt(1.0 + t * t)
    verts = [(x * norm, y * norm, z * norm) for x, y, z in verts]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    return verts, faces


def icosphere(subdivisions: int = 2) -> MeshData:
    """细分二十面体：均匀分布，没有 UV 球的极点挤压。"""
    verts, faces = _icosahedron()
    vlist = [np.array(v, dtype=np.float64) for v in verts]
    for _ in range(max(0, subdivisions)):
        cache: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            hit = cache.get(key)
            if hit is not None:
                return hit
            m = (vlist[a] + vlist[b]) * 0.5
            m /= max(float(np.linalg.norm(m)), 1e-12)
            vlist.append(m)
            cache[key] = len(vlist) - 1
            return cache[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces

    positions = np.array(vlist, dtype="f4")
    indices = np.array(faces, dtype="u4").reshape(-1)
    normals = positions.copy()          # 单位球：位置即法线
    return MeshData(positions, normals, indices)


def deformed_rock(rng: random.Random, subdivisions: int = 3,
                  amount: float = 0.34) -> MeshData:
    """不规则陨石：低频起伏 + 脊状折痕，输出平面着色（每面独立法线）。

    为什么用平面着色
    ----------------
    光滑法线的球就算位移到 0.30，屏幕上仍是"带凹坑的球"——光照连续，
    读不出石头的棱角。按面重算法线之后每个三角面亮度不同，表面出现
    硬折线，才像被撞碎过的岩块。代价是顶点数×3（1280 面 = 3840 顶点），
    同屏最多 4 颗，可以接受。

    为什么加脊状噪声
    ----------------
    纯正弦叠加产生的是圆润的低频鼓包。脊状项 ``1-|sin|`` 在过零点处
    导数不连续，形成细窄的锐脊，是陨石表面最特征的那道"裂"。
    """
    base = icosphere(subdivisions)
    pos = base.positions.astype(np.float64)

    # 低频鼓包：决定整体轮廓（像被啃过一口的土豆）。
    lobes = []
    for _ in range(4):
        d = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)],
                     dtype=np.float64)
        d /= max(float(np.linalg.norm(d)), 1e-12)
        lobes.append((d, rng.uniform(1.1, 2.6), rng.uniform(0.0, math.tau),
                      rng.uniform(0.6, 1.0)))

    disp = np.zeros(pos.shape[0], dtype=np.float64)
    for d, freq, phase, amp in lobes:
        disp += np.sin(pos @ d * freq + phase) * amp
    disp /= max(float(np.max(np.abs(disp))), 1e-6)

    # 脊状折痕：3 组，频率更高，只在部分区域起效。
    ridge = np.zeros(pos.shape[0], dtype=np.float64)
    for _ in range(3):
        d = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)],
                     dtype=np.float64)
        d /= max(float(np.linalg.norm(d)), 1e-12)
        f = rng.uniform(3.2, 6.0)
        ph = rng.uniform(0.0, math.tau)
        w = rng.uniform(0.5, 1.0)
        ridge += (1.0 - np.abs(np.sin(pos @ d * f + ph))) * w
    ridge /= max(float(np.max(np.abs(ridge))), 1e-6)
    ridge = ridge * ridge * 2.0 - 1.0            # 拉成 -1..1 的窄脊

    radial = 1.0 + disp * amount + ridge * amount * 0.55
    pos *= radial[:, None]

    # 非球形：三轴各自缩放，石头有长轴和短轴，不再是球。
    pos *= np.array([rng.uniform(0.86, 1.16),
                     rng.uniform(0.70, 0.92),
                     rng.uniform(0.82, 1.10)], dtype=np.float64)[None, :]

    # 平面着色：把索引展开成三角形汤，逐面算法线。
    tris = pos[base.indices.reshape(-1, 3)]
    return from_triangles(tris)


# ---------------------------------------------------------------- 星环
def ring_band(inner: float, outer: float, radial_seg: int = 6,
              angular_seg: int = 128) -> MeshData:
    """扁平的环带（无厚度）：星环主体的几何。

    在 XZ 平面上绕原点铺开，法线全部朝 +Y，靠双面光照两面都亮。
    环带本身不做厚度——从游戏里的视角（相机几乎在同一水平面）看，
    有厚度的环只会得到一圈黑边，反而更假；厚度感交给环内的碎石去做。
    """
    n_ang = angular_seg
    n_rad = radial_seg
    pos = np.empty((n_ang * n_rad, 3), dtype=np.float64)
    nor = np.empty_like(pos)
    for i in range(n_ang):
        a = math.tau * (i / n_ang)
        ca, sa = math.cos(a), math.sin(a)
        for j in range(n_rad):
            t = j / max(n_rad - 1, 1)
            r = inner + (outer - inner) * t
            k = i * n_rad + j
            pos[k] = (r * ca, 0.0, r * sa)
            nor[k] = (0.0, 1.0, 0.0)

    idx = []
    for i in range(n_ang):
        i2 = (i + 1) % n_ang
        for j in range(n_rad - 1):
            a0 = i * n_rad + j
            a1 = i * n_rad + j + 1
            b0 = i2 * n_rad + j
            b1 = i2 * n_rad + j + 1
            idx += [a0, a1, b0, b0, a1, b1]
    return MeshData(pos, nor, np.array(idx, dtype="u4"))


def ring_debris(rng: random.Random, count: int, inner: float, outer: float,
                size_range: tuple[float, float] = (0.010, 0.030),
                thickness: float = 0.010, subdivisions: int = 1) -> MeshData:
    """环内碎石：一堆各自随机朝向、随机大小的小石块，合并成一块网格。

    位置用 ``sqrt(uniform)`` 取半径，落点才是按面积均匀的——直接线性取半径
    会让碎石全挤在环的外缘，内圈留一大片空白。

    尺寸以「行星半径 = 1.0」为单位，所以这里给的是相对值；
    ``Planet3D`` 把整块网格乘 ``RADIUS``，不必在这里乘一遍。
    """
    chunks = []
    for _ in range(count):
        r = math.sqrt(rng.uniform(inner * inner, outer * outer))
        a = rng.uniform(0.0, math.tau)
        y = rng.gauss(0.0, thickness)
        rock = deformed_rock(rng, subdivisions, rng.uniform(0.30, 0.62))
        size = rng.uniform(*size_range)
        rot = _random_rot3(rng)
        scaled = rock.positions * (size, size * rng.uniform(0.55, 1.0), size)
        placed = scaled @ rot.T + np.array(
            (r * math.cos(a), y, r * math.sin(a)), dtype=np.float64)
        chunks.append(MeshData(placed, rock.normals @ rot.T, rock.indices))
    return _merge(chunks)


def _random_rot3(rng: random.Random) -> np.ndarray:
    """随机正交基（3x3）：碎石各自朝向随机，看起来才不是一簇复制品。"""
    q = np.array([rng.gauss(0.0, 1.0) for _ in range(4)], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-9:
        return np.eye(3)
    w, x, y, z = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


# ---------------------------------------------------------------- 环面（闸门）
def torus(major_r: float, minor_r: float, major_seg: int = 72, minor_seg: int = 12,
          arc: float = math.tau, start: float = 0.0) -> MeshData:
    """环面。arc < 2π 时是一段开口的环弧（端面封口）。"""
    closed = abs(arc - math.tau) < 1e-6
    n_major = major_seg if closed else major_seg + 1
    pos = np.empty((n_major * minor_seg, 3), dtype=np.float64)
    nor = np.empty_like(pos)
    for i in range(n_major):
        a = start + arc * (i / major_seg)
        ca, sa = math.cos(a), math.sin(a)
        for j in range(minor_seg):
            b = math.tau * (j / minor_seg)
            cb, sb = math.cos(b), math.sin(b)
            # 环面法线：由管中心指向表面
            nx, ny, nz = ca * cb, sa * cb, sb
            pos[i * minor_seg + j] = ((major_r + minor_r * cb) * ca,
                                      (major_r + minor_r * cb) * sa,
                                      minor_r * sb)
            nor[i * minor_seg + j] = (nx, ny, nz)

    idx = []
    for i in range(major_seg if closed else major_seg):
        i2 = (i + 1) % n_major if closed else i + 1
        for j in range(minor_seg):
            j2 = (j + 1) % minor_seg
            a0 = i * minor_seg + j
            a1 = i * minor_seg + j2
            b0 = i2 * minor_seg + j
            b1 = i2 * minor_seg + j2
            idx += [a0, b0, a1, a1, b0, b1]
    return MeshData(pos, nor, np.array(idx, dtype="u4"))


# ---------------------------------------------------------------- 飞船
# 机身横截面（归一化 12 点折线）。刻意用折线而不是圆弧：高光在棱线上断成
# 硬边，"科技感"主要来自硬边高光 + 发光饰条，而不是单纯堆多边形。
# 12 点而不是 10 点：多出一对"肩线"顶点，机背与侧裙之间多一道折面，
# 从船尾看能读出上下两层装甲，而不是一个圆筒。
# 16 点：在 (1.00, 0.06) 与 (0.94, 0.30) 各留一个硬折点，侧视时高光
# 断成三条（背脊 / 上肩甲 / 下侧裙），而不是一条顺着圆柱流下去的亮带。
_HULL_SECTION = (
    (0.00, 1.00), (0.42, 0.94), (0.74, 0.66), (0.94, 0.30),
    (1.00, 0.06), (0.86, -0.34), (0.56, -0.76), (0.26, -0.96),
    (0.00, -1.00), (-0.26, -0.96), (-0.56, -0.76), (-0.86, -0.34),
    (-1.00, 0.06), (-0.94, 0.30), (-0.74, 0.66), (-0.42, 0.94),
)

# (z, 半宽, 半高, 截面中心 y)：机头 +Z → 机尾 -Z
# 机头拉到 0.90、全机身 1.40 单位。12 个站位而不是 9 个：多出的三站全
# 压在机头锥与"肩部"之间——那里曲率变化最快，站位一稀，机头就退化成一
# 根锥子插在方盒子上。中段刻意收一次腰（0.126 → 0.132），再在尾段微微
# 外扩，剪影才有"吸气—收紧—喷出"的节奏，而不是一条直筒。
_HULL_STATIONS = (
    (0.900, 0.005, 0.004, 0.000),
    (0.800, 0.022, 0.012, 0.003),
    (0.680, 0.046, 0.024, 0.007),
    (0.545, 0.070, 0.034, 0.011),
    (0.400, 0.094, 0.041, 0.014),
    (0.250, 0.114, 0.046, 0.014),
    (0.100, 0.128, 0.047, 0.010),
    (-0.050, 0.132, 0.045, 0.003),
    (-0.190, 0.124, 0.039, -0.005),
    (-0.320, 0.104, 0.031, -0.013),
    (-0.440, 0.076, 0.022, -0.020),
    (-0.540, 0.050, 0.015, -0.025),
)

# 三角翼展向站位：(半展 x, 前缘 z, 后缘 z, 半厚, 中心 y)
# 双三角（cranked delta）：内段后掠 55°，外段拉到 71°。单段三角翼在船尾
# 视角下就是一个等腰三角形，读不出"速度"；折一次线，前缘在屏幕上变成
# 两段斜率不同的直线，剪影立刻有了"现代战斗机"的辨识度。
_WING_SPAN = (
    (0.110, 0.300, -0.395, 0.052, 0.008),
    (0.240, 0.155, -0.405, 0.046, -0.014),
    (0.360, 0.010, -0.412, 0.037, -0.036),
    (0.430, -0.075, -0.415, 0.030, -0.050),
    (0.545, -0.215, -0.412, 0.020, -0.072),
    (0.660, -0.330, -0.395, 0.009, -0.092),
)

# 发动机短舱中心（局部 x, y）：短舱、喷口、挂架、进气环共用一处定义，
# 改一个数字全部跟着走。翼展拉到 0.660 后短舱跟着外移到 0.318——
# 留在 0.300 会被主翼后缘吞进去，船尾视角下"双发"读不出来。
_NACELLE = (0.318, -0.034)

# 尾喷口出口中心（局部坐标，机头 +Z）。场景层据此定位尾焰——
# 位置必须从网格里推导出来，写死在别处的话船体一改就错位。
# 喷口从机身中轴挪到 ±0.318 的独立短舱：分开的两个喷口在剪影上是
# "双发"，挤在中轴就是两个点。
SHIP_NOZZLES = ((-_NACELLE[0], _NACELLE[1], -0.625),
                (_NACELLE[0], _NACELLE[1], -0.625))

# 翼尖航行灯位置（局部坐标）：取主翼最外站位的弦长中点。
SHIP_TIPS = tuple(
    (sign * _WING_SPAN[-1][0], _WING_SPAN[-1][4],
     (_WING_SPAN[-1][1] + _WING_SPAN[-1][2]) * 0.5)
    for sign in (-1.0, 1.0)
)

# 鸭翼（机头两侧的小前翼）：跟着加长后的机头前移，位置取在机头锥
# 刚开始变粗的那一段。太靠后会和主翼前缘连成一片，剪影糊掉。
_CANARD_SPAN = (
    (0.098, 0.610, 0.400, 0.011, 0.030),
    (0.255, 0.500, 0.370, 0.006, 0.038),
)

# 外倾垂尾站位：(y 高度, 前缘 z, 后缘 z, 半厚, 半展 x)
# 加高到 0.232、外倾到 0.198，后缘跟着机尾拉到 -0.470。垂尾是船尾视角下
# 唯一把剪影"立起来"的元素，矮了整架飞机就压扁成一条横线。
_FIN_SPAN = (
    (0.004, -0.110, -0.455, 0.026, 0.086),
    (0.086, -0.170, -0.470, 0.019, 0.126),
    (0.166, -0.240, -0.470, 0.012, 0.164),
    (0.232, -0.318, -0.455, 0.007, 0.198),
)


def _loft(rings, cap_start: bool = False, cap_end: bool = False) -> MeshData:
    """把一串等长截面环缝成管道；每段各自算法线（硬边棱面）。"""
    tris = []
    n = len(rings[0])
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            tris.append((a[i], a[j], b[j]))
            tris.append((a[i], b[j], b[i]))
    if cap_start:
        c = tuple(np.mean(np.asarray(rings[0], dtype=np.float64), axis=0))
        for i in range(n):
            tris.append((c, rings[0][i], rings[0][(i + 1) % n]))
    if cap_end:
        c = tuple(np.mean(np.asarray(rings[-1], dtype=np.float64), axis=0))
        for i in range(n):
            tris.append((c, rings[-1][(i + 1) % n], rings[-1][i]))
    return from_triangles(tris)


def _merge(meshes) -> MeshData:
    """把几块网格拼成一块（合并顶点/索引，省绘制调用）。"""
    meshes = [m for m in meshes if m.vertex_count]
    pos = np.concatenate([m.positions for m in meshes], axis=0)
    nor = np.concatenate([m.normals for m in meshes], axis=0)
    offs = np.cumsum([0] + [m.vertex_count for m in meshes[:-1]])
    idx = np.concatenate([m.indices + o for m, o in zip(meshes, offs)], axis=0)
    return MeshData(pos, nor, idx)


def _xform(mesh: MeshData, offset=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)) -> MeshData:
    pos = mesh.positions * np.array(scale, dtype="f4") + np.array(offset, dtype="f4")
    return MeshData(pos, mesh.normals, mesh.indices)


def _circle(cx: float, cy: float, z: float, r: float, seg: int = 10) -> list:
    return [(cx + r * math.cos(math.tau * i / seg),
             cy + r * math.sin(math.tau * i / seg), z) for i in range(seg)]


def _hull_top(z: float) -> float:
    """机身顶部高度（给背脊、座舱罩定位）。"""
    st = _HULL_STATIONS
    if z >= st[0][0]:
        return st[0][3] + st[0][2]
    for (z0, _, h0, y0), (z1, _, h1, y1) in zip(st, st[1:]):
        if z0 >= z >= z1:
            t = (z0 - z) / max(z0 - z1, 1e-9)
            return (y0 + h0) * (1.0 - t) + (y1 + h1) * t
    return st[-1][3] + st[-1][2]


def _wing_rings(sign: float, span) -> list:
    """每个展向站位一个 6 点翼型截面：前缘收薄、后缘收尖。"""
    rings = []
    for x, z_le, z_te, t, yc in span:
        chord = z_le - z_te
        rings.append([
            (sign * x, yc, z_le),
            (sign * x, yc + t, z_le - chord * 0.24),
            (sign * x, yc + t * 0.55, z_te + chord * 0.16),
            (sign * x, yc, z_te),
            (sign * x, yc - t * 0.55, z_te + chord * 0.16),
            (sign * x, yc - t, z_le - chord * 0.24),
        ])
    return rings


def _bar(points, r: float) -> MeshData:
    """沿一串点扫出细方条——用来做发光饰条。"""
    rings = []
    pts = [np.asarray(p, dtype=np.float64) for p in points]
    for i, c in enumerate(pts):
        prv = pts[max(i - 1, 0)]
        nxt = pts[min(i + 1, len(pts) - 1)]
        t = nxt - prv
        nt = float(np.linalg.norm(t))
        t = t / nt if nt > 1e-9 else np.array([0.0, 0.0, 1.0])
        up = np.array([0.0, 1.0, 0.0])
        if abs(float(np.dot(t, up))) > 0.9:
            up = np.array([1.0, 0.0, 0.0])
        s = np.cross(t, up)
        s = s / max(float(np.linalg.norm(s)), 1e-9)
        u = np.cross(s, t)
        rings.append([tuple(c + s * r + u * r), tuple(c - s * r + u * r),
                      tuple(c - s * r - u * r), tuple(c + s * r - u * r)])
    return _loft(rings, cap_start=True, cap_end=True)


def ship_parts() -> dict[str, MeshData]:
    """精细三角翼战机。机头朝 **+Z**（飞行方向），机腹朝 -Y。

    返回五块网格，分别用不同材质绘制：``hull`` 主装甲 / ``wing`` 翼面、
    短舱、垂尾与翼尖舱 / ``cockpit`` 座舱罩 / ``engine`` 尾喷口 /
    ``trim`` 发光饰条。
    """
    nx, ny = _NACELLE

    # ---- 机身：8 个站位放样 ----
    hull = _loft(
        [[(sx * w, sy * h + yc, z) for sx, sy in _HULL_SECTION]
         for z, w, h, yc in _HULL_STATIONS],
        cap_start=True, cap_end=True,
    )

    # ---- 背脊：机背上一条窄棱，打断顶部大平面 ----
    spine = []
    for z, w, h in ((0.500, 0.014, 0.010), (0.300, 0.026, 0.023),
                    (0.080, 0.031, 0.027), (-0.150, 0.025, 0.021),
                    (-0.380, 0.013, 0.011)):
        yb = _hull_top(z) - 0.008
        spine.append([(-w, yb, z), (0.0, yb + h, z), (w, yb, z)])
    hull = _merge([hull, _loft(spine, cap_start=True, cap_end=True)])

    # ---- 机身细节件：进气道 / 腹鳍 / 侧裙散热片 / 背部传感仓 ----
    greebles = []
    for sx in (-1.0, 1.0):
        greebles.append(_xform(box(0.030, 0.026, 0.140),
                               offset=(sx * 0.108, 0.016, 0.335)))
        greebles.append(_xform(box(0.024, 0.082, 0.108),
                               offset=(sx * 0.056, -0.086, -0.330)))
        # 侧裙散热片：机身两侧各三片薄板，船尾视角下是三道竖线
        for zz in (-0.020, -0.145, -0.270):
            greebles.append(_xform(box(0.010, 0.054, 0.021),
                                   offset=(sx * 0.126, -0.022, zz)))
    greebles.append(_xform(box(0.054, 0.018, 0.090),
                           offset=(0.0, _hull_top(-0.180) + 0.005, -0.180)))
    hull = _merge([hull, *greebles])

    # ---- 机翼：主翼 + 鸭翼 + 翼尖舱 + 垂尾 + 挂架 + 短舱 ----
    wing_parts = []
    for sign in (-1.0, 1.0):
        wing_parts.append(_loft(_wing_rings(sign, _WING_SPAN),
                                cap_start=True, cap_end=True))
        wing_parts.append(_loft(_wing_rings(sign, _CANARD_SPAN),
                                cap_start=True, cap_end=True))

        # 翼尖武器舱：翼尖挂一个纺锤短舱。剪影末端多一个凸起，
        # 一眼就能认出是"同一型飞机"，而不是一团三角。
        tip_x = sign * 0.652
        wing_parts.append(_loft([
            _circle(tip_x, -0.090, -0.242, 0.012, 8),
            _circle(tip_x, -0.094, -0.330, 0.016, 8),
            _circle(tip_x, -0.098, -0.420, 0.011, 8),
        ], cap_start=True, cap_end=True))

        # 外倾垂尾：两片向上外倾，从机翼后段拉起。
        # 船尾视角下这是唯一能把剪影"竖起来"的元素——没有它，
        # 整架飞机在屏幕上是压扁的一条横线。
        fin = []
        for y, z_le, z_te, th, xo in _FIN_SPAN:
            x = sign * xo
            fin.append([(x - th, y, z_le), (x + th, y, z_le),
                        (x + th, y, z_te), (x - th, y, z_te)])
        wing_parts.append(_loft(fin, cap_start=True, cap_end=True))

        # 挂架：从机翼后缘伸到短舱的一段短梁
        wing_parts.append(_loft([
            [(sign * 0.176, 0.026, -0.320), (sign * 0.176, -0.028, -0.320),
             (sign * 0.176, -0.028, -0.430), (sign * 0.176, 0.026, -0.430)],
            [(sign * (nx - 0.042), 0.024, -0.350),
             (sign * (nx - 0.042), -0.032, -0.350),
             (sign * (nx - 0.042), -0.032, -0.465),
             (sign * (nx - 0.042), 0.024, -0.465)],
        ], cap_start=True, cap_end=True))

        # 发动机短舱：尾端不封盖（封盖是一张正对相机的实心圆片，
        # 会把喷口内的炽热芯整个挡住，只剩一个灰盘子）
        wing_parts.append(_loft(
            [_circle(sign * nx, ny, z, r, 10) for z, r in
             ((-0.270, 0.052), (-0.360, 0.066), (-0.480, 0.061),
              (-0.560, 0.070))],
            cap_start=True, cap_end=False,
        ))
    wing = _merge(wing_parts)

    # ---- 座舱罩：带棱面的玻璃罩（不是椭球，棱线才有科技感）----
    canopy = []
    for z, w, h in ((0.500, 0.016, 0.004), (0.395, 0.044, 0.023),
                    (0.260, 0.058, 0.035), (0.130, 0.052, 0.031),
                    (0.040, 0.033, 0.018)):
        yb = _hull_top(z) - 0.006
        canopy.append([(-w, yb, z), (-w * 0.80, yb + h * 0.80, z),
                       (0.0, yb + h, z), (w * 0.80, yb + h * 0.80, z),
                       (w, yb, z)])
    cockpit = _loft(canopy, cap_start=True, cap_end=True)

    # ---- 尾喷口：开口喇叭（出口不封盖，露出内部炽热辉光）----
    noz = []
    for sign in (-1.0, 1.0):
        noz.append(_loft(
            [_circle(sign * nx, ny, -0.545, 0.032, 12),
             _circle(sign * nx, ny, -0.580, 0.040, 12),
             _circle(sign * nx, ny, -0.606, 0.048, 12),
             _circle(sign * nx, ny, -0.625, 0.055, 12)],
            cap_start=True, cap_end=False,
        ))
    engine = _merge(noz)

    # ---- 发光饰条：前缘 + 后缘 + 机身侧棱 + 垂尾后缘 + 进气环 + 背脊 ----
    # 后缘条是游戏视角下最关键的一条：相机在船尾正后方，只有后缘完整
    # 落在剪影上，一条亮线就能把三角翼的形状"钉"出来。
    trim_parts = []
    for sign in (-1.0, 1.0):
        le = [(sign * x, yc + 0.006, z_le + 0.006)
              for x, z_le, _, _, yc in _WING_SPAN]
        trim_parts.append(_bar(le, 0.0065))
        te = [(sign * x, yc - 0.005, z_te - 0.005)
              for x, _, z_te, _, yc in _WING_SPAN]
        trim_parts.append(_bar(te, 0.0078))
        flank = [(sign * w * 0.985, yc + 0.012, z)
                 for z, w, _, yc in _HULL_STATIONS[1:-1]]
        trim_parts.append(_bar(flank, 0.0055))
        # 垂尾前缘 + 后缘亮线：船尾视角下只有被点亮的边缘才读得出
        # "这里立着一片翼"，否则尾翼在暗背景里完全消失。
        fin_le = [(sign * (xo - 0.006), y + 0.004, z_le + 0.004)
                  for y, z_le, _, _, xo in _FIN_SPAN]
        trim_parts.append(_bar(fin_le, 0.0040))
        fin_te = [(sign * (xo + 0.006), y + 0.004, z_te - 0.004)
                  for y, _, z_te, _, xo in _FIN_SPAN]
        trim_parts.append(_bar(fin_te, 0.0040))
        # 进气环：短舱前段一圈发光环，正对相机时是一圈完整的圆
        trim_parts.append(_xform(torus(0.064, 0.005, 16, 5),
                                 offset=(sign * nx, ny, -0.286)))
    # 翼面分隔线：沿展向两段，与前缘平行、比边缘饰条暗一半。
    # 船尾视角下翼面是一大片纯黑，没有这条线就只是一块几何填充；
    # 有了它才读得出"翼上有装甲分块"，而不是一个剪影贴片。
    for sign in (-1.0, 1.0):
        for k in (0.30, 0.62, 0.86):
            ln = []
            for x, z_le, z_te, _, yc in _WING_SPAN[1:]:
                ln.append((sign * x, yc + 0.004,
                           z_le - (z_le - z_te) * k))
            trim_parts.append(_bar(ln, 0.0034))
    # 双三角的折点亮线：从内段站到外段站横跨一条，把"两段后掠角"这件事
    # 直接画出来。没有它，折点在暗色翼面上只是一个不可见的转折。
    for sign in (-1.0, 1.0):
        crank = []
        for x, z_le, z_te, t, yc in (_WING_SPAN[2], _WING_SPAN[3]):
            crank.append((sign * x, yc + t + 0.003, z_le - 0.014))
        trim_parts.append(_bar(crank, 0.0050))
    # 机背两条贯穿全长的发光导轨：从机尾两侧一路收向机头汇成一点。
    # 船尾视角下这是唯一能表达"机身有多长"的线索——否则整个机身
    # 在屏幕上只是一块没有纵深信息的暗色面积。
    for sign in (-1.0, 1.0):
        rail = []
        for z, k in ((0.060, 0.48), (0.240, 0.42), (0.430, 0.32),
                     (0.620, 0.21), (0.780, 0.10)):
            rail.append((sign * 0.132 * k, _hull_top(z) + 0.005, z))
        trim_parts.append(_bar(rail, 0.0055))
    # 尾锥一圈收口亮线：把机身末端"钉"住，不让它糊进背景
    trim_parts.append(_xform(torus(0.048, 0.0042, 14, 5),
                             offset=(0.0, -0.024, -0.532),
                             scale=(1.0, 0.34, 1.0)))
    trim = _merge(trim_parts)

    return {"hull": hull, "wing": wing, "cockpit": cockpit,
            "engine": engine, "trim": trim}


# ---------------------------------------------------------------- 简单多面体
def octahedron() -> MeshData:
    """八面体：无人机主体（棱角分明，转起来有硬科幻感）。"""
    V = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    F = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
         (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
    return from_triangles([[V[i] for i in f] for f in F])


def box(sx: float = 1.0, sy: float = 1.0, sz: float = 1.0) -> MeshData:
    V = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
         (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    V = [(x * sx * 0.5, y * sy * 0.5, z * sz * 0.5) for x, y, z in V]
    F = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
         (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
         (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    return from_triangles([[V[i] for i in f] for f in F])


def ship_trail_cone() -> MeshData:
    """尾焰：从原点向 -Z 张开的圆锥。"""
    ring = [(0.55 * math.cos(a), 0.55 * math.sin(a), -1.0)
            for a in (math.tau * i / 8 for i in range(8))]
    tris = []
    for i in range(8):
        a, b = ring[i], ring[(i + 1) % 8]
        tris.append(((0.0, 0.0, 0.0), a, b))
    return from_triangles(tris)

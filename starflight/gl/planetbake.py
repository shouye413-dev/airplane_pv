"""巨行星表面反照率贴图：启动时在 CPU 上烘焙一次，之后每帧只采样。

为什么不在着色器里继续算
------------------------
原来的星球表面是 3 个八度的 fbm + 三层正弦条带，全在片元着色器里跑。
球只占屏幕一小块时够用，但球放大到 768px 直径后，一条纬向带就有 40~80 像素高，
3 个八度撑不起这个尺度——只能靠加八度，而实测 5 个八度每帧多 6ms，
占当时整帧 10.4ms 的 58%，纯属浪费。

改成"烘焙一次、贴图采样"：2048x1024 的等距圆柱（equirectangular）反照率图，
启动时用 numpy 算一遍（约 430ms），之后每帧只有一次纹理采样 + mipmap。

为什么用 cv2.resize 而不是逐像素三线性
--------------------------------------
逐像素 3D 值噪声要走 fancy-index 三线性插值，2048x1024 上 6 个八度要 1.5 秒。
换成"小格点随机场 + cv2.resize 双线性上采样"，数学上等价于双线性插值，
但 cv2 是 SIMD 实现，同样 6 个八度只要 128ms，快 3 倍。

经度接缝
--------
等距圆柱的 u=0 和 u=1 是同一条经线，噪声场必须在 u 方向首尾相接，
否则球面上会出现一条竖直的接缝。``_lat_wrap`` 生成 (cv+1, cu) 后把第 0 列
复制到末尾，上采样时双线性插值自然跨过边界。
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# 默认贴图尺寸。2048 宽在 768px 球面上约 2.6 像素/纹素，
# 加上 mipmap 后远处也不会闪。
BAKE_W = 2048
BAKE_H = 1024


def _lat_wrap(rng: np.random.Generator, cv: int, cu: int) -> np.ndarray:
    """生成 (cv+1, cu) 的随机格点场，并在 u 方向首尾相接。

    多出来的那一行/一列是给双线性插值留的边界样本：
    最后一行等于第一行，插值到 u=1 时正好回到 u=0 的值。
    """
    g = rng.random((cv + 1, cu), dtype="f4")
    return np.hstack([g, g[:, :1]])


def _up(g: np.ndarray, h: int, w: int) -> np.ndarray:
    """把格点场上采样到 (h, w)。INTER_LINEAR 就是双线性。"""
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)


def _fbm(rng: np.random.Generator, h: int, w: int,
         cv: int, cu: int, octaves: int, gain: float = 0.5) -> np.ndarray:
    """分形噪声：每加一个八度，格点密度翻倍、振幅减半。"""
    out = np.zeros((h, w), dtype="f4")
    amp = 1.0
    norm = 0.0
    for _ in range(octaves):
        out += amp * _up(_lat_wrap(rng, int(cv), int(cu)), h, w)
        norm += amp
        amp *= gain
        cv *= 2
        cu *= 2
    out /= norm
    return out


def bake_albedo(width: int = BAKE_W, height: int = BAKE_H,
                seed: int = 7) -> np.ndarray:
    """烘焙一张气态巨行星的反照率贴图。

    返回 ``(height, width, 3)`` 的 ``uint8`` 数组，**通道顺序是 RGB**
    （moderngl 的 ``Texture`` 按传入字节序解释，这里直接给 RGB，
    省掉一次翻转；``_planet_color`` 里所有常量也按 RGB 写）。

    结构：
    - 三层纬向条带（频率 9 / 23 / 61），每层相位被低频噪声扰动，
      单层正弦会读成斑马纹，三层加权 + 柔边才是气态行星的带；
    - 一层 5 八度的细节噪声做整体明暗，让带内部有絮状纹理；
    - 少量高层亮带（``cap``），对应真实气态行星顶部那几条细白带；
    - 一条明显的涡旋风暴，给球面一个可辨识的地标。
    """
    h, w = int(height), int(width)
    rng = np.random.default_rng(seed)

    # 三层不同尺度的扰动场。格点数按"这条带在球面上能看清多少细节"定：
    # warp 管大尺度弯曲（带要起伏），w2 管中尺度折皱，detail 管絮状纹理。
    warp = _fbm(rng, h, w, 6, 12, 4) - 0.5
    w2 = _fbm(rng, h, w, 14, 28, 4) - 0.5
    detail = _fbm(rng, h, w, 40, 80, 5)

    # 经度方向的独立结构。只有纬向条带的球，绕极轴转起来屏幕上一片
    # 不变——每条经线上的花纹都长一个样，转多少度都看不出来。所以这里
    # 必须叠一层"只随经度变化"的场：让条带的相位沿经度起伏、再撒几团
    # 卵形风暴当可辨识地标，自转才有参照物。
    lon = (np.linspace(0.0, 1.0, w, dtype="f4")[None, :] - 0.5) * (2.0 * math.pi)
    latg = np.linspace(-0.5, 0.5, h, dtype="f4")[:, None]

    # 低频经度扰动（3~5 个波），叠加到条带相位上，让带沿经度起伏。
    lon_warp = (np.sin(lon * 3.0 + 0.7) * 0.34
                + np.sin(lon * 5.0 - 1.9) * 0.22
                + np.sin(lon * 8.0 + 2.6) * 0.12)
    warp = warp + lon_warp * 0.55

    # 卵形风暴：几团高斯斑，纬度/经度/尺度都不同，边缘用湍流打碎。
    storms = np.zeros((h, w), dtype="f4")
    storm_specs = [
        # (经度, 纬度, 经向半宽, 纬向半宽, 强度)
        (0.18, 0.16, 0.085, 0.052, 1.00),
        (0.55, -0.22, 0.055, 0.075, 0.85),
        (0.79, 0.34, 0.070, 0.040, 0.70),
        (0.36, -0.05, 0.040, 0.030, 0.55),
    ]
    for lu, lv, su, sv, amp in storm_specs:
        du = np.abs(((lon / (2.0 * math.pi) + 0.5) - lu + 0.5) % 1.0 - 0.5)
        dv = np.abs(latg - lv)
        g = np.exp(-((du / su) ** 2 + (dv / sv) ** 2) * 2.2)
        storms = np.maximum(storms, g * amp)
    storms *= 0.55 + 0.75 * detail

    # 纬度坐标：等距圆柱的 v 是线性纬度，转成 -pi/2..pi/2 后取正弦，
    # 这样条带在球面上的间距是均匀的（直接用 v 会让两极压缩）。
    lat = (np.linspace(0.0, 1.0, h, dtype="f4")[:, None] - 0.5) * math.pi

    b1 = np.sin((lat + warp * 0.30) * 9.0) * 0.5 + 0.5
    b2 = np.sin((lat + warp * 0.55 + w2 * 0.18) * 23.0) * 0.5 + 0.5
    b3 = np.sin((lat + warp * 0.90 + w2 * 0.35 + detail * 0.20) * 61.0) * 0.5 + 0.5

    bands = b1 * 0.50 + b2 * 0.31 + b3 * 0.19
    # 拉对比：不加这一步，三层平均下来全是 0.5 附近，球面读成一片糊。
    bands = np.clip(bands * 1.06 - 0.03, 0.0, 1.0)

    # 配色：暖褐带 + 深褐带。用 RGB 写，和 PALETTE 的 BGR 无关。
    a = np.array([0.62, 0.42, 0.26], dtype="f4")
    b = np.array([0.17, 0.13, 0.14], dtype="f4")
    img = b + (a - b) * bands[..., None]

    # 风暴：亮心 + 暗环。比例压在 0.5 以内，别让斑点盖过条带。
    core = np.clip(storms, 0.0, 1.0)[..., None]
    ring = np.clip(storms * 1.9 - 0.55, 0.0, 1.0)[..., None] * (1.0 - core) * 2.2
    img = img * (1.0 + core * 0.85 - ring * 0.42)
    img = np.clip(img, 0.0, 1.6)

    # 细节噪声调制整体明暗：让带内部有絮状起伏，而不是干净的正弦渐变。
    img *= (0.72 + 0.56 * detail)[..., None]

    # 高层亮带：b2 和 b1 同时在高位时才亮，避免出现规则的白线。
    cap = np.clip((b2 - 0.55) / 0.35, 0.0, 1.0) * np.clip((b1 - 0.35) / 0.40, 0.0, 1.0)
    img = img * (1.0 - cap[..., None] * 0.55) + (a * 1.35 + 0.05) * (cap[..., None] * 0.55)

    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)

"""文字渲染：PIL 渲染中文 → 缓存为 BGR 贴图 → OpenCV 混合贴图。

OpenCV 的 ``putText`` 不支持中文（会显示成 ????），所以所有文字都先用
Pillow 用系统字体渲染成带 alpha 的贴图，按 (文本, 字号, 颜色, 粗细) 缓存，
之后每帧只是 ``alpha blend``，几乎零成本。
"""

from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 优先用清晰的无衬线中文字体
_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
)


def find_font() -> str | None:
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


_FONT_PATH = find_font()
_font_cache: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}
_text_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    f = _font_cache.get(key)
    if f is None:
        path = _FONT_PATH
        if bold and path and path.endswith("msyh.ttc"):
            bold_path = r"C:\Windows\Fonts\msyhbd.ttc"
            if os.path.exists(bold_path):
                path = bold_path
        try:
            f = ImageFont.truetype(path, size) if path else ImageFont.load_default()
        except Exception:
            f = ImageFont.load_default()
        _font_cache[key] = f
    return f


def render_text(
    text: str,
    size: int = 28,
    color: tuple[int, int, int] = (245, 245, 245),
    bold: bool = True,
    alpha: float = 1.0,
    spacing: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """渲染文字，返回 (BGR 图, alpha 蒙版)。结果按参数缓存。

    **alpha 不参与缓存键**：贴图一律按不透明度 1.0 渲染，透明度在 :func:`blit`
    里乘到蒙版上。早先把 alpha 塞进键里，导致呼吸闪烁的文字每帧一个新键，
    缓存迅速撑满 512 条后整体清空、每帧用 PIL 重渲所有文字（实测 draw_title
    从 20.7ms 降到 2ms 级别）。
    """
    key = (text, size, tuple(color), bold, spacing)
    cached = _text_cache.get(key)
    if cached is not None:
        return cached

    font = _font(size, bold)
    # 先用透明画布量出尺寸
    tmp = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    try:
        bbox = d.multiline_textbbox((0, 0), text, font=font, spacing=spacing)
    except Exception:
        bbox = (0, 0, size * max(1, len(text)) // 2, size)
    w = max(1, bbox[2] - bbox[0] + 6)
    h = max(1, bbox[3] - bbox[1] + 6)

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    a = 255
    d.multiline_text(
        (3 - bbox[0], 3 - bbox[1]),
        text,
        font=font,
        fill=(int(color[2]), int(color[1]), int(color[0]), a),
        spacing=spacing,
    )
    arr = np.array(img)  # RGBA（PIL 输出是 RGB 顺序）
    # PIL 得到的是 RGB，而下游全部按 BGR 使用，这里必须换回来，
    # 否则所有文字的红蓝通道会互换（红色变蓝、青色变金）。
    bgr = np.ascontiguousarray(arr[:, :, 2::-1])
    mask = np.ascontiguousarray(arr[:, :, 3])
    _text_cache[key] = (bgr, mask)
    if len(_text_cache) > 512:
        _text_cache.clear()
        _text_cache[key] = (bgr, mask)
    return bgr, mask


def blit(
    dst: np.ndarray,
    text: str,
    x: float,
    y: float,
    size: int = 28,
    color: tuple[int, int, int] = (245, 245, 245),
    alpha: float = 1.0,
    anchor: str = "lt",
    bold: bool = True,
    spacing: int = 4,
) -> tuple[int, int]:
    """把文字贴到 dst 上（原地）。anchor: lt/ct/rt/lc/cc/rc/lb/cb/rb。"""
    bgr, mask = render_text(text, size, color, bold, alpha, spacing)
    h, w = bgr.shape[:2]
    ax, ay = anchor[0], anchor[1] if len(anchor) > 1 else "t"
    if ax == "c":
        px = int(round(x - w / 2))
    elif ax == "r":
        px = int(round(x - w))
    else:
        px = int(round(x))
    if ay == "c":
        py = int(round(y - h / 2))
    elif ay == "b":
        py = int(round(y - h))
    else:
        py = int(round(y))

    H, W = dst.shape[:2]
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(W, px + w), min(H, py + h)
    if x0 >= x1 or y0 >= y1:
        return w, h
    sx0, sy0 = x0 - px, y0 - py
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    a = 1.0 if alpha >= 1.0 else (0.0 if alpha <= 0.0 else float(alpha))
    _blend(dst, bgr, mask, x0, y0, x1, y1, sx0, sy0, sx1, sy1, a)
    return w, h


def _blend(
    dst: np.ndarray,
    bgr: np.ndarray,
    mask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    sx0: int,
    sy0: int,
    sx1: int,
    sy1: int,
    a: float,
) -> None:
    """把贴图的一块按蒙版混合进 dst。

    用 ``cv2.multiply(scale=1/255)`` 走 uint8 查表，而不是 ``astype(float32)``
    全区域浮点运算：110x520 的文字块实测 2.47ms → 0.14ms（18 倍），
    两者最大色差 1 级（肉眼不可见）。
    """
    sub_mask = mask[sy0:sy1, sx0:sx1]
    if a < 1.0:
        sub_mask = cv2.multiply(sub_mask, a)
    m3 = cv2.cvtColor(sub_mask, cv2.COLOR_GRAY2BGR)
    roi = dst[y0:y1, x0:x1]
    inv = cv2.bitwise_not(m3)
    sub = bgr[sy0:sy1, sx0:sx1]
    # roi*(1-m) + sub*m，全部 uint8 查表
    out = cv2.multiply(roi, inv, scale=1.0 / 255.0)
    cv2.add(out, cv2.multiply(sub, m3, scale=1.0 / 255.0), dst=out)
    np.copyto(roi, out)


def text_size(text: str, size: int = 28, bold: bool = True, spacing: int = 4) -> tuple[int, int]:
    bgr, _ = render_text(text, size, (255, 255, 255), bold, 1.0, spacing)
    return bgr.shape[1], bgr.shape[0]


def measure_width(text: str, size: int = 28, bold: bool = True) -> int:
    return text_size(text, size, bold)[0]


_glow_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


def _glow_sprite(
    text: str,
    size: int,
    color: tuple[int, int, int],
    bold: bool,
    glow: float,
    spacing: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """生成一次性的"发光底片"：把蒙版模糊膨胀成光晕，颜色取 0.55 倍。

    早先的做法是对同一段文字 blit 7 次（6 个偏移 + 本体），72px 标题要 8ms。
    改成预烘焙一张光晕贴图后，每帧只多一次 blit，实测 8ms → 1.3ms。

    返回 ``(光晕 BGR, 光晕蒙版, pad)``。**光晕贴图比字形贴图每边大 pad 像素**，
    画的时候要往左上各挪 pad 才能和字形对齐（:func:`draw_glow_text` 负责）。
    """
    key = (text, size, tuple(color), bold, round(glow, 2), spacing)
    got = _glow_cache.get(key)
    if got is not None:
        return got

    bgr, mask = render_text(text, size, color, bold, 1.0, spacing)
    # 蒙版必须先向外补边再模糊：高斯核会取到画布外，不补边就被硬切在边界上，
    # 光晕变成一个紧贴字形外框的矩形亮块（96px 的倒计时数字最明显）。
    # sigma 取 size 的 10%，3 sigma 之外基本归零，所以 pad = 3·sigma。
    sigma = max(1.0, size * 0.10)
    pad = max(2, int(round(sigma * 3.0)))
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    halo_mask = cv2.GaussianBlur(padded, (0, 0), sigma)
    halo_mask = np.clip(halo_mask.astype(np.float32) * glow, 0, 255).astype(np.uint8)
    halo_color = tuple(int(c * 0.55) for c in color)
    halo_bgr = np.empty((halo_mask.shape[0], halo_mask.shape[1], 3), np.uint8)
    halo_bgr[:] = halo_color
    got = (halo_bgr, halo_mask, pad)
    _glow_cache[key] = got
    if len(_glow_cache) > 256:
        _glow_cache.clear()
        _glow_cache[key] = got
    return got


def _blit_sprite(
    dst: np.ndarray,
    bgr: np.ndarray,
    mask: np.ndarray,
    x: float,
    y: float,
    alpha: float,
    anchor: str,
) -> None:
    """把已烘焙的 (BGR, mask) 贴图按 anchor 混合到 dst（alpha 在蒙版上乘）。"""
    h, w = bgr.shape[:2]
    ax = anchor[0]
    ay = anchor[1] if len(anchor) > 1 else "t"
    if ax == "c":
        px = int(round(x - w / 2))
    elif ax == "r":
        px = int(round(x - w))
    else:
        px = int(round(x))
    if ay == "c":
        py = int(round(y - h / 2))
    elif ay == "b":
        py = int(round(y - h))
    else:
        py = int(round(y))

    H, W = dst.shape[:2]
    x0, y0 = max(0, px), max(0, py)
    x1, y1 = min(W, px + w), min(H, py + h)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - px, y0 - py
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    a = 1.0 if alpha >= 1.0 else (0.0 if alpha <= 0.0 else float(alpha))
    _blend(dst, bgr, mask, x0, y0, x1, y1, sx0, sy0, sx1, sy1, a)


def draw_glow_text(
    dst: np.ndarray,
    text: str,
    x: float,
    y: float,
    size: int = 28,
    color: tuple[int, int, int] = (255, 240, 80),
    alpha: float = 1.0,
    anchor: str = "lt",
    glow: float = 0.45,
) -> None:
    """带"发光"的文字：先叠一层烘焙好的光晕，再叠本体（共 2 次 blit）。"""
    if glow <= 0.01:
        blit(dst, text, x, y, size, color, alpha, anchor)
        return
    halo_bgr, halo_mask, pad = _glow_sprite(text, size, color, True, glow, 4)
    # 光晕比字形大一圈，锚点得先换算到字形左上角，再各边退 pad。
    gw, gh = text_size(text, size, True)
    ax = anchor[0]
    ay = anchor[1] if len(anchor) > 1 else "t"
    gx = x - gw / 2 if ax == "c" else (x - gw if ax == "r" else x)
    gy = y - gh / 2 if ay == "c" else (y - gh if ay == "b" else y)
    _blit_sprite(dst, halo_bgr, halo_mask, gx - pad, gy - pad, alpha, "lt")
    _blit_sprite(dst, *render_text(text, size, color, True, 1.0, 4), gx, gy, alpha, "lt")


def clear_cache() -> None:
    _text_cache.clear()

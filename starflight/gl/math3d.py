"""3D 数学：列向量约定的 4x4 矩阵（p' = M @ p）。

与 OpenGL 一致：矩阵按 C 顺序（行优先存储的 numpy 数组）直接上传，
着色器里按列主序解释。已验证：`prog['u_mvp'].write(mat.tobytes())` 正确。
"""

from __future__ import annotations

import math

import numpy as np

Vec3 = np.ndarray


def vec3(x: float, y: float, z: float) -> Vec3:
    return np.array([x, y, z], dtype=np.float64)


def normalize(v: Vec3) -> Vec3:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.zeros(3)


def identity() -> np.ndarray:
    return np.eye(4, dtype=np.float64)


def perspective(fovy_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    """标准 OpenGL 透视矩阵，深度范围 [-1, 1]。"""
    f = 1.0 / math.tan(fovy_rad * 0.5)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye: Vec3, target: Vec3, up: Vec3) -> np.ndarray:
    """右手系视图矩阵：相机看向 -Z。"""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = normalize(target - eye)
    s = normalize(np.cross(f, up))
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(s @ eye)
    m[1, 3] = -float(u @ eye)
    m[2, 3] = float(f @ eye)
    return m


def translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def scale(x: float, y: float | None = None, z: float | None = None) -> np.ndarray:
    if y is None:
        y = x
    if z is None:
        z = x
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = x
    m[1, 1] = y
    m[2, 2] = z
    return m


def rotate_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4, dtype=np.float64)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def rotate_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def rotate_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4, dtype=np.float64)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def mat_mul(*mats: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    for m in mats:
        out = out @ m
    return out


def normal_matrix(model: np.ndarray) -> np.ndarray:
    """法线矩阵 = 模型矩阵左上 3x3 的逆转置。"""
    m3 = np.asarray(model, dtype=np.float64)[:3, :3]
    try:
        return np.linalg.inv(m3).T
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=np.float64)


def fovy_from_focal(focal_px: float, height_px: float) -> float:
    """由"像素焦距"反推垂直视场角。"""
    return 2.0 * math.atan(height_px * 0.5 / max(focal_px, 1e-6))


def project_point(world: Vec3, view_proj: np.ndarray, width: int, height: int):
    """世界坐标 → 屏幕像素（左上原点）。返回 (sx, sy, depth) 或 None（在相机后方）。"""
    p = np.array([world[0], world[1], world[2], 1.0], dtype=np.float64)
    clip = view_proj @ p
    if clip[3] <= 1e-6:
        return None
    ndc = clip[:3] / clip[3]
    sx = (ndc[0] * 0.5 + 0.5) * width
    sy = (1.0 - (ndc[1] * 0.5 + 0.5)) * height
    return float(sx), float(sy), float(clip[3])


def to_f32(m: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(m, dtype="f4")

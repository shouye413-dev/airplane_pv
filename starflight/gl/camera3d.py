"""追尾视角的 3D 相机。

相机在飞船后上方，视线略微向下前方；横向/纵向**部分跟随**飞船位移，
这样飞船在画面里会移动，同时背景有视差感（完全跟随会让飞船钉死在屏幕中心，
失去"操作飞船"的直观反馈）。
"""

from __future__ import annotations

import math

import numpy as np

from ..config import (
    CAM_BACK,
    CAM_FOLLOW_X,
    CAM_FOLLOW_Y,
    CAM_HEIGHT,
    CAM_LOOK_AHEAD,
    CAM_LOOK_Y,
    DESIGN_H,
    DESIGN_W,
    FOVY,
    RAIL_Z,
)
from . import math3d


class Camera3D:
    """位置由飞船状态驱动的透视相机。"""

    def __init__(
        self,
        back: float = CAM_BACK,
        height: float = CAM_HEIGHT,
        follow_x: float = CAM_FOLLOW_X,
        follow_y: float = CAM_FOLLOW_Y,
        fovy: float = FOVY,
        near: float = 0.06,
        far: float = 140.0,
    ) -> None:
        self.back = back
        self.height = height
        self.follow_x = follow_x
        self.follow_y = follow_y
        self.fovy = fovy
        self._fovy_base = fovy
        self.near = near
        self.far = far

        self.eye = math3d.vec3(0.0, height, RAIL_Z + back)
        self.target = math3d.vec3(0.0, CAM_LOOK_Y, RAIL_Z - CAM_LOOK_AHEAD)
        self.up = math3d.vec3(0.0, 1.0, 0.0)

        self.view = math3d.identity()
        self.proj = math3d.identity()
        self.view_proj = math3d.identity()
        self._inv_view_proj = math3d.identity()

        # 平滑跟随用的当前偏移（避免相机抖动被放大）
        self._fx = 0.0
        self._fy = 0.0

    # ---------------------------------------------------------------- 更新
    # 爆发加速时把 FOV 拉开：相机不动、视锥变宽，画面四周的星点和气流
    # 同时向外加速扩散，这是"速度"最直接的读法。硬性封顶 9 度——再宽
    # 下去船体在屏幕上明显缩小，读成"镜头拉远"而不是"我在冲"。
    BOOST_FOV_GAIN = 9.0

    def follow(self, ship_x: float, ship_y: float, dt: float,
               boost: float = 0.0) -> None:
        """按飞船位置更新相机。dt 用于平滑（传 0 表示瞬间到位）。

        ``boost`` 0..1：爆发加速强度，只影响视场角。
        """
        if boost > 0.0:
            self.fovy = self._fovy_base + math.radians(self.BOOST_FOV_GAIN) * min(1.0, boost)
        else:
            self.fovy = self._fovy_base
        tx = ship_x * self.follow_x
        ty = ship_y * self.follow_y
        if dt > 0.0:
            k = min(1.0, dt * 7.5)
            self._fx += (tx - self._fx) * k
            self._fy += (ty - self._fy) * k
        else:
            self._fx, self._fy = tx, ty

        self.eye = math3d.vec3(self._fx, self.height + self._fy, RAIL_Z + self.back)
        self.target = math3d.vec3(
            self._fx * 0.72,
            CAM_LOOK_Y + self._fy * 0.55,
            RAIL_Z - CAM_LOOK_AHEAD,
        )
        self.rebuild()

    def rebuild(self) -> None:
        self.view = math3d.look_at(self.eye, self.target, self.up)
        aspect = DESIGN_W / max(DESIGN_H, 1)
        self.proj = math3d.perspective(self.fovy, aspect, self.near, self.far)
        self.view_proj = self.proj @ self.view
        self._inv_view_proj = np.linalg.inv(self.view_proj)

    # ---------------------------------------------------------------- 查询
    @property
    def inv_view_proj(self) -> np.ndarray:
        return self._inv_view_proj

    def project(self, x: float, y: float, z: float):
        """世界坐标 → (屏幕x, 屏幕y, 深度)。相机后方返回 None。"""
        return math3d.project_point((x, y, z), self.view_proj, DESIGN_W, DESIGN_H)

    def screen_radius(self, x: float, y: float, z: float, r: float) -> float:
        """世界半径 → 屏幕像素半径（在给定点上）。"""
        p = self.project(x, y, z)
        if p is None:
            return 0.0
        # 视锥在深度 w 处的半高像素数 = (H/2) / tan(fovy/2) / w
        focal_px = (DESIGN_H * 0.5) / math.tan(self.fovy * 0.5)
        w = max(p[2], 1e-3)
        return r * focal_px / w

    def unproject_to_plane(self, sx: float, sy: float, plane_z: float = RAIL_Z):
        """屏幕坐标 → 世界坐标（投到 z=plane_z 的水平平面上）。

        用于把"手的屏幕位置"翻译成飞船的世界目标点。相机后方或射线与平面
        不相交时返回 None。
        """
        # NDC（注意屏幕 y 向下，NDC y 向上）
        nx = (sx / max(DESIGN_W, 1)) * 2.0 - 1.0
        ny = 1.0 - (sy / max(DESIGN_H, 1)) * 2.0
        inv = self._inv_view_proj
        near_p = inv @ np.array([nx, ny, -1.0, 1.0])
        far_p = inv @ np.array([nx, ny, 1.0, 1.0])
        if abs(near_p[3]) < 1e-9 or abs(far_p[3]) < 1e-9:
            return None
        near_p = near_p[:3] / near_p[3]
        far_p = far_p[:3] / far_p[3]
        d = far_p - near_p
        if abs(d[2]) < 1e-9:
            return None
        t = (plane_z - near_p[2]) / d[2]
        if t <= 0.0:
            return None
        hit = near_p + d * t
        return float(hit[0]), float(hit[1]), float(hit[2])

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """相机的右/上/前方向（世界空间）。"""
        f = math3d.normalize(self.target - self.eye)
        r = math3d.normalize(np.cross(f, self.up))
        u = np.cross(r, f)
        return r, u, f

"""MediaPipe 手部追踪（后台线程）。

**中文用户名兼容**
MediaPipe 的 ``solution_base.py`` 用 ``os.path.abspath(__file__)`` 拼出资源根目录，
再用相对路径 ``mediapipe/modules/hand_landmark/*.binarypb`` 交给 C++ 加载。
Windows 下 Python 的 ``__file__`` 是 UTF-8，而 C++ 侧按 ANSI/GBK 打开文件，
所以只要安装路径含中文（例如 ``C:\\Users\\刘豪\\...``），加载就必然失败：
``FileNotFoundError: ... hand_landmark_tracking_cpu.binarypb``。

本模块的解法：检测到非 ASCII 安装路径时，在项目内建一个 **ASCII 目录 junction**
（``mklink /J``，无需管理员权限），让 ``mediapipe.__file__`` 变成纯 ASCII 路径，
然后重新导入。junction 失败则依次退化为目录符号链接、复制整个包。
整个过程对上层透明，并且只在首次需要时执行一次。
"""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from ..config import MP_SHIM_DIR

_REQUIRED_ASSET = os.path.join("modules", "hand_landmark", "hand_landmark_tracking_cpu.binarypb")


# ---------------------------------------------------------------- 环境自愈
def _is_ascii_path(path: str) -> bool:
    try:
        path.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _assets_ok(mp_file: str) -> bool:
    root = os.path.dirname(os.path.abspath(mp_file))
    return os.path.exists(os.path.join(root, _REQUIRED_ASSET))


def _make_junction(link: str, target: str) -> bool:
    """创建 Windows 目录 junction（不需要管理员权限）。"""
    if os.path.exists(link):
        # 已存在：确认指向正确目标
        try:
            return os.path.samefile(link, target)
        except OSError:
            return False
    os.makedirs(os.path.dirname(link), exist_ok=True)
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", link, target],
            capture_output=True,
            text=True,
            creationflags=flags,
            timeout=20,
        )
        return proc.returncode == 0 and os.path.isdir(link)
    except Exception:
        return False


def _make_symlink(link: str, target: str) -> bool:
    try:
        if not os.path.exists(link):
            os.symlink(target, link, target_is_directory=True)
        return os.path.isdir(link)
    except Exception:
        return False


def _find_spec_file() -> str:
    """不导入 mediapipe 的前提下，问 import 系统"它会在哪里"。

    必须用 importlib.util.find_spec 而不是 import：C++ 扩展模块一旦被加载就
    无法卸载，重复 ``import mediapipe`` 会抛
    ``generic_type: type "Image" is already registered!``。
    所以路径判定必须发生在**第一次真正导入之前**。
    """
    try:
        from importlib.util import find_spec

        spec = find_spec("mediapipe")
        if spec is None:
            return ""
        origin = spec.origin or ""
        if origin and os.path.basename(origin) == "__init__.py":
            return os.path.dirname(origin)
        # 命名空间包等退化情形
        for loc in spec.submodule_search_locations or []:
            return loc
    except Exception:
        return ""
    return ""


def _prepare_mediapipe() -> None:
    """在**首次导入之前**把 mediapipe 的搜索路径指向纯 ASCII 影子目录。

    背景：MediaPipe 的 C++ 层用 ANSI 接口打开 ``.binarypb`` 资源，只要安装路径
    含非 ASCII 字符（中文用户名），加载就必然失败。解法是在项目内建一个 ASCII
    目录 junction 指向真实包目录，并把它插到 ``sys.path`` 最前面，让
    ``mediapipe.__file__`` 变成 ASCII 路径。

    本函数可重复调用；已就绪时立即返回。
    """
    if getattr(_prepare_mediapipe, "_done", False):
        return

    real_dir = _find_spec_file()
    if not real_dir:
        _prepare_mediapipe._done = True  # 没装 mediapipe，交给上层报错
        return

    if _is_ascii_path(real_dir) and _assets_ok(os.path.join(real_dir, "__init__.py")):
        _prepare_mediapipe._done = True
        return  # 安装路径安全，直接可用

    link = os.path.join(MP_SHIM_DIR, "mediapipe")
    ok = _make_junction(link, real_dir) or _make_symlink(link, real_dir)
    if not ok:
        # 最后兜底：整包复制（约 100 MB，只在极端环境触发一次）
        try:
            os.makedirs(MP_SHIM_DIR, exist_ok=True)
            if os.path.isdir(link):
                shutil.rmtree(link, ignore_errors=True)
            shutil.copytree(real_dir, link, dirs_exist_ok=True)
            ok = os.path.isdir(link)
        except Exception:
            ok = False

    if ok:
        while MP_SHIM_DIR in sys.path:
            sys.path.remove(MP_SHIM_DIR)
        sys.path.insert(0, MP_SHIM_DIR)
        importlib.invalidate_caches()

    _prepare_mediapipe._done = True


# ---------------------------------------------------------------- 数据结构
@dataclass
class HandFrame:
    """一帧手部追踪结果（归一化坐标，原点左上角）。"""

    present: bool = False
    landmarks: np.ndarray | None = None   # (21, 3) 归一化坐标
    handedness: str = ""                  # "Left" / "Right"
    score: float = 0.0
    timestamp: float = 0.0
    frame_id: int = 0

    @property
    def age(self) -> float:
        return time.perf_counter() - self.timestamp if self.timestamp else 1e9


# ---------------------------------------------------------------- 追踪器
class HandTracker:
    """MediaPipe Hands 的后台线程封装。"""

    def __init__(
        self,
        max_hands: int = 1,
        model_complexity: int = 0,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.max_hands = int(max_hands)
        self.model_complexity = int(model_complexity)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)

        self.available = False
        self.last_error: str | None = None
        self._hands = None
        self._mp = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._stop_evt = threading.Event()

        self._lock = threading.Lock()
        self._result = HandFrame()
        self._pending: tuple[np.ndarray, int] | None = None
        self._frame_id = 0

        self.infer_fps = 0.0

    # ------------------------------------------------------------ 生命周期
    def start(self) -> bool:
        if not self._init_model():
            return False
        self._running = True
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="hand-tracker", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._running = False
        self._stop_evt.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)
        self._thread = None
        hands, self._hands = self._hands, None
        if hands is not None:
            try:
                hands.close()
            except Exception:
                pass

    def _init_model(self) -> bool:
        try:
            _prepare_mediapipe()
            import mediapipe as mp

            self._mp = mp
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                model_complexity=self.model_complexity,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self.available = True
            self.last_error = None
            return True
        except Exception as exc:
            self.available = False
            self.last_error = f"MediaPipe 初始化失败: {exc}"
            return False

    # ------------------------------------------------------------ 投递帧
    def submit(self, frame: np.ndarray, frame_id: int) -> None:
        """投递一帧 BGR 图像（非阻塞，只保留最新）。"""
        if not self.available:
            return
        with self._lock:
            self._pending = (frame, frame_id)

    # ------------------------------------------------------------ 读取结果
    def latest(self) -> HandFrame:
        with self._lock:
            r = self._result
            return HandFrame(
                present=r.present,
                landmarks=None if r.landmarks is None else r.landmarks.copy(),
                handedness=r.handedness,
                score=r.score,
                timestamp=r.timestamp,
                frame_id=r.frame_id,
            )

    # ------------------------------------------------------------ 线程体
    def _loop(self) -> None:
        import cv2

        prev_t = time.perf_counter()
        while self._running:
            with self._lock:
                item, self._pending = self._pending, None
            if item is None:
                self._stop_evt.wait(0.004)
                continue

            frame, frame_id = item
            hands = self._hands
            if hands is None:
                break
            try:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                res = hands.process(rgb)
            except Exception as exc:  # pragma: no cover
                self.last_error = f"推理失败: {exc}"
                self._stop_evt.wait(0.05)
                continue

            out = HandFrame(timestamp=time.perf_counter(), frame_id=frame_id)
            if res.multi_hand_landmarks:
                lm = res.multi_hand_landmarks[0]
                pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
                out.present = True
                out.landmarks = pts
                if res.multi_handedness:
                    h = res.multi_handedness[0].classification[0]
                    out.handedness = h.label
                    out.score = float(h.score)

            with self._lock:
                self._result = out

            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            if dt > 1e-6:
                inst = 1.0 / dt
                self.infer_fps = inst if self.infer_fps == 0.0 else self.infer_fps * 0.9 + inst * 0.1

    def __enter__(self) -> "HandTracker":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

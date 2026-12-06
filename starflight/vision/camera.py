"""摄像头采集线程。

设计要点：
* 独立线程只做 ``read()``，主循环/推理线程永远拿"最新一帧"，不会积压延迟；
* 采集失败自动重连（拔插 USB、被其它程序短暂占用都能自愈）；
* 连续失败达到上限后标记为不可用，游戏自动退化为键盘模式，不崩溃。
"""

from __future__ import annotations

import platform
import threading
import time

import cv2
import numpy as np


class Camera:
    """后台采集线程 + 最新帧访问器。"""

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
    ) -> None:
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self.target_fps = int(fps)   # 期望帧率（fps 属性是实测帧率，别覆盖）
        self.mirror = bool(mirror)

        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self._stop_evt = threading.Event()

        self.available = False
        self.last_error: str | None = None
        self._fail_streak = 0
        self._max_fail = 45  # 连续失败这么多帧就放弃
        self._reopen_at = 0.0
        self._fps_est = 0.0

    # ------------------------------------------------------------ 生命周期
    def start(self) -> bool:
        """打开设备并启动线程。返回是否成功打开。"""
        if not self._open():
            return False
        self._running = True
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._running = False
        self._stop_evt.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)
        self._thread = None
        self._release()

    # ------------------------------------------------------------ 内部
    def _open(self) -> bool:
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        try:
            cap = cv2.VideoCapture(self.index, backend)
        except Exception as exc:  # pragma: no cover - 设备异常路径
            self.last_error = f"打开摄像头异常: {exc}"
            return False

        if not cap.isOpened():
            cap.release()
            self.last_error = f"无法打开摄像头 #{self.index}"
            return False

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        # 缓冲区设为 1：永远只拿最新帧，避免延迟越攒越大
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self._cap = cap
        self.available = True
        self.last_error = None
        self._fail_streak = 0
        return True

    def _release(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        self.available = False

    def _loop(self) -> None:
        period = 1.0 / max(self.target_fps, 1)
        prev_t = time.perf_counter()
        while self._running:
            cap = self._cap
            if cap is None:
                if time.perf_counter() < self._reopen_at:
                    self._stop_evt.wait(0.05)
                    continue
                if not self._open():
                    self._reopen_at = time.perf_counter() + 1.0
                    continue

            ok, frame = False, None
            try:
                ok, frame = cap.read()
            except Exception as exc:  # pragma: no cover
                self.last_error = f"读帧异常: {exc}"

            if not ok or frame is None or frame.size == 0:
                self._fail_streak += 1
                self.last_error = "读帧失败"
                if self._fail_streak >= self._max_fail:
                    self._release()
                    self._reopen_at = time.perf_counter() + 2.0
                    self._fail_streak = 0
                self._stop_evt.wait(0.02)
                continue

            self._fail_streak = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)

            with self._lock:
                self._frame = frame
                self._frame_id += 1

            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                inst = 1.0 / dt
                self._fps_est = inst if self._fps_est == 0.0 else self._fps_est * 0.9 + inst * 0.1

            # 简单节流，避免空转吃满一个核心
            sleep = period - (time.perf_counter() - now)
            if sleep > 0:
                self._stop_evt.wait(sleep)

    # ------------------------------------------------------------ 读取
    def latest(self, since_id: int = 0) -> tuple[np.ndarray | None, int]:
        """返回 (帧副本, 帧号)。since_id 用于判断是否是新帧。"""
        with self._lock:
            if self._frame is None or self._frame_id == since_id:
                return None, self._frame_id
            return self._frame.copy(), self._frame_id

    @property
    def fps(self) -> float:
        return self._fps_est

    def __enter__(self) -> "Camera":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

"""应用主循环：把视觉、逻辑、渲染、音频缝在一起。

每帧的顺序是刻意安排的::

    1. 输入   摄像头 → 手势解码 → 屏幕坐标 → 反投影成世界坐标 → PlayerInput
    2. 逻辑   world.update(dt) → 事件队列
    3. 事件   事件 → 3D 粒子 / 音频 / 震屏
    4. 渲染   GPU 3D（背景星云 → 星空 → 障碍 → 激光 → 飞船 → 粒子）→ 回读 BGR
    5. 叠加   cv2 画暗角/震屏/闪屏/HUD/画中画（2D 文字用 PIL，中文锐利）
    6. 输出   缩放到窗口 → imshow → 按键

3D 部分交给 moderngl（真透视、深度缓冲、逐像素光照），2D 文字与界面留给
OpenCV + PIL —— 两者职责清晰，谁也不将就谁。
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from starflight.audio import Audio
from starflight.config import (
    DESIGN_H,
    DESIGN_W,
    FOLLOW_STEP,
    GESTURE_ACTIONS,
    GESTURE_NAMES,
    MUSIC_STEP,
    PALETTE,
    RESPONSE_STEP,
    SMOOTH_MAX,
    SMOOTH_MIN,
    SMOOTH_STEP,
    PLAY_X,
    PLAY_Y_MAX,
    PLAY_Y_MIN,
    RAIL_Z,
    SAVE_PATH,
    Config,
    follow_label,
    follow_to_stiffness,
)
from starflight.game.entities import Ship
from starflight.game.world import (
    STATE_MENU,
    STATE_OVER,
    STATE_PAUSED,
    STATE_PLAYING,
    PlayerInput,
    World,
)
from starflight.gl.renderer import Renderer3D
from starflight.gl.scene3d import Scene3D
from starflight.mathx import clamp, clamp01
from starflight.render import hud
from starflight.render.pip import PiP
from starflight.render.text import blit, draw_glow_text
from starflight.vision.camera import Camera
from starflight.vision.gestures import Calibration, GestureDecoder, GestureState
from starflight.vision.hand_tracker import HandFrame, HandTracker

C_CYAN = PALETTE["cyan"]
C_WHITE = PALETTE["white"]
C_GREY = PALETTE["grey"]
C_RED = PALETTE["red"]
C_AMBER = PALETTE["amber"]
C_MAGENTA = PALETTE["magenta"]


class App:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.running = True
        self.paused_by_hand = False
        # 键盘手动恢复后的一小段抑制窗口：否则"看不到手"的暂停会被立刻再次触发，
        # 表现成空格键没反应。
        self._hand_pause_suppress_until = 0.0

        # --- 世界 ---
        self.world = World(seed=cfg.seed)
        self.world.autoplay = cfg.autoplay
        self._load_best()

        # --- 视觉 ---
        self.camera: Camera | None = None
        self.tracker: HandTracker | None = None
        self.calibration = Calibration.load()
        self.decoder = GestureDecoder(self.calibration)
        # 跟随速度档位（0..1）与手势手感参数一起存在 calibration.json：
        # 两者都是"手感"，放同一份文件里才不会出现调了标定就丢设置的情况。
        if cfg.follow_override:
            self.follow = clamp(float(cfg.follow), 0.0, 1.0)
        else:
            self.follow = clamp(float(self.calibration.follow), 0.0, 1.0)
        self._settings_open = False
        # 暂停菜单的当前选中项 / 设置面板的当前行，都是"键盘导航 + 鼠标点选"
        # 共用的唯一状态：菜单画在哪、点到哪、回车执行哪个，全看这两个下标。
        self._pause_sel = 0
        self._settings_sel = 0
        self._mouse_x = -1
        self._mouse_y = -1
        self._drag_row = -1
        # 手势捕获态：按回车/点手势行后进入，等玩家摆出想绑定的手势。
        # 存的是动作名（"boost"），空串表示没在捕获。
        self._capture_action = ""
        self._capture_t = 0.0
        self._capture_live = ""
        self._apply_follow()
        self.hand: HandFrame = HandFrame()
        self.gest: GestureState = GestureState()
        self.cam_frame: np.ndarray | None = None
        self.vision_ok = False

        # --- 3D 渲染（GL 资源在 setup() 里建，方便 selftest 只跑逻辑） ---
        self.renderer: Renderer3D | None = None
        self.scene: Scene3D | None = None
        self.canvas = np.zeros((DESIGN_H, DESIGN_W, 3), dtype=np.uint8)

        self.pip = PiP()
        self.pip.visible = cfg.show_pip
        self.pip_forced = False

        # --- 音频 ---
        self.audio = Audio(enabled=not cfg.no_audio)
        self.audio.start()
        self._apply_music()

        # --- 计时/统计 ---
        self.t0 = time.perf_counter()
        self.last_t = self.t0
        # 世界时钟：撞击定身期间停走，背景星云、行星自转、饰条脉动
        # 全部跟着一起冻住。HUD 仍用真实时间——红字该闪还得闪。
        self.world_t = 0.0
        self._stun_vis = 0.0
        self.fps = 60.0
        self.frame_count = 0
        self.over_time = 0.0
        self.toast_text = ""
        self.toast_t = 999.0
        self._toast_dur = 1.6
        self._flash_layers: dict[tuple, np.ndarray] = {}
        self.toast_color = C_CYAN
        self.recorder: cv2.VideoWriter | None = None
        self._keys_held: set[int] = set()
        # 每个键最后一次"被看到按下"的时刻。cv2.waitKeyEx 只给 keydown，
        # 没有 keyup，所以按住状态必须靠 TTL 过期来释放——否则按过一次
        # WASD，_keys_held 永久非空，手势目标每帧都被键盘位置覆盖，
        # 飞船从此不再跟手。这是"手划不动飞船"的根因。
        self._key_time: dict[int, float] = {}
        self.boost_streaks = hud.BoostStreaks()
        # 手短暂丢失时沿用的最后一次手势目标（世界坐标）
        self._last_gest_world: tuple[float, float] | None = None
        self._gl_error = ""

        # 键盘兜底用的位置（屏幕坐标，每帧反投影成世界坐标）
        self._kbd_x = DESIGN_W * 0.5
        self._kbd_y = DESIGN_H * 0.72
        self._kbd_boost = False

    # ---------------------------------------------------------------- 初始化
    def setup(self) -> None:
        self._open_window()
        self._init_gl()
        self._init_vision()
        if self.cfg.record:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.recorder = cv2.VideoWriter(self.cfg.record, fourcc, 60.0, (DESIGN_W, DESIGN_H))
            if not self.recorder.isOpened():
                self.recorder = None
        if self.cfg.force_calibrate:
            self._run_calibration()

    def _open_window(self) -> None:
        cv2.namedWindow(self.cfg.title, cv2.WINDOW_NORMAL)
        if self.cfg.fullscreen:
            cv2.setWindowProperty(self.cfg.title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(self.cfg.title, self.cfg.width, self.cfg.height)
        try:
            cv2.setMouseCallback(self.cfg.title, self._on_mouse)
        except Exception:
            pass

    def _init_gl(self) -> None:
        """建 OpenGL 上下文与场景。失败时降级为纯 2D 背景（不崩）。"""
        try:
            self.renderer = Renderer3D(DESIGN_W, DESIGN_H, self.cfg.msaa)
            self.scene = Scene3D(self.renderer, seed=self.cfg.seed or 3)
            # 立刻跑一帧，把着色器编译错误、FBO 问题在启动时就暴露
            self.scene.begin(0.0, self.world.ship, 0.0)
            self.canvas = self.scene.end()
        except Exception as exc:  # pragma: no cover - 依赖具体显卡驱动
            self._gl_error = f"{type(exc).__name__}: {exc}"
            self.renderer = None
            self.scene = None
            print(f"[警告] 3D 初始化失败，降级为 2D 背景：{self._gl_error}")

    def _init_vision(self) -> None:
        if not self.cfg.use_camera:
            return
        self.camera = Camera(index=self.cfg.camera_index, mirror=self.cfg.mirror)
        if not self.camera.start():
            self.camera = None
            return
        self.tracker = HandTracker(max_hands=1, model_complexity=0)
        if not self.tracker.start():
            self.tracker = None
            return
        self.vision_ok = True

    def _load_best(self) -> None:
        try:
            import json

            with open(SAVE_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.world.best = int(data.get("best", 0))
        except (OSError, ValueError):
            self.world.best = 0

    def _save_best(self) -> None:
        try:
            import json

            with open(SAVE_PATH, "w", encoding="utf-8") as fh:
                json.dump({"best": int(max(self.world.best, self.world.score))}, fh)
        except OSError:
            pass

    def _apply_follow(self, persist: bool = False) -> None:
        """把"跟随速度"档位写进飞船弹簧刚度；persist 时同步存进标定文件。"""
        self.world.ship.set_follow(follow_to_stiffness(self.follow))
        if persist:
            self.calibration.follow = self.follow
            self.calibration.save()

    def _apply_handfeel(self, persist: bool = False) -> None:
        """把平滑/响应两个档位写进手势滤波器。

        改完必须 set_calibration 重建 OneEuro：滤波器在构造时把参数读进
        det0/cutoff 缓存里，直接改 cal 上的数字不会影响正在跑的那一个。
        """
        self.decoder.set_calibration(self.calibration)
        if persist:
            self.calibration.save()

    def _apply_music(self, persist: bool = False) -> None:
        """把音乐音量写进音频混音器。音量是实时平滑的，不需要重建任何东西。"""
        self.audio.set_music(self.calibration.music)
        if persist:
            self.calibration.save()

    def _adjust_setting(self, row: int, delta: float) -> None:
        """设置面板第 row 行 ±delta，立即生效并存盘。"""
        if row == 0:
            before = self.follow
            self.follow = clamp(self.follow + delta, 0.0, 1.0)
            if abs(self.follow - before) < 1e-6:
                self._toast("跟随速度 已到端点", C_AMBER)
                return
            self._apply_follow(persist=True)
            self._toast(
                f"跟随速度 {follow_label(self.follow)}（{int(round(self.follow * 100))}%）",
                C_CYAN,
            )
        elif row == 1:
            before = self.calibration.min_cutoff
            self.calibration.min_cutoff = clamp(
                before + delta * SMOOTH_STEP, SMOOTH_MIN, SMOOTH_MAX
            )
            if abs(self.calibration.min_cutoff - before) < 1e-9:
                self._toast("平滑 已到端点", C_AMBER)
                return
            self._apply_handfeel(persist=True)
            self._toast(f"平滑 {self.calibration.min_cutoff:.2f}", C_CYAN)
        elif row == 2:
            before = self.calibration.beta
            self.calibration.beta = clamp(before + delta * RESPONSE_STEP, 0.0, 0.30)
            if abs(self.calibration.beta - before) < 1e-9:
                self._toast("响应 已到端点", C_AMBER)
                return
            self._apply_handfeel(persist=True)
            self._toast(f"响应 {self.calibration.beta:.3f}", C_CYAN)
        elif row == 3:
            before = self.calibration.music
            self.calibration.music = clamp(before + delta * MUSIC_STEP, 0.0, 1.0)
            if abs(self.calibration.music - before) < 1e-9:
                self._toast("音乐 已到端点", C_AMBER)
                return
            self._apply_music(persist=True)
            self._toast(f"音乐 {int(round(self.calibration.music * 100))}%", C_CYAN)

    # ---------------------------------------------------------------- 主循环
    def run(self) -> None:
        self.setup()
        target_dt = 1.0 / max(1, self.cfg.fps)
        try:
            while self.running:
                now = time.perf_counter()
                dt = min(0.05, now - self.last_t)
                self.last_t = now
                if dt <= 0.0:
                    dt = 1e-4
                inst = 1.0 / dt
                self.fps = self.fps * 0.92 + inst * 0.08

                self._pump_vision(now)
                self._step(dt, now)
                self._render(dt, now)
                self._present()

                # 帧率上限（用高精度 sleep，避免忙等）
                spare = target_dt - (time.perf_counter() - now)
                if spare > 0.001:
                    time.sleep(spare * 0.85)
                self.frame_count += 1
        finally:
            self._shutdown()

    # ---------------------------------------------------------------- 视觉
    def _pump_vision(self, now: float) -> None:
        """取最新摄像头帧 → 投递给追踪线程 → 解码手势。"""
        if self.camera is None:
            return
        frame, fid = self.camera.latest()
        if frame is not None:
            self.cam_frame = frame
            if self.tracker is not None:
                self.tracker.submit(frame, fid)
        if self.tracker is not None:
            h = self.tracker.latest()
            # 结果太旧说明推理卡了，当作没有手（避免"幽灵手"）
            self.hand = h if h.age < 0.5 else HandFrame()
        self.gest = self.decoder.update(self.hand, now)

        # 手长时间消失 → 自动暂停（防止玩家离开后飞船撞毁）
        suppressed = now < self._hand_pause_suppress_until
        if self.world.state == STATE_PLAYING and not self.cfg.autoplay and not suppressed:
            if self.vision_ok and not self.gest.present and self.gest.lost_time > 3.0:
                if not self.paused_by_hand:
                    self.paused_by_hand = True
                    self.world.state = STATE_PAUSED
                    self.world.pause_reason = "未检测到手 · 挥手继续"
                    self.audio.play("click", 0.6)
            elif self.gest.present and self.paused_by_hand:
                self.paused_by_hand = False
                self.world.state = STATE_PLAYING
                self.world.pause_reason = ""

    # ---------------------------------------------------------------- 输入
    def _screen_to_world(self, sx: float, sy: float) -> tuple[float, float]:
        """屏幕坐标 → 飞船所在深度平面上的世界坐标。

        手在摄像头画面里的位置是二维的，我们把它投到飞船所在的 z=RAIL_Z
        平面上：这就是"手指指向哪里，飞船就飞到哪里"的直觉映射。
        """
        if self.scene is not None:
            hit = self.scene.cam.unproject_to_plane(sx, sy, RAIL_Z)
            if hit is not None:
                return clamp(hit[0], -PLAY_X, PLAY_X), clamp(hit[1], PLAY_Y_MIN, PLAY_Y_MAX)
        # 反投影失败（相机在物体后方等极端情况）：退化成线性映射
        wx = (sx / DESIGN_W * 2.0 - 1.0) * PLAY_X
        wy = (1.0 - sy / DESIGN_H * 2.0) * (PLAY_Y_MAX - PLAY_Y_MIN) * 0.5
        wy += (PLAY_Y_MAX + PLAY_Y_MIN) * 0.5
        return clamp(wx, -PLAY_X, PLAY_X), clamp(wy, PLAY_Y_MIN, PLAY_Y_MAX)

    def _norm_to_world(self, nx: float, ny: float) -> tuple[float, float]:
        """标定框内的归一化位置(0..1) → 可玩区世界坐标。

        这是手势输入的正式通道。直接线性映射到可玩区，比"屏幕坐标再反投影"
        少一层误差：手到框边恰好等于飞船贴到可玩区边界，不会"手还没到边、
        船已经顶住"。ny=0 是框顶（世界 +Y），ny=1 是框底。
        """
        wx = -PLAY_X + 2.0 * PLAY_X * clamp01(nx)
        wy = PLAY_Y_MAX - (PLAY_Y_MAX - PLAY_Y_MIN) * clamp01(ny)
        return wx, wy

    KEY_TTL = 0.30      # 秒。超过这个时间没再收到 keydown 就当作已松开
    CAPTURE_HOLD = 0.45  # 秒。捕获手势时要稳住这么久才算数

    def _prune_keys(self) -> None:
        """松开按键：OpenCV 没有 keyup，只能按最后一次 keydown 的时刻过期。

        TTL 取 0.30s：60fps 下键盘自动重复约 30ms 一次，留十倍余量，
        既不会把"按住"误判成松开，也不会让松手后飞船继续滑半秒。
        """
        if not self._keys_held:
            return
        now = time.perf_counter()
        stale = [k for k in self._keys_held if now - self._key_time.get(k, 0.0) > self.KEY_TTL]
        for k in stale:
            self._keys_held.discard(k)
            self._key_time.pop(k, None)

    def _build_input(self) -> PlayerInput:
        inp = PlayerInput()
        self._prune_keys()
        gest_ok = self.vision_ok and not self.cfg.autoplay
        if gest_ok and not self.gest.present and self.gest.lost_time < 0.8 \
                and self._last_gest_world is not None:
            # 手在画面里丢了半秒以内：沿用上一次的手势目标。
            # 直接掉到键盘兜底会让飞船瞬间弹回屏幕中心，读成"不跟手"。
            inp.x, inp.y = self._last_gest_world
            inp.present = True
            if self._keys_held:
                self._kbd_step()
                inp.x, inp.y = self._screen_to_world(self._kbd_x, self._kbd_y)
            return inp
        if self.vision_ok and self.gest.present and not self.cfg.autoplay:
            # 手势直接给"可玩区内的归一化坐标"，再由 play 区映射到世界坐标：
            # 手在标定框边缘 = 飞船正好贴到可玩区边界，一比一，不会提前顶边。
            wx, wy = self._norm_to_world(self.gest.nx, self.gest.ny)
            inp.x = wx
            inp.y = wy
            self._last_gest_world = (wx, wy)
            # 手势 → 动作：查玩家自定义的映射表，而不是写死"握拳=护盾"。
            # 三个动作各对应一个手势名，同一个人同一时刻只可能是一个手势，
            # 所以这里直接查表，不会同时触发两个动作。
            gmap = self.calibration.gesture_map
            held = {
                "fist": self.gest.fist,
                "pinch": self.gest.pinch,
                "open_palm": self.gest.open_palm,
            }
            inp.boost = held.get(gmap.get("boost", ""), False)
            inp.present = True
            # 手势模式下键盘也能用（叠加，取最后按下的）
            if self._keys_held:
                self._kbd_step()
                inp.x, inp.y = self._screen_to_world(self._kbd_x, self._kbd_y)
        else:
            self._kbd_step()
            inp.x, inp.y = self._screen_to_world(self._kbd_x, self._kbd_y)
            inp.boost = self._kbd_boost
            inp.present = self.vision_ok
        return inp

    def _kbd_step(self) -> None:
        """键盘模式：直接推进屏幕目标点（不需要 dt，靠帧率近似）。"""
        speed = 11.0
        k = self._keys_held
        left = 81 in k or 2424832 in k or ord("a") in k or ord("A") in k
        right = 83 in k or 2555904 in k or ord("d") in k or ord("D") in k
        up = 82 in k or 2490368 in k or ord("w") in k or ord("W") in k
        down = 84 in k or 2621440 in k or ord("s") in k or ord("S") in k
        if left:
            self._kbd_x -= speed
        if right:
            self._kbd_x += speed
        if up:
            self._kbd_y -= speed
        if down:
            self._kbd_y += speed
        self._kbd_x = clamp(self._kbd_x, 40, DESIGN_W - 40)
        self._kbd_y = clamp(self._kbd_y, 90, DESIGN_H - 40)
        self._kbd_boost = ord("b") in k or ord("B") in k

    # ---------------------------------------------------------------- 逻辑
    def _step(self, dt: float, now: float) -> None:
        w = self.world

        self._poll_capture(dt)

        if w.state == STATE_PLAYING:
            inp = self._build_input()
            w.update(dt, inp)
        elif w.state in (STATE_MENU, STATE_OVER):
            w.update(dt, None)
            if w.state == STATE_OVER:
                self.over_time += dt
        elif w.state == STATE_PAUSED:
            pass  # 冻结

        self.toast_t += dt
        self._consume_events(now)

    def _rand(self, a: float, b: float) -> float:
        return a + (b - a) * float(np.random.random())

    # ---------------------------------------------------------------- 事件
    def _consume_events(self, now: float) -> None:
        for ev in self.world.drain_events():
            kind = ev[0]
            if kind == "explode":
                self._on_explode(ev)
            elif kind == "hit":
                self._on_hit(ev)
            elif kind == "near_miss":
                self._on_near_miss(ev)
            elif kind == "orb":
                gain = float(ev[4]) if len(ev) > 4 else 22.0
                if self.scene is not None:
                    self.scene.explode_at(ev[1], ev[2], ev[3], 0.7, color=(0.5, 1.0, 0.6))
                self.audio.play("pickup", 0.8)
                # 满能量时 gain 是 0：照样吃、照样加分，但不能再报"能量 +22"。
                if gain >= 1.0:
                    self._toast(f"能量 +{gain:.0f}", C_AMBER)
                else:
                    self._toast("能量已满 · 转化 +40 分", C_AMBER)
            elif kind == "ring":
                if self.scene is not None:
                    self.scene.explode_at(ev[1], ev[2], ev[3], 0.9,
                                          color=(0.45, 0.85, 1.0))
                self.audio.play("ring", 0.85)
                self._toast("能量 +20% · 加速 +45 · 点火", C_CYAN)
            elif kind == "ring_miss":
                if self.scene is not None:
                    self.scene.explode_at(ev[1], ev[2], ev[3], 0.45,
                                          color=(0.35, 0.45, 0.60))
                self.audio.play("ring_miss", 0.8)
                self._toast("没穿过环心", C_GREY, 1.0)
            elif kind == "boost":
                self.audio.play("boost", 0.9)
                self._toast("爆 发 加 速", C_WHITE, 1.2)
            elif kind == "boost_end":
                self.audio.play("boost_end", 0.8)
            elif kind == "event_start":
                key, label = ev[1], ev[2]
                col = hud.EVENT_COLOR.get(key, C_CYAN)
                self._toast(f"事件 · {label}", col, 1.8)
                self.audio.play(
                    "event_alert" if key in ("meteor_rain", "dark_zone") else "event_start", 0.85
                )
            elif kind == "event_end":
                self.audio.play("event_end", 0.7)
            elif kind == "countdown_end":
                self.audio.play("click", 0.8)
                self._toast("出发", C_CYAN, 1.0)
            elif kind == "start":
                if self.scene is not None:
                    self.scene.particles.clear()
                    self.scene.exhaust.reset()
                self.audio.set_ambient(0.30)
                self.audio.play("click", 0.7)
            elif kind == "pause":
                self.audio.set_ambient(0.14)
                self.audio.play("click", 0.6)
            elif kind == "resume":
                self.audio.set_ambient(0.30)
                self.audio.play("click", 0.6)
            elif kind == "wave":
                self.audio.play("wave", 0.7)
                self._toast(f"第 {ev[1]} 波", C_MAGENTA, 2.0)
            elif kind == "combo_end":
                self.audio.play("combo_end", 0.7)
            elif kind == "game_over":
                self.over_time = 0.0
                self.audio.set_ambient(0.10)
                self.audio.play("over", 0.9)
                self._save_best()
                if self.scene is not None:
                    s = self.world.ship
                    self.scene.explode_at(s.x, s.y, RAIL_Z, 2.4, color=(1.0, 0.7, 0.45))

    def _on_explode(self, ev) -> None:
        x, y, z = ev[1], ev[2], ev[3]
        scale = ev[4] if len(ev) > 4 else 1.0
        if self.scene is not None:
            self.scene.explode_at(x, y, z, scale)
        self.audio.play("explode_big" if scale > 1.2 else "explode", 0.8)
        self.world.shake = min(1.0, self.world.shake + 0.22 * scale)

    def _on_hit(self, ev) -> None:
        x, y, z = ev[1], ev[2], ev[3]
        if self.scene is not None:
            self.scene.explode_at(x, y, z, 1.2, color=(1.0, 0.35, 0.30))
        self.audio.play("hit", 1.0)
        self.world.shake = 1.0
        # 不再弹 toast：锁定提示由 HUD 的 _draw_stun_hint 负责（带剩余秒数），
        # 两处都说"撞击"只是把同一句话说了两遍。

    def _on_near_miss(self, ev) -> None:
        x, y, z, gain, combo = ev[1], ev[2], ev[3], ev[4], ev[5]
        if self.scene is not None:
            self.scene.explode_at(x, y, z, 0.5, color=(1.0, 0.45, 0.85))
        self.audio.play("near_miss", 0.55, pitch=1.0 + min(0.5, combo * 0.02))
        self._toast(
            f"擦身 +{int(gain)}" + (f"  x{combo}连击" if combo > 1 else ""), C_MAGENTA, 1.3
        )

    def _toast(self, text: str, color=C_CYAN, duration: float = 1.6) -> None:
        self.toast_text = text
        self.toast_color = color
        self.toast_t = 0.0
        self._toast_dur = duration

    # ---------------------------------------------------------------- 渲染
    def _render(self, dt: float, now: float) -> None:
        w = self.world
        t = now - self.t0

        # 定身时整个世界的时间一起停：不是"障碍不动但星云还在飘"，
        # 是整幅画面定住，只有 HUD 的红字和倒计时还在走。
        frozen = w.state == STATE_PLAYING and w.ship.stun > 0.0
        if not frozen:
            self.world_t += dt
        ts = self.world_t

        # 冷调强度：撞击当帧 14/s 冲到 1（约 0.07 秒到位），解锁后 2.6/s
        # 退回 0（约 0.4 秒）。解冻必须是渐变的，否则颜色啪地一下弹回来。
        if frozen:
            self._stun_vis = min(1.0, self._stun_vis + dt * 14.0)
        else:
            self._stun_vis = max(0.0, self._stun_vis - dt * 2.6)

        # --- 1) GPU 3D 世界 ---
        if self.scene is not None:
            # 暂停时冻结世界，但让粒子慢慢消散；撞击定身时整个世界一起停。
            if frozen:
                sdt = 0.0
            elif w.state == STATE_PAUSED:
                sdt = dt * 0.25
            else:
                sdt = dt
            ship = w.ship
            if w.state == STATE_MENU:
                # 菜单里放一艘演示船，缓慢游动（放在说明文字下方的空档里）
                ship.x = 2.32 + math.sin(t * 0.55) * 0.20
                ship.y = -0.46 + math.sin(t * 1.1) * 0.05
                ship.bank = math.cos(t * 0.55) * 0.38
                ship.pitch = math.sin(t * 1.1) * 0.10
                ship.thrust = 0.7
                ship.alive = True

            self.scene.begin(ts, ship, sdt, light_mul=w.mods.light_mul)
            self.scene.draw_world(w, ts, sdt, obstacles=w.state != STATE_MENU)
            if w.state != STATE_OVER:
                self.scene.draw_ship(ship, w, ts)
            self.canvas = self.scene.end()
        else:
            self._render_fallback(dt, t)

        f = self.canvas

        # --- 1.5) 爆发加速 ---
        # 两道叠加：径向光条负责"速度"（暗背景上模糊不出速度，只有沿半径
        # 飞的亮线才行），径向拖影负责"空气被扯动"。都必须在暗角和 HUD 之前，
        # 否则文字会跟着糊。
        if self.scene is not None and self.scene.boost_vis > 0.02 \
                and w.state in (STATE_PLAYING, STATE_PAUSED):
            self.boost_streaks.draw(f, self.scene.boost_vis, 0.0 if frozen else dt)
            hud.draw_boost_warp(f, self.scene.boost_vis * 0.55)

        # --- 2) 暗角（一次 uint8 乘法） ---
        # 3D 物体表面是平滑渐变的，叠加扫描线会读成"渲染条纹"而不是复古感，
        # 所以这里只保留暗角。
        hud.draw_vignette(f, 0.45, 0.0)

        # --- 2.5) 定身冷调 ---
        # 世界已经停住，但"停住"这件事必须看得见：整幅画面往冷里压一档，
        # 撞击瞬间最重、解锁前回正，玩家一眼就知道是时间冻结而不是掉帧。
        if frozen:
            hud.draw_stun_freeze(f, self._stun_vis)

        # --- 3) 震屏 ---
        shake_amp = w.shake * w.shake * 16.0
        if shake_amp > 0.15:
            self._apply_shake(f, shake_amp)

        # --- 4) 闪屏 ---
        if w.flash > 0.01:
            self._apply_flash(f, w.flash, w.flash_color)

        # --- 5) HUD / 界面 ---
        if w.state in (STATE_PLAYING, STATE_PAUSED):
            hud.draw_hud(f, w, t)
            if self.toast_t < self._toast_dur:
                hud.draw_toast(f, self.toast_text, self.toast_t, self._toast_dur, self.toast_color)
        elif w.state == STATE_MENU:
            hud.draw_title(f, t, w.best)
        elif w.state == STATE_OVER:
            hud.draw_game_over(f, w, t, self.over_time / 0.8)

        if w.state == STATE_PAUSED:
            hud.draw_pause(
                f, t, w.pause_reason, by_hand=self.paused_by_hand, sel=self._pause_sel
            )

        # 设置面板：只在菜单/暂停/结算时显示（游戏中不挡视线）
        if self._settings_open and w.state != STATE_PLAYING:
            hud.draw_settings(
                f,
                self.follow,
                self.calibration.gesture_map,
                sel=self._settings_sel,
                min_cutoff=self.calibration.min_cutoff,
                beta=self.calibration.beta,
                music=self.calibration.music,
                capturing=bool(self._capture_action),
                live_gesture=self._capture_live,
            )

        # --- 6) 画中画 ---
        # 没有摄像头时画中画只有一块空的 "NO CAM" 占位框，白白遮住一大片
        # 画面，所以直接不画；用户按 V 想强行看时才显示。
        if self.cfg.show_pip and (self.vision_ok or self.pip_forced):
            self.pip.draw(
                f,
                self.cam_frame,
                hand=self.hand,
                calibration=self.calibration if self.cfg.debug else None,
                gest=self.gest,
            )

        # --- 7) 调试信息 ---
        if self.cfg.debug:
            hud.draw_gesture_debug(
                f, self.gest, self.fps, self.tracker.infer_fps if self.tracker else 0.0
            )
            if self.scene is not None:
                st = self.renderer.stats
                blit(
                    f,
                    f"3D {st['draws']} draws / {st['tris']} tris",
                    22,
                    190 + 4 * 22,
                    15,
                    C_GREY,
                    0.8,
                    "lt",
                )

        if self.recorder is not None:
            self.recorder.write(f)

    def _render_fallback(self, dt: float, t: float) -> None:
        """GL 不可用时的纯 2D 背景（保证程序不崩，HUD 仍可操作）。"""
        f = self.canvas
        f[:] = PALETTE["space"]
        # 简单的径向渐变 + 少量星点
        cy, cx = DESIGN_H // 2, DESIGN_W // 2
        for r, col in ((520, PALETTE["space_hi"]), (330, (26, 10, 30)), (180, (36, 14, 40))):
            cv2.circle(f, (cx, cy), r, col, -1, cv2.LINE_AA)
        rng = np.random.default_rng(7)
        xs = rng.integers(0, DESIGN_W, 220)
        ys = rng.integers(0, DESIGN_H, 220)
        f[ys, xs] = (235, 235, 235)
        if self._gl_error:
            blit(f, "3D 不可用：" + self._gl_error, cx, DESIGN_H - 24, 15, C_RED, 0.9, "cb")

    def _apply_shake(self, f: np.ndarray, amp: float) -> None:
        dx = self._rand(-amp, amp)
        dy = self._rand(-amp, amp)
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        tmp = cv2.warpAffine(
            f, m, (DESIGN_W, DESIGN_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        np.copyto(f, tmp)

    def _apply_flash(self, f: np.ndarray, amount: float, color) -> None:
        a = clamp01(amount)
        # 每帧 np.empty_like + 整屏填充 + addWeighted 要 5.2ms；把纯色图层按颜色
        # 缓存起来，只剩一次 addWeighted，实测 0.53ms。
        layer = self._flash_layers.get(color)
        if layer is None:
            layer = np.empty_like(f)
            layer[:] = color
            self._flash_layers[color] = layer
        cv2.addWeighted(layer, a * 0.55, f, 1.0 - a * 0.55, 0, dst=f)

    # ---------------------------------------------------------------- 输出
    def _present(self) -> None:
        out = self.canvas
        if self.cfg.fullscreen or (self.cfg.width, self.cfg.height) != (DESIGN_W, DESIGN_H):
            out = cv2.resize(
                self.canvas, (self.cfg.width, self.cfg.height), interpolation=cv2.INTER_LINEAR
            )
        cv2.imshow(self.cfg.title, out)
        key = cv2.waitKeyEx(1)
        if key != -1:
            self._on_key(key)

    # 方向键在 waitKeyEx 下有两套码，界面导航两套都要认
    NAV_UP = (82, 2490368)
    NAV_DOWN = (84, 2621440)
    NAV_LEFT = (81, 2424832)
    NAV_RIGHT = (83, 2555904)
    NAV_ENTER = (13, 10)

    def _begin_capture(self, index: int) -> None:
        """进入手势捕获：选中第 index 个动作，等玩家摆出手势。

        不再用"按 1 轮换"：手势只有三个，轮换只能在这三个里转，玩家想要
        的姿势如果不在其中就永远绑不上。捕获是让玩家用身体去定义。
        """
        if not 0 <= index < len(GESTURE_ACTIONS):
            return
        if not self.vision_ok:
            self._toast("无摄像头 · 无法捕获手势", C_RED)
            return
        self._capture_action = GESTURE_ACTIONS[index]
        self._capture_t = 0.0
        self._capture_live = ""
        self._settings_open = True
        self._settings_sel = hud.SETTINGS_SLIDER_ROWS + index
        self._toast("摆出想绑定的手势 · 稳住半秒", C_CYAN)

    def _cancel_capture(self) -> None:
        if self._capture_action:
            self._capture_action = ""
            self._capture_t = 0.0
            self._capture_live = ""
            self._toast("已取消手势捕获", C_AMBER)

    def _poll_capture(self, dt: float) -> None:
        """捕获态下每帧检查当前手势，稳住 CAPTURE_HOLD 秒才认。

        为什么要"稳住"：手势解码本身有 2~3 帧去抖，但玩家从一个手势换到
        另一个时会经过一段中间姿态，那一瞬也满足某个阈值。直接取第一帧
        会把过渡姿态绑上去，玩家下次摆出目标手势反而触发不了。
        """
        if not self._capture_action:
            return
        g = self.gest
        if not g.present:
            self._capture_t = 0.0
            self._capture_live = ""
            return
        if g.open_palm:
            name = "open_palm"
        elif g.pinch:
            name = "pinch"
        elif g.fist:
            name = "fist"
        else:
            name = ""
        from starflight.config import GESTURE_NAME_LABEL

        self._capture_live = GESTURE_NAME_LABEL.get(name, "")
        if not name:
            self._capture_t = 0.0
            return
        self._capture_t += dt
        if self._capture_t < self.CAPTURE_HOLD:
            return
        self._commit_capture(name)

    def _commit_capture(self, name: str) -> None:
        """把捕获到的手势写进 gesture_map 并存盘；被占则与占用者对调。"""
        from starflight.config import GESTURE_ACTION_LABEL, GESTURE_NAME_LABEL

        action = self._capture_action
        self._capture_action = ""
        self._capture_t = 0.0
        self._capture_live = ""
        label = GESTURE_ACTION_LABEL.get(action, action)
        gmap = dict(self.calibration.gesture_map)
        cur = gmap.get(action, "")
        if cur == name:
            self._toast(f"{label} 已经是{GESTURE_NAME_LABEL.get(name, name)}", C_AMBER)
            return
        holder = next((k for k, v in gmap.items() if v == name and k != action), None)
        gmap[action] = name
        if holder is not None and cur:
            # 对调：手势只有三个，不腾位置的话按下去会"抢走"别的动作的绑定
            gmap[holder] = cur
        self.calibration.gesture_map = gmap
        self.calibration.save()
        extra = ""
        if holder is not None and cur:
            extra = f"（与 {GESTURE_ACTION_LABEL.get(holder, holder)} 对调）"
        self._toast(
            f"{label} → {GESTURE_NAME_LABEL.get(name, name)}{extra}", C_CYAN
        )

    def _nav_ui(self, key: int) -> bool:
        """界面导航：暂停菜单上下选、设置面板上下选行 / 左右调节。

        返回 True 表示这次按键已被界面吃掉，不该再进飞行输入。
        """
        w = self.world
        in_pause = w.state == STATE_PAUSED
        if not in_pause and not self._settings_open:
            return False

        up = key in self.NAV_UP
        down = key in self.NAV_DOWN
        left = key in self.NAV_LEFT
        right = key in self.NAV_RIGHT
        enter = key in self.NAV_ENTER

        if self._settings_open:
            n = hud.SETTINGS_ROWS
            if up:
                self._settings_sel = (self._settings_sel - 1) % n
                self._capture_action = ""
                return True
            if down:
                self._settings_sel = (self._settings_sel + 1) % n
                self._capture_action = ""
                return True
            if self._capture_action:
                # 捕获态里回车=放弃，ESC 要放行给 _on_key 去退捕获
                if enter:
                    self._cancel_capture()
                    return True
                if key == 27:
                    return False
                return True
            if left or right:
                row = self._settings_sel
                if row >= hud.SETTINGS_SLIDER_ROWS:
                    # 手势行没有"左右调节"，左右就是在这几个动作之间挪
                    step = 1 if right else -1
                    base = hud.SETTINGS_SLIDER_ROWS
                    cnt = len(GESTURE_ACTIONS)
                    self._settings_sel = base + (row - base + step) % cnt
                    return True
                self._adjust_setting(row, +1.0 if right else -1.0)
                return True
            if enter:
                if self._settings_sel >= hud.SETTINGS_SLIDER_ROWS:
                    self._begin_capture(self._settings_sel - hud.SETTINGS_SLIDER_ROWS)
                    return True
                # 滑条行上回车就是"关掉设置回菜单"，和 ESC/G 同一个出口
                self._settings_open = False
                return True
            return False

        n = len(hud.PAUSE_ITEMS)
        if up:
            self._pause_sel = (self._pause_sel - 1) % n
            return True
        if down:
            self._pause_sel = (self._pause_sel + 1) % n
            return True
        if enter:
            self._pause_action(hud.PAUSE_ITEMS[self._pause_sel][1])
            return True
        return False

    def _pause_action(self, action: str) -> None:
        """暂停菜单四项的实际动作。"""
        w = self.world
        if action == "resume":
            w.toggle_pause()
            self.paused_by_hand = False
            self._hand_pause_suppress_until = time.perf_counter() + 4.0
        elif action == "settings":
            self._settings_open = True
            self._settings_sel = 0
            self._capture_action = ""
            self._capture_t = 0.0
        elif action == "restart":
            self._start_game()
        elif action == "quit":
            self.running = False

    def _on_key(self, key: int) -> None:
        w = self.world
        nav = {81, 82, 83, 84, 2424832, 2490368, 2555904, 2621440}
        move_keys = {ord("a"), ord("A"), ord("d"), ord("D"), ord("w"), ord("W"), ord("s"), ord("S")}
        boost_keys = {ord("b"), ord("B")}

        # 暂停菜单 / 设置面板打开时，方向键与回车是"界面导航"，不能再当成
        # 飞行输入塞进 _keys_held——否则退出菜单那一刻飞船会朝按过的方向窜出去。
        if self._nav_ui(key):
            return
        if key in nav or key in move_keys:
            self._keys_held.add(key)
            self._key_time[key] = time.perf_counter()
            return
        if key == 32:
            self._keys_held.add(key)
            self._key_time[key] = time.perf_counter()
            if w.state in (STATE_MENU, STATE_OVER):
                self._start_game()
            elif w.state == STATE_PAUSED:
                w.toggle_pause()
                self.paused_by_hand = False
                self._hand_pause_suppress_until = time.perf_counter() + 4.0
            return
        if key in boost_keys:
            self._keys_held.add(key)
            self._key_time[key] = time.perf_counter()
            return

        if key == 27:
            # ESC 只暂停，不再关窗口：主循环里误按一次就把整局游戏弄没了，
            # 而窗口右上角的关闭按钮和 Q 键已经够用。暂停/继续复用 P 的路径，
            # 同时压掉手势自动暂停 4 秒，否则手一抬立刻又被判成"手放下"。
            # 设置面板开着时 ESC 先关面板——从设置里退出来不该顺手继续飞行。
            if self._settings_open:
                # 捕获中先退捕获，再退面板：一次 ESC 不该把两层一起关掉
                if self._capture_action:
                    self._cancel_capture()
                else:
                    self._settings_open = False
            elif w.state in (STATE_PLAYING, STATE_PAUSED):
                w.toggle_pause()
                self.paused_by_hand = False
                self._hand_pause_suppress_until = time.perf_counter() + 4.0
        elif key in (ord("q"), ord("Q")):
            self.running = False
        elif key in (ord("["), ord("-"), ord("_")):
            self._adjust_follow(-FOLLOW_STEP)
        elif key in (ord("]"), ord("="), ord("+")):
            self._adjust_follow(+FOLLOW_STEP)
        elif key in (ord("p"), ord("P")):
            if w.state in (STATE_PLAYING, STATE_PAUSED):
                w.toggle_pause()
                self.paused_by_hand = False
                self._hand_pause_suppress_until = time.perf_counter() + 4.0
        elif key in (ord("r"), ord("R")):
            self._start_game()
        elif key in (ord("c"), ord("C")):
            self._run_calibration()
        elif key in (ord("v"), ord("V")):
            self.pip.toggle()
            # 没有摄像头时画中画默认是隐藏的；用户按 V 明确要看，就强制显示
            self.pip_forced = self.pip.visible and not self.vision_ok
        elif key in (ord("m"), ord("M")):
            self.audio.toggle_mute()
        elif key in (ord("h"), ord("H")):
            self.pip.cycle_corner()
        elif key in (ord("t"), ord("T")):
            self.world.autoplay = not self.world.autoplay
            self._toast("自动演示 " + ("开" if self.world.autoplay else "关"), C_AMBER)
        elif key in (ord("g"), ord("G")):
            self._settings_open = not self._settings_open
            self._settings_sel = 0
            self._capture_action = ""
            self._capture_t = 0.0
            self._toast("设置 " + ("开" if self._settings_open else "关"), C_CYAN)
        elif key in (ord("1"), ord("2"), ord("3")):
            # 数字键直接进对应动作的捕获——比"再轮换一次"快，也不用先选中行
            self._begin_capture(int(chr(key)) - 1)
        elif key in (ord("/"), ord("?")):
            self.cfg.debug = not self.cfg.debug

    def _adjust_follow(self, delta: float) -> None:
        """调节跟随速度档位并立即生效（不用重开一局）。"""
        before = self.follow
        self.follow = clamp(self.follow + delta, 0.0, 1.0)
        if abs(self.follow - before) < 1e-6:
            # 已经到端点：仍然给个反馈，否则玩家以为按键失灵
            self._toast(f"跟随速度 已到{'上限' if delta > 0 else '下限'}", C_AMBER)
            return
        self._apply_follow(persist=True)
        self._settings_open = True
        self._toast(
            f"跟随速度 {follow_label(self.follow)}（{int(round(self.follow * 100))}%）",
            C_CYAN,
        )

    def _cycle_gesture(self, index: int) -> None:
        """把第 index 个动作换到下一个手势，和占用该手势的动作对调。

        不做"只挑空闲手势"：手势只有三个、动作也只有三个，永远没有空闲位，
        那样按下去会毫无反应。对调保证每次按下都真的换成功，而且不会出现
        两个动作绑同一手势（否则一次握拳会同时开盾和爆发）。
        """
        from starflight.config import GESTURE_ACTION_LABEL, GESTURE_NAME_LABEL

        if not 0 <= index < len(GESTURE_ACTIONS):
            return
        action = GESTURE_ACTIONS[index]
        gmap = dict(self.calibration.gesture_map)
        cur = gmap.get(action, GESTURE_NAMES[0])
        try:
            pos = GESTURE_NAMES.index(cur)
        except ValueError:
            pos = -1
        nxt = GESTURE_NAMES[(pos + 1) % len(GESTURE_NAMES)]

        # 对调：谁现在占着 nxt，就接手 cur
        holder = next((k for k, v in gmap.items() if v == nxt), None)
        gmap[action] = nxt
        if holder is not None and holder != action:
            gmap[holder] = cur

        self.calibration.gesture_map = gmap
        self.calibration.save()
        self._settings_open = True
        extra = ""
        if holder is not None and holder != action:
            extra = f"（与 {GESTURE_ACTION_LABEL.get(holder, holder)} 对调）"
        self._toast(
            f"{GESTURE_ACTION_LABEL.get(action, action)} → "
            f"{GESTURE_NAME_LABEL.get(nxt, nxt)}{extra}",
            C_CYAN,
        )

    def _mouse_to_design(self, x: float, y: float) -> tuple[float, float]:
        """窗口坐标 → 设计分辨率坐标。

        canvas 永远是 1280x720，_present 才缩放到窗口尺寸；鼠标回调拿到的是
        窗口坐标，不换算就点不中（全屏 1920 宽时偏差 1.5 倍）。
        """
        sx = DESIGN_W / max(1, self.cfg.width)
        sy = DESIGN_H / max(1, self.cfg.height)
        return x * sx, y * sy

    def _hit(self, x: float, y: float, rects) -> int:
        for i, (rx, ry, rw, rh) in enumerate(rects):
            if rx <= x <= rx + rw and ry <= y <= ry + rh:
                return i
        return -1

    def _slider_row_at(self, x: float, y: float) -> int:
        """点在滑条上返回行号；点在同一行的上下 16px 内也算，方便鼠标抓。"""
        for i, (rx, ry, rw, rh) in enumerate(hud.settings_slider_rects()):
            if rx - 8 <= x <= rx + rw + 8 and ry - 16 <= y <= ry + rh + 16:
                return i
        return -1

    def _set_slider(self, row: int, x: float) -> None:
        """把滑条拖到 x 对应的比例位置。"""
        rects = hud.settings_slider_rects()
        if not 0 <= row < len(rects):
            return
        rx, _ry, rw, _rh = rects[row]
        ratio = clamp01((x - rx) / max(1.0, rw - 1.0))
        if row == 0:
            self.follow = ratio
            self._apply_follow(persist=True)
        elif row == 1:
            self.calibration.min_cutoff = SMOOTH_MIN + ratio * (SMOOTH_MAX - SMOOTH_MIN)
            self._apply_handfeel(persist=True)
        elif row == 2:
            self.calibration.beta = ratio * RESPONSE_MAX
            self._apply_handfeel(persist=True)
        elif row == 3:
            self.calibration.music = ratio
            self._apply_music(persist=True)

    def _on_mouse(self, event, x, y, flags, param) -> None:
        dx, dy = self._mouse_to_design(x, y)
        self._mouse_x, self._mouse_y = int(dx), int(dy)
        w = self.world

        if event == cv2.EVENT_LBUTTONDOWN:
            # 设置面板开着时优先吃掉点击：滑条拖动、手势行捕获
            if self._settings_open and w.state != STATE_PLAYING:
                row = self._slider_row_at(dx, dy)
                if row >= 0:
                    self._settings_sel = row
                    self._drag_row = row
                    self._set_slider(row, dx)
                    return
                g = self._hit(dx, dy, hud.gesture_row_rects())
                if g >= 0:
                    self._drag_row = -1
                    self._begin_capture(g)
                    return
                self._drag_row = -1
                return
            if w.state == STATE_PAUSED:
                i = self._hit(dx, dy, hud.pause_menu_rects())
                if i >= 0:
                    self._pause_sel = i
                    self._pause_action(hud.PAUSE_ITEMS[i][1])
                return
            if w.state in (STATE_MENU, STATE_OVER):
                self._start_game()
            return

        if event == cv2.EVENT_LBUTTONUP:
            self._drag_row = -1
            return

        if event == cv2.EVENT_MOUSEMOVE:
            if self._drag_row >= 0 and self._settings_open:
                self._set_slider(self._drag_row, dx)
                return
            # 悬停高亮：鼠标扫过菜单项/滑条行就跟着选中，键盘和鼠标不打架
            if w.state == STATE_PAUSED and not self._settings_open:
                i = self._hit(dx, dy, hud.pause_menu_rects())
                if i >= 0:
                    self._pause_sel = i
            elif self._settings_open and w.state != STATE_PLAYING:
                row = self._slider_row_at(dx, dy)
                if row >= 0:
                    self._settings_sel = row
                    return
                g = self._hit(dx, dy, hud.gesture_row_rects())
                if g >= 0:
                    self._settings_sel = hud.SETTINGS_SLIDER_ROWS + g

    def _start_game(self) -> None:
        self.world.start()
        if self.scene is not None:
            self.scene.particles.clear()
            self.scene.exhaust.reset()
        self.over_time = 0.0
        self.paused_by_hand = False
        self._kbd_x = DESIGN_W * 0.5
        self._kbd_y = DESIGN_H * 0.72
        self._apply_follow()
        self.audio.set_ambient(0.30)

    # ---------------------------------------------------------------- 标定
    def _run_calibration(self) -> None:
        """交互式标定：让玩家把手在框内移动，自动收拢包围盒。"""
        if not self.vision_ok or self.camera is None:
            self._toast("无摄像头，无法标定", C_RED)
            return
        win = "手势标定 - 移动手掌覆盖全屏范围，按空格保存，ESC 取消"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 640, 480)
        xs: list[float] = []
        ys: list[float] = []
        start = time.perf_counter()
        try:
            while True:
                frame, fid = self.camera.latest()
                if frame is not None:
                    if self.tracker is not None:
                        self.tracker.submit(frame, fid)
                    h = self.tracker.latest() if self.tracker else HandFrame()
                    if h.present and h.landmarks is not None:
                        from starflight.vision.gestures import palm_center

                        c = palm_center(np.asarray(h.landmarks))
                        xs.append(float(c[0]))
                        ys.append(float(c[1]))
                    view = frame.copy()
                    if h.present and h.landmarks is not None:
                        from starflight.vision.gestures import draw_hand

                        draw_hand(view, np.asarray(h.landmarks))
                    if xs:
                        x0, x1 = np.percentile(xs, [5, 95])
                        y0, y1 = np.percentile(ys, [5, 95])
                        cv2.rectangle(
                            view,
                            (int(x0 * view.shape[1]), int(y0 * view.shape[0])),
                            (int(x1 * view.shape[1]), int(y1 * view.shape[0])),
                            (120, 255, 150),
                            2,
                        )
                        cv2.putText(
                            view, f"samples {len(xs)}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        )
                    cv2.imshow(win, view)
                k = cv2.waitKey(1) & 0xFF
                if k == 32:
                    break
                if k == 27:
                    cv2.destroyWindow(win)
                    return
                if time.perf_counter() - start > 30.0:
                    break
        finally:
            try:
                cv2.destroyWindow(win)
            except Exception:
                pass

        if len(xs) >= 30:
            x0, x1 = np.percentile(xs, [6, 94])
            y0, y1 = np.percentile(ys, [6, 94])
            if (x1 - x0) > 0.14 and (y1 - y0) > 0.14:
                # 只替换操作框，保留玩家调过的滤波/跟随参数
                self.calibration = Calibration(
                    x0=float(x0),
                    x1=float(x1),
                    y0=float(y0),
                    y1=float(y1),
                    min_cutoff=self.calibration.min_cutoff,
                    beta=self.calibration.beta,
                    follow=self.calibration.follow,
                ).clamp_box()
                self.decoder.set_calibration(self.calibration)
                self.calibration.save()
                self._toast("标定完成", C_CYAN)
                return
        self._toast("标定样本不足，保留原设置", C_AMBER)

    # ---------------------------------------------------------------- 收尾
    def _shutdown(self) -> None:
        self._save_best()
        if self.recorder is not None:
            try:
                self.recorder.release()
            except Exception:
                pass
            self.recorder = None
        if self.tracker is not None:
            self.tracker.stop()
            self.tracker = None
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        if self.scene is not None:
            try:
                self.scene.release()
            except Exception:
                pass
            self.scene = None
        if self.renderer is not None:
            try:
                self.renderer.release()
            except Exception:
                pass
            self.renderer = None
        self.audio.stop()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

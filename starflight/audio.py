"""音频：全程序化合成 + 回调式混音。

为什么不用现成音频库播 wav：
1. 实测 ``winsound`` 的异步内存播放不可用，``simpleaudio``/``pygame`` 未安装；
2. 本项目零素材，所有声音都是**内存里算出来的波形**，不需要文件 IO；
3. 回调混音器延迟极低（512 帧 @44.1kHz ≈ 11.6ms），适合射击这种节奏要求。

实现：一个常驻 ``sounddevice.OutputStream`` 回调，从若干"正在播放的声音"里
逐块累加采样。所有声音在启动时预合成成 float32 数组，播放只是指针运算。
没有音频设备时静默降级，不影响游戏。
"""

from __future__ import annotations

import math
import threading

import numpy as np

SR = 44100


# ---------------------------------------------------------------- 波形工具
def _env(n: int, attack: float = 0.005, decay: float = 0.25, power: float = 2.0) -> np.ndarray:
    """包络：线性起音 + 幂次衰减。"""
    a = max(1, int(attack * SR))
    e = np.ones(n, dtype=np.float32)
    a = min(a, n)
    e[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32)
    rest = n - a
    if rest > 0:
        t = np.linspace(0.0, 1.0, rest, dtype=np.float32)
        e[a:] = np.power(1.0 - t, power)
    return e


def _sweep(f0: float, f1: float, dur: float, curve: float = 1.0) -> np.ndarray:
    """频率扫描的正弦（相位连续积分，不会有咔哒声）。"""
    n = max(1, int(dur * SR))
    t = np.linspace(0.0, 1.0, n, dtype=np.float32) ** curve
    freq = f0 + (f1 - f0) * t
    phase = np.cumsum(freq / SR) * (2.0 * math.pi)
    return np.sin(phase).astype(np.float32)


def _noise(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-1.0, 1.0, n).astype(np.float32)


def _lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    """一阶 IIR 低通（用 lfilter 实现，比 Python 循环快几个数量级）。"""
    try:
        from scipy.signal import lfilter

        a = math.exp(-2.0 * math.pi * cutoff / SR)
        return lfilter([1.0 - a], [1.0, -a], x).astype(np.float32)
    except Exception:
        # 无 scipy 时用滑动平均近似
        k = max(1, int(SR / max(cutoff, 1.0) / 4))
        kernel = np.ones(k, dtype=np.float32) / k
        return np.convolve(x, kernel, mode="same").astype(np.float32)


def _mix(*parts: np.ndarray) -> np.ndarray:
    n = max(len(p) for p in parts)
    out = np.zeros(n, dtype=np.float32)
    for p in parts:
        out[: len(p)] += p
    return out


def _norm(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    if m > 1e-6:
        x = x * (peak / m)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- 合成音效

def synth_explosion(rng: np.random.Generator, size: float = 1.0) -> np.ndarray:
    """爆炸：噪声 + 低通 + 低频冲击。"""
    dur = 0.55 * size
    n = int(dur * SR)
    noise = _noise(n, rng)
    body = _lowpass(noise, 1400.0 / size) * _env(n, 0.004, dur, 2.6)
    thump = _sweep(150.0 / size, 38.0, dur * 0.8, 1.6) * _env(int(dur * 0.8 * SR), 0.002, dur * 0.8, 3.0)
    body = _mix(body, thump * 0.85)
    # 高频碎裂
    crack = _noise(n, rng) * _env(n, 0.001, 0.12, 5.0) * 0.30
    return _norm(_mix(body, _lowpass(crack, 7000.0)), 0.75)


def synth_pickup(rng: np.random.Generator) -> np.ndarray:
    """拾取：上行琶音（三个音）。"""
    notes = (660.0, 880.0, 1320.0)
    parts = []
    for i, f in enumerate(notes):
        n = int(0.09 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        s = np.sin(2 * math.pi * f * t) * _env(n, 0.002, 0.09, 2.0)
        s += 0.3 * np.sin(4 * math.pi * f * t) * _env(n, 0.002, 0.09, 3.0)
        parts.append(np.pad(s, (int(i * 0.055 * SR), 0)))
    return _norm(_mix(*parts), 0.6)


def synth_near_miss(rng: np.random.Generator) -> np.ndarray:
    """擦身：快速上扫的"呼"声，带一点金属感。"""
    dur = 0.22
    n = int(dur * SR)
    s = _sweep(320.0, 1500.0, dur, 0.55) * _env(n, 0.01, dur, 2.4) * 0.5
    air = _lowpass(_noise(n, rng), 3800.0) * _env(n, 0.02, dur, 2.0) * 0.45
    return _norm(_mix(s, air), 0.5)




def synth_hit(rng: np.random.Generator) -> np.ndarray:
    """船体受击：低沉撞击 + 警报扫频。"""
    dur = 0.6
    n = int(dur * SR)
    thump = _sweep(220.0, 45.0, dur * 0.7, 1.8) * _env(int(dur * 0.7 * SR), 0.002, dur * 0.7, 2.4)
    noise = _lowpass(_noise(n, rng), 900.0) * _env(n, 0.001, 0.25, 3.0) * 0.6
    alarm = _sweep(900.0, 500.0, dur, 3.0) * _env(n, 0.05, dur, 1.6) * 0.18
    return _norm(_mix(thump, noise, alarm), 0.85)


def synth_wave(rng: np.random.Generator) -> np.ndarray:
    """新波次：两个上行和弦提示。"""
    parts = []
    for i, (root, dur) in enumerate(((440.0, 0.12), (660.0, 0.18))):
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        s = (
            np.sin(2 * math.pi * root * t) * 0.5
            + np.sin(2 * math.pi * root * 1.5 * t) * 0.3
            + np.sin(2 * math.pi * root * 2.0 * t) * 0.2
        ) * _env(n, 0.01, dur, 2.0)
        parts.append(np.pad(s, (int(i * 0.10 * SR), 0)))
    return _norm(_mix(*parts), 0.5)


def synth_game_over(rng: np.random.Generator) -> np.ndarray:
    """结束：下行音阶 + 长尾。"""
    parts = []
    for i, f in enumerate((523.25, 415.30, 329.63, 220.0)):
        n = int(0.34 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        s = (np.sin(2 * math.pi * f * t) + 0.3 * np.sin(4 * math.pi * f * t)) * _env(n, 0.01, 0.34, 1.6)
        parts.append(np.pad(s, (int(i * 0.22 * SR), 0)))
    return _norm(_mix(*parts), 0.6)


def synth_click(rng: np.random.Generator) -> np.ndarray:
    """UI 点击：极短的高频脉冲。"""
    dur = 0.05
    n = int(dur * SR)
    s = _sweep(1400.0, 900.0, dur, 1.0) * _env(n, 0.001, dur, 3.0)
    return _norm(s, 0.35)


def synth_boost(rng: np.random.Generator) -> np.ndarray:
    """爆发启动：上扫的"冲"声 + 低频冲击 + 一小段空气撕裂。

    上扫走 180 -> 1400 Hz，0.42 秒；冲击 90 -> 40 Hz 打底；
    噪声只在起手 0.10 秒里出现，长了会变成白噪音。
    """
    dur = 0.42
    n = int(dur * SR)
    rise = _sweep(180.0, 1400.0, dur, 0.62) * _env(n, 0.006, dur, 1.9)
    sub = _sweep(90.0, 40.0, 0.30, 1.5) * _env(int(0.30 * SR), 0.002, 0.30, 2.6)
    sub = np.pad(sub, (0, n - sub.size))
    burst = _lowpass(_noise(n, rng), 6000.0) * _env(n, 0.001, 0.10, 4.5) * 0.5
    # 高八度的金属芯，让它在小喇叭上也听得见
    t = np.arange(n, dtype=np.float32) / SR
    core = np.sin(2 * math.pi * 1568.0 * t) * _env(n, 0.004, 0.14, 3.2) * 0.18
    return _norm(_mix(rise * 0.62, sub * 0.85, burst, core), 0.72)


def synth_boost_end(rng: np.random.Generator) -> np.ndarray:
    """爆发结束：短下扫收尾，音量比启动小，不抢戏。"""
    dur = 0.34
    n = int(dur * SR)
    fall = _sweep(760.0, 150.0, dur, 2.1) * _env(n, 0.004, dur, 2.2)
    air = _lowpass(_noise(n, rng), 2600.0) * _env(n, 0.02, dur, 2.8) * 0.28
    return _norm(_mix(fall * 0.55, air), 0.42)


def synth_ring(rng: np.random.Generator) -> np.ndarray:
    """穿过能量光环：纯、亮、带一点上扬的双音，和拾取琶音区分开。

    拾取是 660/880/1320 的三连上行，这里改成 1046.5/1568 的
    五度双音同时起、各带一个八度泛音，听感是"叮"而不是"叮叮叮"。
    """
    dur = 0.30
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    a = np.sin(2 * math.pi * 1046.5 * t) * _env(n, 0.003, dur, 1.8)
    b = np.sin(2 * math.pi * 1568.0 * t) * _env(n, 0.003, dur, 2.2) * 0.75
    shine = np.sin(2 * math.pi * 2093.0 * t) * _env(n, 0.002, 0.12, 4.0) * 0.30
    return _norm(_mix(a, b, shine), 0.62)


def synth_ring_miss(rng: np.random.Generator) -> np.ndarray:
    """从环外擦过：低闷一声，明确是"没进"，不能像奖励。"""
    dur = 0.22
    n = int(dur * SR)
    thud = _sweep(220.0, 110.0, dur, 2.4) * _env(n, 0.004, dur, 2.6)
    dull = _lowpass(_noise(n, rng), 700.0) * _env(n, 0.002, 0.12, 3.5) * 0.4
    return _norm(_mix(thud * 0.7, dull), 0.38)


def synth_combo_end(rng: np.random.Generator) -> np.ndarray:
    """连击中断：两个快速下行的短音，短到不会烦。"""
    parts = []
    for i, f in enumerate((880.0, 587.33)):
        n = int(0.11 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        s = (np.sin(2 * math.pi * f * t) + 0.25 * np.sin(4 * math.pi * f * t)) * _env(
            n, 0.003, 0.11, 2.8
        )
        parts.append(np.pad(s, (int(i * 0.075 * SR), 0)))
    return _norm(_mix(*parts), 0.34)


def synth_event_start(rng: np.random.Generator) -> np.ndarray:
    """事件开始：两声上行的号角式提示，比波次更亮更长。

    波次是 440/660 的短和弦；事件要能压过战斗噪音，所以走
    523/784/1046 的六度叠置、每声带一个八度泛音，尾巴留 0.30 秒。
    """
    parts = []
    for i, (root, dur) in enumerate(((523.25, 0.16), (783.99, 0.34))):
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        s = (
            np.sin(2 * math.pi * root * t)
            + 0.55 * np.sin(2 * math.pi * root * 1.5 * t)
            + 0.30 * np.sin(2 * math.pi * root * 2.0 * t)
        ) * _env(n, 0.008, dur, 2.0)
        parts.append(np.pad(s, (int(i * 0.13 * SR), 0)))
    rise = _sweep(300.0, 900.0, 0.30, 0.5) * _env(int(0.30 * SR), 0.02, 0.30, 2.2) * 0.35
    return _norm(_mix(*parts, rise), 0.55)


def synth_event_end(rng: np.random.Generator) -> np.ndarray:
    """事件结束：一声下行的双音，明确"回到常态"。"""
    parts = []
    for i, f in enumerate((659.25, 440.0)):
        n = int(0.18 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        s = (np.sin(2 * math.pi * f * t) + 0.3 * np.sin(4 * math.pi * f * t)) * _env(
            n, 0.004, 0.18, 2.4
        )
        parts.append(np.pad(s, (int(i * 0.12 * SR), 0)))
    return _norm(_mix(*parts), 0.42)


def synth_event_alert(rng: np.random.Generator) -> np.ndarray:
    """危险事件预警（陨石雨/暗区）：两声短促的警报脉冲。"""
    parts = []
    for i in range(2):
        dur = 0.10
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        s = np.sin(2 * math.pi * 1174.7 * t) * _env(n, 0.004, dur, 2.6)
        parts.append(np.pad(s, (int(i * 0.14 * SR), 0)))
    body = _mix(*parts)
    grit = _lowpass(_noise(body.size, rng), 3000.0) * 0.18
    return _norm(_mix(body, grit), 0.48)


def synth_ambient(rng: np.random.Generator) -> np.ndarray:
    """太空环境铺底：极低频漂移 + 微弱噪声。循环播放。"""
    dur = 6.0
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    # 几个缓慢起伏的正弦叠成"和声垫"
    drone = (
        np.sin(2 * math.pi * 55.0 * t) * 0.5
        + np.sin(2 * math.pi * 82.5 * t) * 0.25
        + np.sin(2 * math.pi * 110.0 * t) * 0.15
    )
    lfo = 0.65 + 0.35 * np.sin(2 * math.pi * 0.07 * t)
    drone = drone * lfo
    air = _lowpass(_noise(n, rng), 500.0) * 0.25
    s = (drone * 0.5 + air) * 0.5
    # 首尾交叉淡化，循环无缝
    fade = int(0.4 * SR)
    env = np.ones(n, dtype=np.float32)
    env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return _norm(s * env, 0.5)


def synth_music(rng: np.random.Generator) -> np.ndarray:
    """背景音乐：16 秒无缝循环的四小节和弦垫 + 低音 + 琶音。

    和环境铺底（``synth_ambient``）分工不同：铺底是 55Hz 的极低频嗡鸣，只
    负责"太空不是真空"的空间感；这条是真正的曲子，有和声进行和节奏，玩家
    会意识到"有音乐"。
    调性 A 小调，Am-F-C-G，60 BPM 一小节 4 秒。首尾各留 0.8 秒交叉淡化，
    循环点上两端的电平都接近零，接缝听不出来。
    """
    dur = 16.0
    n = int(dur * SR)
    out = np.zeros(n, dtype=np.float32)
    # 四个和弦 + 各自的根音（低八度）
    chords = (
        (220.00, 261.63, 329.63),   # Am
        (174.61, 220.00, 261.63),   # F
        (261.63, 329.63, 392.00),   # C
        (196.00, 246.94, 293.66),   # G
    )
    roots = (55.00, 43.65, 65.41, 49.00)
    bar = dur / len(chords)

    for ci, (notes, root) in enumerate(zip(chords, roots)):
        s0 = int(ci * bar * SR)
        m = int(bar * SR)
        if s0 + m > n:
            m = n - s0
        tt = np.arange(m, dtype=np.float32) / SR
        # 起音 0.9 秒、收尾 1.1 秒：小节之间自然起伏，不会切成硬块
        env = np.ones(m, dtype=np.float32)
        a = min(int(0.9 * SR), m)
        r = min(int(1.1 * SR), m - a)
        env[:a] = np.linspace(0.0, 1.0, a, dtype=np.float32) ** 1.5
        if r > 0:
            env[m - r:] = np.linspace(1.0, 0.0, r, dtype=np.float32) ** 1.5

        pad = np.zeros(m, dtype=np.float32)
        for f in notes:
            # 每个音加一点慢速颤音，纯正弦会读成"电子琴单音"
            vib = 0.55 * np.sin(2 * math.pi * 0.13 * tt + f * 0.01)
            pad += np.sin(2 * math.pi * f * tt + vib)
            pad += 0.22 * np.sin(4 * math.pi * f * tt)
        pad *= env * (0.62 / (len(notes) * 1.22))
        bass = np.sin(2 * math.pi * root * tt) * env * 0.40
        out[s0:s0 + m] += pad + bass

        # 琶音：一小节八个十六分，每四拍最后一个翻高八度，给一点推进感
        for k in range(8):
            f = notes[k % len(notes)] * (2.0 if k % 4 == 3 else 1.0)
            off = int(k * bar / 8.0 * SR)
            ln = min(int(0.55 * SR), m - off)
            if ln <= 8:
                continue
            ta = np.arange(ln, dtype=np.float32) / SR
            e = np.exp(-ta * 4.5) * np.minimum(1.0, ta * 180.0)
            out[s0 + off:s0 + off + ln] += np.sin(2 * math.pi * f * 2.0 * ta) * 0.15 * e

    # 两条短延迟当混响：太空里的"房间"只能是这种稀疏反射
    wet = np.zeros(n, dtype=np.float32)
    d1 = int(0.19 * SR)
    wet[d1:] = out[:-d1] * 0.30
    wet2 = np.zeros(n, dtype=np.float32)
    d2 = int(0.31 * SR)
    wet2[d2:] = out[:-d2] * 0.18
    mix = out + wet + wet2

    # 首尾交叉淡化 → 无缝循环
    fade = int(0.8 * SR)
    head = mix[:fade].copy()
    tail = mix[-fade:]
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    mix[:fade] = head * ramp + tail * (1.0 - ramp)
    mix = mix[:-fade]
    return _norm(mix, 0.72)


# ---------------------------------------------------------------- 混音器
class Audio:
    """回调式混音器。"""

    def __init__(self, enabled: bool = True, master: float = 0.7) -> None:
        self.enabled = bool(enabled)
        self.master = float(master)
        self.available = False
        self.last_error: str | None = None
        self._stream = None
        self._lock = threading.Lock()
        self._voices: list[list] = []   # [buffer, pos, gain]
        self._sounds: dict[str, np.ndarray] = {}
        self._ambient: np.ndarray | None = None
        self._ambient_pos = 0
        self._ambient_gain = 0.0
        self._ambient_target = 0.28
        # 背景音乐：独立一条轨、独立音量。和环境铺底分开的理由是玩家只想关
        # 音乐时不该把"太空底噪"一起关掉，反过来也一样。
        self._music: np.ndarray | None = None
        self._music_pos = 0
        self._music_gain = 0.0
        self._music_target = 0.55
        self._muted = False
        self._peak = 0.0

    # ---------------------------------------------------------------- 启动
    def start(self) -> bool:
        if not self.enabled:
            return False
        try:
            import sounddevice as sd

            rng = np.random.default_rng(2024)
            self._sounds = {
                "explode": synth_explosion(rng, 1.0),
                "explode_big": synth_explosion(rng, 1.6),
                "pickup": synth_pickup(rng),
                "near_miss": synth_near_miss(rng),
                "hit": synth_hit(rng),
                "wave": synth_wave(rng),
                "over": synth_game_over(rng),
                "click": synth_click(rng),
                "boost": synth_boost(rng),
                "boost_end": synth_boost_end(rng),
                "ring": synth_ring(rng),
                "ring_miss": synth_ring_miss(rng),
                "combo_end": synth_combo_end(rng),
                "event_start": synth_event_start(rng),
                "event_end": synth_event_end(rng),
                "event_alert": synth_event_alert(rng),
            }
            self._ambient = synth_ambient(rng)
            self._music = synth_music(rng)

            self._stream = sd.OutputStream(
                samplerate=SR,
                channels=1,
                dtype="float32",
                blocksize=512,
                callback=self._callback,
                latency="low",
            )
            self._stream.start()
            self.available = True
            self.last_error = None
            return True
        except Exception as exc:
            self.available = False
            self.last_error = f"音频不可用: {exc}"
            self._stream = None
            return False

    def stop(self) -> None:
        st, self._stream = self._stream, None
        if st is not None:
            try:
                st.stop()
                st.close()
            except Exception:
                pass
        self.available = False

    # ---------------------------------------------------------------- 播放
    def play(self, name: str, gain: float = 1.0, pitch: float = 1.0) -> None:
        if not self.available or self._muted:
            return
        buf = self._sounds.get(name)
        if buf is None or len(buf) == 0:
            return
        if abs(pitch - 1.0) > 0.02:
            # 变速变调（线性插值重采样）
            n = max(1, int(len(buf) / pitch))
            idx = np.linspace(0, len(buf) - 1, n).astype(np.float32)
            lo = np.floor(idx).astype(np.int32)
            hi = np.minimum(lo + 1, len(buf) - 1)
            fr = idx - lo
            buf = (buf[lo] * (1.0 - fr) + buf[hi] * fr).astype(np.float32)
        with self._lock:
            # 限制同时发声数，避免叠加爆音
            if len(self._voices) > 24:
                self._voices.pop(0)
            self._voices.append([buf, 0, float(gain)])

    def set_ambient(self, level: float) -> None:
        self._ambient_target = max(0.0, min(1.0, level))

    def set_music(self, level: float) -> None:
        """背景音乐音量 0..1。0 时回调里直接跳过整条轨，不做无用累加。"""
        self._music_target = max(0.0, min(1.0, level))

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self._muted:
            with self._lock:
                self._voices.clear()

    def toggle_mute(self) -> bool:
        self.set_muted(not self._muted)
        return self._muted

    # ---------------------------------------------------------------- 回调
    def _callback(self, outdata, frames, time_info, status) -> None:
        try:
            mix = np.zeros(frames, dtype=np.float32)

            # 环境铺底（循环）
            amb = self._ambient
            if amb is not None and len(amb) > 0:
                self._ambient_gain += (self._ambient_target - self._ambient_gain) * 0.02
                pos = self._ambient_pos
                need = frames
                while need > 0:
                    take = min(need, len(amb) - pos)
                    mix[:take] += amb[pos : pos + take] * self._ambient_gain
                    need -= take
                    pos += take
                    if pos >= len(amb):
                        pos = 0
                self._ambient_pos = pos

            # 背景音乐（循环）——与铺底各自独立音量，玩家可以只留一个
            mus = self._music
            if mus is not None and len(mus) > 0:
                self._music_gain += (self._music_target - self._music_gain) * 0.02
                if self._music_gain > 0.0005:
                    pos = self._music_pos
                    need = frames
                    while need > 0:
                        take = min(need, len(mus) - pos)
                        mix[:take] += mus[pos : pos + take] * self._music_gain
                        need -= take
                        pos += take
                        if pos >= len(mus):
                            pos = 0
                    self._music_pos = pos

            # 活跃音效
            with self._lock:
                voices = self._voices
                dead = []
                for vi, (buf, pos, gain) in enumerate(voices):
                    if pos >= len(buf):
                        dead.append(vi)
                        continue
                    take = min(frames, len(buf) - pos)
                    mix[:take] += buf[pos : pos + take] * gain
                    voices[vi][1] = pos + take
                    if voices[vi][1] >= len(buf):
                        dead.append(vi)
                for vi in reversed(dead):
                    voices.pop(vi)

            np.clip(mix * self.master, -1.0, 1.0, out=mix)
            outdata[:, 0] = mix
            self._peak = float(np.max(np.abs(mix))) if frames else 0.0
        except Exception:
            outdata.fill(0.0)

    @property
    def voices(self) -> int:
        with self._lock:
            return len(self._voices)

    def __enter__(self) -> "Audio":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

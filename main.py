"""程序入口：参数解析 + 环境自检 + 启动。

用法::

    python main.py                 # 正常启动（摄像头 + 手势）
    python main.py --no-camera     # 只用键盘
    python main.py --autoplay      # 自动演示（录屏/给朋友看）
    python main.py --calibrate     # 启动后先做手势标定
    python main.py --fullscreen
    python main.py --record demo.mp4
"""

from __future__ import annotations

import argparse
import os
import sys

# 让 `python main.py` 和 `python -m main` 都能正确导入包
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="starflight",
        description="星际飞船 · 手势体感躲避游戏",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--width", type=int, default=1280, help="窗口宽度")
    p.add_argument("--height", type=int, default=720, help="窗口高度")
    p.add_argument("--fullscreen", action="store_true", help="全屏")
    p.add_argument("--fps", type=int, default=60, help="帧率上限")
    p.add_argument("--camera", type=int, default=0, help="摄像头索引")
    p.add_argument("--no-camera", action="store_true", help="不启动摄像头（纯键盘）")
    p.add_argument("--no-mirror", action="store_true", help="摄像头不镜像")
    p.add_argument("--no-audio", action="store_true", help="静音启动")
    p.add_argument("--no-pip", action="store_true", help="不显示摄像头画中画")
    p.add_argument("--autoplay", action="store_true", help="自动驾驶演示")
    p.add_argument("--calibrate", action="store_true", help="启动后立即做手势标定")
    p.add_argument("--debug", action="store_true", help="显示调试信息")
    p.add_argument("--record", default="", help="录制到 mp4 文件")
    p.add_argument("--seed", type=int, default=0, help="随机种子（0=随机）")
    p.add_argument(
        "--follow",
        type=float,
        default=None,
        help="跟随速度档位 0.0~1.0（越大越跟手；不填则用上次存档）",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from starflight.config import Config

    cfg = Config(
        width=args.width,
        height=args.height,
        fullscreen=args.fullscreen,
        fps=args.fps,
        camera_index=args.camera,
        use_camera=not args.no_camera,
        mirror=not args.no_mirror,
        show_pip=not args.no_pip,
        debug=args.debug,
        record=args.record,
        seed=args.seed,
        autoplay=args.autoplay,
        force_calibrate=args.calibrate,
        no_audio=args.no_audio,
    )
    if args.follow is not None:
        cfg.follow = max(0.0, min(1.0, float(args.follow)))
        # 命令行显式指定时，覆盖存档（否则存档里的旧值会盖掉用户的意图）
        cfg.follow_override = True

    # 提前导入 cv2，给出比 traceback 更友好的错误
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("[错误] 缺少 opencv-python，请运行: pip install opencv-python", file=sys.stderr)
        return 2
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("[错误] 缺少 numpy，请运行: pip install numpy", file=sys.stderr)
        return 2

    from app import App

    app = App(cfg)
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

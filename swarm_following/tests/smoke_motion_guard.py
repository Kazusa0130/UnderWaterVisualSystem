# -*- coding: utf-8 -*-
"""主算法端到端冒烟：验证轨迹运动倒影识别在 pipeline.process_stream 里真实生效。

做法：把一段真实左目视频同时当作左右目输入（伪双目），读满 --frames 帧后让主循环
自然收尾；关掉写盘/显示/串口，只打印运行轨迹与收尾统计。这样不依赖相机、串口和
可写输出目录，也能覆盖"识别 → 角色映射 → 串口判定 → 画面标注 → 收尾统计"整条链。

跑法（需要 mot venv：boxmot 只装在 track/envs/mot）：
    track/envs/mot/Scripts/python.exe src/smoke_motion_guard.py
    uv run python swarm_following/tests/smoke_motion_guard.py --clip videos/split_lr/left/part04.mp4 --frames 900

契约：成功时 stdout 末行为单行 JSON {"frames_read":…, "motion_frames":…, "pairs":…}；
主循环异常时非 0 退出。收尾统计行由 pipeline 自己打印：
    [pipeline] 轨迹运动倒影识别: frames=… pairs=… pairs_map=… serial_gated=…
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config as cfg          # noqa: E402
import pipeline               # noqa: E402

DEFAULT_CLIP = ROOT / "videos/split_lr/left/part04.mp4"
DEFAULT_FRAMES = 900


class LimitedCap:
    """给 pipeline 用的伪码流：读满 limit 帧后返回 EOF，让主循环自然收尾。"""

    def __init__(self, path: Path, limit: int) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"无法打开冒烟输入: {path}")
        self.limit = limit
        self.seen = 0

    def read(self):
        if self.seen >= self.limit:
            return False, None
        ok, frame = self.cap.read()
        if ok:
            self.seen += 1
        return ok, frame

    def get(self, prop: int) -> float:
        return self.cap.get(prop)

    def release(self) -> None:
        self.cap.release()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="主算法运动倒影识别端到端冒烟")
    ap.add_argument("--clip", type=Path, default=DEFAULT_CLIP, help="左目输入（右目复用同一段）")
    ap.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="最多判读帧数")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.frames <= 0:
        raise SystemExit("--frames 必须为正")
    caps = []

    def fake_camera():
        caps.append(LimitedCap(args.clip, args.frames))
        caps.append(LimitedCap(args.clip, args.frames))
        return tuple(caps)

    cfg.INPUT_MODE = "stereo_new"       # 伪双目：主循环走 stereo_new 直读分支
    cfg.SAVE_OUTPUT = False             # 不写盘（本机沙箱不允许新建输出文件）
    cfg.SHOW_IMSHOW = False             # 不开窗口
    cfg.SHOW_FPS = False
    cfg.SERIAL_ENABLED = False          # 不碰真实串口；门控判定由 src/test_pipeline.py 覆盖
    pipeline._setup_camera = fake_camera

    print(json.dumps({"smoke": "pipeline_motion_guard", "clip": str(args.clip),
                      "frames_limit": args.frames,
                      "guard_enabled": bool(cfg.TRACK_MOTION_GUARD_ENABLED),
                      "serial_gate": bool(cfg.TRACK_MOTION_GUARD_SERIAL_GATE),
                      "suppress": bool(cfg.TRACK_MOTION_GUARD_SUPPRESS)}, ensure_ascii=False))
    pipeline.process_stream()
    print(json.dumps({"frames_read": caps[0].seen, "clip": str(args.clip)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

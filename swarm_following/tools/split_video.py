# -*- coding: utf-8 -*-
"""将双目视频按帧数均分为 15 段。

旧模式（默认，无新参数时，行为不变）：
    将 videos/following_data1.mp4（1280x480@20fps, 5308 帧, FMP4, 左右并排双目）
    按帧数均分为 15 段：前 14 段各 354 帧、末段 352 帧（354*14+352=5308）。
    - 默认模式：执行拆分，输出 videos/split/following_data1_part01.mp4 ... part15.mp4，
      用 cv2 以 mp4v 重新编码，保持 1280x480@20fps 与并排布局不变。
    - --verify 模式：校验 15 个输出文件存在、分辨率 1280x480、fps≈20、
      逐段实际解码帧数符合预期且总和 == 5308，打印 JSON 摘要；
      全部通过退出码 0，否则退出码 1。

新模式（新双目视频 videos/left.mp4v 与 videos/right.mp4v，640x480@30fps, 26814 帧,
h264, 左右目帧级同步，画面正立无需翻转）：
    - 单目拆分：--source <视频> --prefix left|right --parts 15 --out-dir videos/split_lr
      按帧数均分为 15 段：前 14 段各 1788 帧、末段 1782 帧（1788*14+1782=26814），
      输出 <out-dir>/<prefix>/part01.mp4 ... part15.mp4（两位数编号保证排序），
      cv2 以 mp4v 重编码，保持 640x480@30fps。
    - 双目校验：--verify-stereo --out-dir videos/split_lr
      校验 left/ 与 right/ 各 15 个文件存在、逐段帧数 left==right（且符合
      1788x14+1782 的分布）、左右各自总和 == 26814、分辨率 640x480、fps≈30，
      打印 JSON 摘要；全部通过退出码 0，否则退出码 1。

拆分方式为对源视频单遍顺序读取、逐帧写入当前段：每个源帧恰好写入一次，
保证各段连续、不重叠、不丢帧。左右目对同一帧号使用完全相同的分段边界，
故 left/partK 与 right/partK 逐帧对应。
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

# 路径均相对项目根（src/ 的上一级），不依赖当前工作目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_VIDEO = PROJECT_ROOT / "videos" / "following_data1.mp4"
OUT_DIR = PROJECT_ROOT / "videos" / "split"
STEM = "following_data1"

N_SEGMENTS = 15
EXPECTED_COUNTS = [354] * 14 + [352]  # 末段 352 帧
EXPECTED_TOTAL = 5308
EXPECTED_WIDTH, EXPECTED_HEIGHT = 1280, 480
FPS = 20.0
FPS_TOL = 0.1  # fps≈20 的容差
FOURCC = "mp4v"  # 本机 OpenCV 4.12 实测 avc1 缺 OpenH264 库不可写，mp4v 可写


def part_path(i: int) -> Path:
    """第 i 段（1 基）输出路径，两位数编号保证文件名排序。"""
    return OUT_DIR / f"{STEM}_part{i:02d}.mp4"


def source_props():
    cap = cv2.VideoCapture(str(SRC_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开源视频: {SRC_VIDEO}")
    props = {
        "frame_count": int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT))),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return props


def split() -> int:
    props = source_props()
    if (props["width"], props["height"]) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
        print(
            f"[错误] 源分辨率 {props['width']}x{props['height']} "
            f"与预期 {EXPECTED_WIDTH}x{EXPECTED_HEIGHT} 不符",
            file=sys.stderr,
        )
        return 1
    if sum(EXPECTED_COUNTS) != EXPECTED_TOTAL:
        print("[错误] 分段帧数配置之和不等于 5308", file=sys.stderr)
        return 1
    if props["frame_count"] != EXPECTED_TOTAL:
        print(
            f"[错误] 源容器帧数 {props['frame_count']} 与预期 {EXPECTED_TOTAL} 不符",
            file=sys.stderr,
        )
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*FOURCC)
    cap = cv2.VideoCapture(str(SRC_VIDEO))
    writer = None
    seg_idx = 0            # 当前段下标（0 基）
    written_in_seg = 0     # 当前段已写入帧数
    total_read = 0
    per_seg_written = [0] * N_SEGMENTS

    try:
        while True:
            if seg_idx >= N_SEGMENTS:
                break
            if writer is None:
                writer = cv2.VideoWriter(
                    str(part_path(seg_idx + 1)),
                    fourcc,
                    FPS,
                    (EXPECTED_WIDTH, EXPECTED_HEIGHT),
                )
                if not writer.isOpened():
                    raise RuntimeError(
                        f"VideoWriter 打开失败: {part_path(seg_idx + 1)} (fourcc={FOURCC})"
                    )
                written_in_seg = 0

            ret, frame = cap.read()
            if not ret or frame is None:
                raise RuntimeError(
                    f"源视频在第 {total_read} 帧处提前结束（已读 {total_read} 帧，"
                    f"预期 {EXPECTED_TOTAL} 帧），存在丢帧风险，中止拆分"
                )
            if frame.shape[0] != EXPECTED_HEIGHT or frame.shape[1] != EXPECTED_WIDTH:
                raise RuntimeError(
                    f"第 {total_read} 帧尺寸 {frame.shape[1]}x{frame.shape[0]} 异常"
                )
            writer.write(frame)
            total_read += 1
            written_in_seg += 1

            if written_in_seg == EXPECTED_COUNTS[seg_idx]:
                writer.release()
                per_seg_written[seg_idx] = written_in_seg
                writer = None
                seg_idx += 1
    finally:
        if writer is not None:
            writer.release()
        cap.release()

    if total_read != EXPECTED_TOTAL or per_seg_written != EXPECTED_COUNTS:
        print(
            f"[错误] 拆分结果异常: total_read={total_read}, "
            f"per_seg_written={per_seg_written}",
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "mode": "split",
                "source": str(SRC_VIDEO.relative_to(PROJECT_ROOT)),
                "fourcc": FOURCC,
                "segments": [
                    {
                        "index": i + 1,
                        "file": str(part_path(i + 1).relative_to(PROJECT_ROOT)),
                        "frames": n,
                    }
                    for i, n in enumerate(per_seg_written)
                ],
                "total_frames": total_read,
                "expected_total": EXPECTED_TOTAL,
                "status": "ok",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def verify() -> int:
    report = {
        "mode": "verify",
        "source": str(SRC_VIDEO.relative_to(PROJECT_ROOT)),
        "expected_total": EXPECTED_TOTAL,
        "segments": [],
        "checks": {},
        "status": "ok",
        "exit_code": 0,
    }
    ok = True

    # 1) 15 个文件都存在
    missing = [str(part_path(i + 1).relative_to(PROJECT_ROOT)) for i in range(N_SEGMENTS) if not part_path(i + 1).is_file()]
    report["checks"]["all_files_exist"] = not missing
    if missing:
        ok = False
        report["missing_files"] = missing

    total = 0
    counts_ok = True
    res_ok = True
    fps_ok = True
    for i in range(N_SEGMENTS):
        path = part_path(i + 1)
        seg = {
            "index": i + 1,
            "file": str(path.relative_to(PROJECT_ROOT)),
            "expected_frames": EXPECTED_COUNTS[i],
            "exists": path.is_file(),
        }
        if path.is_file():
            cap = cv2.VideoCapture(str(path))
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                # 实际逐帧解码计数，比容器元数据更严格
                n = 0
                while True:
                    ret, _ = cap.read()
                    if not ret:
                        break
                    n += 1
                cap.release()
                seg.update({"frames": n, "width": w, "height": h, "fps": round(fps, 4)})
                total += n
                if n != EXPECTED_COUNTS[i]:
                    counts_ok = False
                if (w, h) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
                    res_ok = False
                if abs(fps - FPS) > FPS_TOL:
                    fps_ok = False
            else:
                seg.update({"frames": None, "width": None, "height": None, "fps": None, "error": "无法打开"})
                counts_ok = res_ok = fps_ok = False
        seg["ok"] = (
            seg.get("exists", False)
            and seg.get("frames") == EXPECTED_COUNTS[i]
            and (seg.get("width"), seg.get("height")) == (EXPECTED_WIDTH, EXPECTED_HEIGHT)
            and seg.get("fps") is not None
            and abs(seg["fps"] - FPS) <= FPS_TOL
        )
        ok = ok and seg["ok"]
        report["segments"].append(seg)

    total_ok = total == EXPECTED_TOTAL
    ok = ok and counts_ok and res_ok and fps_ok and total_ok
    report["checks"].update(
        {
            "frame_counts_match": counts_ok,
            "resolution_1280x480": res_ok,
            "fps_approx_20": fps_ok,
            "total_frames": total,
            "total_equals_5308": total_ok,
        }
    )
    if not ok:
        report["status"] = "failed"
        report["exit_code"] = 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report["exit_code"]


# ---------------------------------------------------------------------------
# 新模式：新双目视频（left.mp4v / right.mp4v，640x480@30fps, 26814 帧, h264,
# 帧级同步，画面正立）。常量与旧模式相互独立，旧默认行为不受影响。
# ---------------------------------------------------------------------------
STEREO_EXPECTED_TOTAL = 26814
STEREO_WIDTH, STEREO_HEIGHT = 640, 480
STEREO_FPS = 30.0
STEREO_FPS_TOL = 0.1  # fps≈30 的容差
STEREO_DEFAULT_PARTS = 15
STEREO_DEFAULT_OUT_DIR = PROJECT_ROOT / "videos" / "split_lr"
STEREO_FOURCC = "mp4v"  # 本机 OpenCV 4.12 实测 avc1 缺 OpenH264 库不可写，mp4v 可写


def distribute_counts(total: int, parts: int) -> list:
    """按帧数把 total 帧均分为 parts 段：每段 ceil(total/parts) 帧，末段补差。

    例：total=26814, parts=15 -> 前 14 段各 1788 帧、末段 1782 帧；
        total=5308,  parts=15 -> 前 14 段各 354 帧、末段 352 帧（与旧配置一致）。
    """
    if parts < 1:
        raise ValueError(f"段数必须 >= 1，收到 {parts}")
    per = -(-total // parts)  # ceil(total / parts)
    counts = [per] * parts
    counts[-1] = total - per * (parts - 1)
    if counts[-1] <= 0:
        raise ValueError(f"帧数无法分为 {parts} 段: total={total}")
    return counts


def stereo_part_path(out_dir: Path, prefix: str, i: int) -> Path:
    """新模式第 i 段（1 基）输出路径：<out-dir>/<prefix>/partNN.mp4，两位数编号。"""
    return out_dir / prefix / f"part{i:02d}.mp4"


def split_stereo(source: Path, prefix: str, parts: int, out_dir: Path) -> int:
    """单目拆分：源视频顺序单遍读入，按相同帧边界写入 parts 个分段文件。"""
    try:
        counts = distribute_counts(STEREO_EXPECTED_TOTAL, parts)
    except ValueError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        print(f"[错误] 无法打开源视频: {source}", file=sys.stderr)
        return 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_container = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if (width, height) != (STEREO_WIDTH, STEREO_HEIGHT):
        print(
            f"[错误] 源分辨率 {width}x{height} 与预期 "
            f"{STEREO_WIDTH}x{STEREO_HEIGHT} 不符",
            file=sys.stderr,
        )
        cap.release()
        return 1
    if abs(fps - STEREO_FPS) > STEREO_FPS_TOL:
        print(
            f"[错误] 源 fps {fps} 与预期 {STEREO_FPS} 不符",
            file=sys.stderr,
        )
        cap.release()
        return 1
    if n_container != STEREO_EXPECTED_TOTAL:
        print(
            f"[错误] 源容器帧数 {n_container} 与预期 {STEREO_EXPECTED_TOTAL} 不符",
            file=sys.stderr,
        )
        cap.release()
        return 1

    (out_dir / prefix).mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*STEREO_FOURCC)
    writer = None
    seg_idx = 0            # 当前段下标（0 基）
    written_in_seg = 0     # 当前段已写入帧数
    total_read = 0
    per_seg_written = [0] * parts

    try:
        while seg_idx < parts:
            if writer is None:
                out_path = stereo_part_path(out_dir, prefix, seg_idx + 1)
                writer = cv2.VideoWriter(
                    str(out_path),
                    fourcc,
                    fps,
                    (STEREO_WIDTH, STEREO_HEIGHT),
                )
                if not writer.isOpened():
                    raise RuntimeError(
                        f"VideoWriter 打开失败: {out_path} (fourcc={STEREO_FOURCC})"
                    )
                written_in_seg = 0

            ret, frame = cap.read()
            if not ret or frame is None:
                raise RuntimeError(
                    f"源视频在第 {total_read} 帧处提前结束（已读 {total_read} 帧，"
                    f"预期 {STEREO_EXPECTED_TOTAL} 帧），存在丢帧风险，中止拆分"
                )
            if frame.shape[0] != STEREO_HEIGHT or frame.shape[1] != STEREO_WIDTH:
                raise RuntimeError(
                    f"第 {total_read} 帧尺寸 {frame.shape[1]}x{frame.shape[0]} 异常"
                )
            writer.write(frame)
            total_read += 1
            written_in_seg += 1

            if written_in_seg == counts[seg_idx]:
                writer.release()
                per_seg_written[seg_idx] = written_in_seg
                writer = None
                seg_idx += 1
    finally:
        if writer is not None:
            writer.release()
        cap.release()

    if total_read != STEREO_EXPECTED_TOTAL or per_seg_written != counts:
        print(
            f"[错误] 拆分结果异常: total_read={total_read}, "
            f"per_seg_written={per_seg_written}",
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "mode": "split_stereo_side",
                "source": str(source),
                "prefix": prefix,
                "fourcc": STEREO_FOURCC,
                "segments": [
                    {
                        "index": i + 1,
                        "file": str(
                            stereo_part_path(out_dir, prefix, i + 1).relative_to(PROJECT_ROOT)
                        ),
                        "frames": n,
                    }
                    for i, n in enumerate(per_seg_written)
                ],
                "total_frames": total_read,
                "expected_total": STEREO_EXPECTED_TOTAL,
                "status": "ok",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def verify_stereo(out_dir: Path, parts: int) -> int:
    """双目校验：左右各 parts 个文件、逐段帧数 left==right、各自总和 26814、
    分辨率 640x480、fps≈30；打印 JSON 摘要，全部通过退出码 0 否则 1。"""
    try:
        expected_counts = distribute_counts(STEREO_EXPECTED_TOTAL, parts)
    except ValueError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 1

    report = {
        "mode": "verify_stereo",
        "out_dir": str(out_dir),
        "expected_total_per_side": STEREO_EXPECTED_TOTAL,
        "expected_counts": expected_counts,
        "sides": {},
        "checks": {},
        "status": "ok",
        "exit_code": 0,
    }
    ok = True
    frames_by_side = {}

    for prefix in ("left", "right"):
        segments = []
        per_side_frames = []
        missing = []
        for i in range(parts):
            path = stereo_part_path(out_dir, prefix, i + 1)
            seg = {
                "index": i + 1,
                "file": str(path),
                "expected_frames": expected_counts[i],
                "exists": path.is_file(),
            }
            if path.is_file():
                cap = cv2.VideoCapture(str(path))
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    # 实际逐帧解码计数，比容器元数据更严格
                    n = 0
                    while True:
                        ret, _ = cap.read()
                        if not ret:
                            break
                        n += 1
                    cap.release()
                    seg.update({"frames": n, "width": w, "height": h, "fps": round(fps, 4)})
                    per_side_frames.append(n)
                    if n != expected_counts[i]:
                        ok = False
                    if (w, h) != (STEREO_WIDTH, STEREO_HEIGHT):
                        ok = False
                    if abs(fps - STEREO_FPS) > STEREO_FPS_TOL:
                        ok = False
                else:
                    seg.update(
                        {"frames": None, "width": None, "height": None, "fps": None, "error": "无法打开"}
                    )
                    per_side_frames.append(None)
                    ok = False
            else:
                missing.append(str(path))
                per_side_frames.append(None)
                ok = False
            segments.append(seg)
        frames_by_side[prefix] = per_side_frames
        report["sides"][prefix] = {
            "segments": segments,
            "frames": per_side_frames,
            "total": sum(f for f in per_side_frames if f is not None),
            "missing_files": missing,
        }

    left_frames = frames_by_side["left"]
    right_frames = frames_by_side["right"]
    per_seg_match = all(
        lf is not None and lf == rf for lf, rf in zip(left_frames, right_frames)
    )
    left_total = report["sides"]["left"]["total"]
    right_total = report["sides"]["right"]["total"]
    totals_ok = left_total == STEREO_EXPECTED_TOTAL and right_total == STEREO_EXPECTED_TOTAL
    if not per_seg_match or not totals_ok:
        ok = False

    report["checks"] = {
        "files_15_per_side": not report["sides"]["left"]["missing_files"]
        and not report["sides"]["right"]["missing_files"],
        "per_segment_frames_left_equals_right": per_seg_match,
        "left_total_frames": left_total,
        "right_total_frames": right_total,
        "each_side_total_equals_26814": totals_ok,
        "per_segment_matches_expected_distribution": all(
            f == e for f, e in zip(left_frames, expected_counts)
        )
        and all(f == e for f, e in zip(right_frames, expected_counts)),
        "resolution_640x480": all(
            (s.get("width"), s.get("height")) == (STEREO_WIDTH, STEREO_HEIGHT)
            for side in report["sides"].values()
            for s in side["segments"]
            if s["exists"]
        ),
        "fps_approx_30": all(
            s.get("fps") is not None and abs(s["fps"] - STEREO_FPS) <= STEREO_FPS_TOL
            for side in report["sides"].values()
            for s in side["segments"]
            if s["exists"]
        ),
    }
    if not ok:
        report["status"] = "failed"
        report["exit_code"] = 1

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report["exit_code"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="按帧数均分双目视频为 15 段（旧默认 following_data1；新模式支持 left/right 单目拆分与双目校验）"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="旧模式：校验 videos/split/ 下 15 个 following_data1 输出文件，打印 JSON 摘要",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="新模式：待拆分的单目源视频（如 videos/left.mp4v），相对路径以项目根解析",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        choices=("left", "right"),
        default=None,
        help="新模式：输出子目录名 left|right",
    )
    parser.add_argument(
        "--parts",
        type=int,
        default=STEREO_DEFAULT_PARTS,
        help="新模式：段数（默认 15）",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="新模式：输出根目录（默认 videos/split_lr），相对路径以项目根解析",
    )
    parser.add_argument(
        "--verify-stereo",
        action="store_true",
        help="新模式：校验 <out-dir>/left 与 <out-dir>/right 各 15 段，打印 JSON 摘要",
    )
    args = parser.parse_args()

    # 新模式分发：出现任一新参数即进入新模式；否则保持旧默认行为不变
    if args.verify_stereo or args.source is not None or args.prefix is not None:
        out_dir = Path(args.out_dir) if args.out_dir else STEREO_DEFAULT_OUT_DIR
        if not out_dir.is_absolute():
            out_dir = (PROJECT_ROOT / out_dir).resolve()
        if args.verify_stereo:
            return verify_stereo(out_dir, args.parts)
        if args.source is None or args.prefix is None:
            print("[错误] 单目拆分需要同时提供 --source 与 --prefix", file=sys.stderr)
            return 2
        source = Path(args.source)
        if not source.is_absolute():
            source = (PROJECT_ROOT / source).resolve()
        if not source.is_file():
            print(f"[错误] 源视频不存在: {source}", file=sys.stderr)
            return 2
        return split_stereo(source, args.prefix, args.parts, out_dir)

    if sum(EXPECTED_COUNTS) != EXPECTED_TOTAL:
        print("[错误] 分段帧数配置之和不等于 5308", file=sys.stderr)
        return 1
    if args.verify:
        return verify()
    return split()


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""motion_clip_inspector.py — 微观动力学切片与高频密集抽帧分析器。

专门服务于：
1. Mode 2 (原生交互端到端)：裁剪指定实操区间的小体积 MP4，直接投喂给 Gemini 原生多模态。
2. Mode 3 (视听动力学动效卡点)：对 1~5 秒微观片段以 10~15 FPS 密集抽帧，计算视觉动能曲线与瞬态变化率。
3. Mode 4 (混合协作变焦)：根据章节索引定向变焦放大。

用法：
  python motion_clip_inspector.py <视频或BV号> --from 01:20 --to 01:25 [--fps 10] [--motion]
  python motion_clip_inspector.py <视频或BV号> --at 01:23 [--span 4] [--fps 10] [--motion]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# 确保 UTF-8 输出
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

TOOLS_DIR = Path(__file__).resolve().parent
WORKSPACE = TOOLS_DIR.parent

# 引入基础解析工具
sys.path.insert(0, str(TOOLS_DIR))
try:
    from video_digest import (
        _find_ffmpeg,
        _find_ffprobe,
        normalize_input,
        resolve_input,
        sub_time,
        secs,
        sha12,
        run,
    )
except ImportError:
    def _find_ffmpeg():
        for cand in (
            os.environ.get("VIDEO_DIGEST_FFMPEG"),
            r"E:\tools\ffmpeg-2025-04-14-git-3b2a9410ef-full_build\bin\ffmpeg.exe",
        ):
            if cand and Path(cand).exists():
                return cand
        return shutil.which("ffmpeg") or "ffmpeg"

    def _find_ffprobe():
        ff = _find_ffmpeg()
        p = Path(ff).with_name("ffprobe.exe")
        return str(p) if p.exists() else "ffprobe"

    def sub_time(s: str) -> float:
        s = s.strip().replace(",", ".")
        m = re.match(r"(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)$", s)
        if not m:
            return float(s) if s.replace(".", "", 1).isdigit() else 0.0
        return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))

    def secs(t: float) -> str:
        t = max(0.0, float(t))
        m, s = divmod(int(t), 60)
        h, m = divmod(m, 60)
        return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    def run(cmd: list[str], timeout: int | None = None) -> str:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        if p.returncode != 0:
            raise RuntimeError(f"{cmd[0]} 失败({p.returncode}): {p.stderr[-400:]}")
        return p.stdout


def compute_frame_motion_energy(frames: list[Path]) -> list[dict]:
    """通过相邻帧像素差异计算视觉动能强度与加速度变化。"""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return []

    if len(frames) < 2:
        return []

    records = []
    prev_arr = None

    for idx, fpath in enumerate(frames):
        im = Image.open(fpath).convert("L").resize((160, 90), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)

        if prev_arr is None:
            # 首帧作为基准能量 0
            records.append({
                "frame_idx": idx,
                "file": fpath.name,
                "energy": 0.0,
                "acceleration": 0.0,
            })
        else:
            # 相邻帧绝对像素位移均值
            diff = np.abs(arr - prev_arr)
            # 动能度量：高差分像素权重更高（平方和均值）
            energy = float(np.mean(diff ** 2) / 100.0)
            prev_energy = records[-1]["energy"]
            acc = round(energy - prev_energy, 4)

            records.append({
                "frame_idx": idx,
                "file": fpath.name,
                "energy": round(energy, 4),
                "acceleration": acc,
            })

        prev_arr = arr

    return records


def inspect_clip(
    src: str,
    start_sec: float,
    end_sec: float,
    fps: int = 10,
    with_motion: bool = True,
    out_dir: Path | None = None,
) -> dict:
    if end_sec <= start_sec:
        end_sec = start_sec + 3.0

    duration = end_sec - start_sec

    # 准备临时工作区或缓存区
    work_base = WORKSPACE / "_digest_cache"
    work_base.mkdir(parents=True, exist_ok=True)

    # 1. 解析/下载源媒体
    # 若为本地文件直接使用
    p = Path(src).expanduser().resolve()
    if p.exists() and p.is_file():
        media_path = p
        media_id = p.stem
    else:
        # 网络链接或 BV
        from video_digest import resolve_input
        media_path, meta = resolve_input(src, work_base)
        media_id = meta.get("id", "clip_source")

    # 2. 计算输出目录
    tag_time = f"{int(start_sec):04d}_{int(end_sec):04d}"
    if out_dir is None:
        target_dir = work_base / f"{media_id[:12]}" / "clips" / f"clip_{tag_time}"
    else:
        target_dir = Path(out_dir)

    target_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = target_dir / "dense_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    ff = _find_ffmpeg()

    # 3. 裁剪短视频切片 clip.mp4
    clip_mp4 = target_dir / f"clip_{tag_time}.mp4"
    cmd_cut = [
        ff, "-hide_banner", "-v", "error", "-y",
        "-ss", f"{start_sec:.3f}",
        "-to", f"{end_sec:.3f}",
        "-i", str(media_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac",
        str(clip_mp4)
    ]
    run(cmd_cut, timeout=300)

    # 4. 高频密集抽帧
    # 命名规范：frame_%04d.jpg，并记录时间戳映射
    cmd_frames = [
        ff, "-hide_banner", "-v", "error", "-y",
        "-i", str(clip_mp4),
        "-vf", f"fps={fps},scale='min(1280,iw)':-2",
        "-q:v", "3",
        str(frames_dir / "frame_%04d.jpg")
    ]
    run(cmd_frames, timeout=300)

    extracted_frames = sorted(list(frames_dir.glob("frame_*.jpg")))

    # 5. 计算带毫秒时间戳的元数据
    frame_meta = []
    for idx, f in enumerate(extracted_frames):
        cur_t = start_sec + (idx / float(fps))
        frame_meta.append({
            "index": idx,
            "filename": f.name,
            "path": str(f.resolve()),
            "timestamp": secs(cur_t),
            "seconds": round(cur_t, 3),
        })

    # 6. 计算运动物理量（动能/加速度）
    motion_data = []
    peak_energy_frame = None
    peak_accel_frame = None

    if with_motion and extracted_frames:
        motion_data = compute_frame_motion_energy(extracted_frames)
        # 合并时间戳
        for item, m in zip(frame_meta, motion_data):
            item["energy"] = m["energy"]
            item["acceleration"] = m["acceleration"]

        if motion_data:
            peak_energy_frame = max(frame_meta, key=lambda x: x.get("energy", 0.0))
            peak_accel_frame = max(frame_meta, key=lambda x: x.get("acceleration", 0.0))

    result = {
        "status": "ok",
        "source": str(src),
        "range": {
            "from_str": secs(start_sec),
            "to_str": secs(end_sec),
            "from_sec": round(start_sec, 3),
            "to_sec": round(end_sec, 3),
            "duration": round(duration, 3),
        },
        "fps": fps,
        "total_frames": len(extracted_frames),
        "clip_mp4": str(clip_mp4.resolve()),
        "frames_dir": str(frames_dir.resolve()),
        "peak_energy_moment": peak_energy_frame,
        "peak_accel_moment": peak_accel_frame,
        "frames": frame_meta,
    }

    # 产出 inspect.json
    inspect_json = target_dir / "inspect.json"
    inspect_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    return result


def main():
    parser = argparse.ArgumentParser(description="微观动力学切片与高频密集抽帧分析器")
    parser.add_argument("src", help="视频路径、BV号或完整URL")
    parser.add_argument("--from", dest="from_t", default=None, help="起始时间 (如 01:20 或 80.0)")
    parser.add_argument("--to", dest="to_t", default=None, help="结束时间 (如 01:25 或 85.0)")
    parser.add_argument("--at", default=None, help="目标时间戳点 (自动截取前后指定跨度)")
    parser.add_argument("--span", type=float, default=3.0, help="以 --at 为中心截取的秒数跨度 (默认 3s)")
    parser.add_argument("--fps", type=int, default=10, help="抽帧频率 (默认 10 FPS)")
    parser.add_argument("--no-motion", action="store_true", help="不计算动能差分曲线")
    parser.add_argument("--out", default=None, help="指定输出目录")

    args = parser.parse_args()

    if args.at:
        center = sub_time(args.at)
        start_sec = max(0.0, center - args.span / 2.0)
        end_sec = start_sec + args.span
    elif args.from_t and args.to_t:
        start_sec = sub_time(args.from_t)
        end_sec = sub_time(args.to_t)
    elif args.from_t:
        start_sec = sub_time(args.from_t)
        end_sec = start_sec + 3.0
    else:
        # 默认前 3 秒演示
        start_sec = 0.0
        end_sec = 3.0

    res = inspect_clip(
        src=args.src,
        start_sec=start_sec,
        end_sec=end_sec,
        fps=args.fps,
        with_motion=not args.no_motion,
        out_dir=Path(args.out) if args.out else None,
    )

    # 打印简洁报告给终端或上层调用
    summary = {
        "status": res["status"],
        "range": f"{res['range']['from_str']} -> {res['range']['to_str']} ({res['range']['duration']}s)",
        "fps": res["fps"],
        "frames_count": res["total_frames"],
        "clip_mp4": res["clip_mp4"],
        "peak_energy": res["peak_energy_moment"]["timestamp"] if res.get("peak_energy_moment") else None,
        "peak_acceleration": res["peak_accel_moment"]["timestamp"] if res.get("peak_accel_moment") else None,
        "inspect_json": str(Path(res["clip_mp4"]).parent / "inspect.json"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

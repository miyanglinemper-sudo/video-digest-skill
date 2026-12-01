#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ocr_spotcheck.py — 针对视频疑点/专有名词/时间区间的精确底部字幕 OCR 重检工具。

定位与设计哲学：
  本工具不是用来全片盲目扫帧的耗时工具，而是定位于【疑点精确定点复核（Verification on Doubt）】。
  当 ASR 语音识别置信度低、存在同音字嫌疑、数额/人名/模型代号冲突，或用户提出事实质疑时，
  截取指定时段视频底部的字幕条带（默认底部 18%），调用 RapidOCR 进行高精度文字辨识与事实校准。

用法示例：
  # 1. 检查某个时间区间的屏幕字幕
  python tools/ocr_spotcheck.py <视频路径|URL|BV号> --from 01:20 --to 01:35

  # 2. 检查特定时间点前后（默认前后 5 秒）
  python tools/ocr_spotcheck.py <视频路径|URL|BV号> --at 02:45

  # 3. 针对已分析过的缓存目录直接复核
  python tools/ocr_spotcheck.py _digest_cache/36b1fe9de481 --from 01:25 --to 01:45
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# 默认已知环境
KNOWN_FFMPEG_DIRS = [
    r"E:\tools\ffmpeg-2025-04-14-git-3b2a9410ef-full_build\bin",
]

def _find_ffmpeg() -> str:
    for cand in (
        os.environ.get("VIDEO_DIGEST_FFMPEG"),
        r"E:\tools\ffmpeg-2025-04-14-git-3b2a9410ef-full_build\bin\ffmpeg.exe",
    ):
        if cand and Path(cand).exists():
            return cand
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise SystemExit("找不到 ffmpeg：请设置 VIDEO_DIGEST_FFMPEG 或将 ffmpeg 加入系统 PATH")


def parse_time(s: str | None) -> float:
    if not s:
        return 0.0
    s = s.strip().replace(",", ".")
    m = re.match(r"(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)$", s)
    if m:
        h = int(m.group(1) or 0)
        minute = int(m.group(2))
        sec = float(m.group(3))
        return h * 3600 + minute * 60 + sec
    try:
        return float(s)
    except ValueError:
        return 0.0


def format_time(t: float) -> str:
    t = max(0.0, float(t))
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    ms = int(round((t - int(t)) * 1000))
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    return f"{m:02d}:{s:02d}.{ms:03d}"


def resolve_media_path(target: str) -> Path:
    p = Path(target).expanduser().resolve()
    # 如果给的是缓存目录
    if p.is_dir():
        src_dir = p.parent / "_src"
        if src_dir.is_dir():
            cands = list(src_dir.glob("*.mp4")) + list(src_dir.glob("*.mkv"))
            if cands:
                return cands[0]
        # 否则找同目录下的 mp4
        cands = list(p.glob("*.mp4"))
        if cands:
            return cands[0]

    if p.is_file():
        return p

    # 可能是 BV 号或 URL，在 _digest_cache/_src 里面找
    workspace_src = Path.cwd() / "_digest_cache" / "_src"
    if workspace_src.is_dir():
        # 提取 BV 号
        m = re.search(r"(BV[a-zA-Z0-9]+)", target, re.IGNORECASE)
        if m:
            bv = m.group(1)
            cands = list(workspace_src.glob(f"*{bv}*.mp4"))
            if cands:
                return cands[0]
    
    raise SystemExit(f"无法定位视频媒体文件: {target}")


def extract_strip_frames(
    media: Path,
    start_t: float,
    end_t: float,
    fps: float = 2.0,
    crop_ratio: float = 0.20,
    out_dir: Path = None,
) -> list[tuple[float, Path]]:
    """以指定 fps 抽取底部条带帧。crop_ratio=0.20 表示截取画面底部 20% 高度的条带。"""
    if out_dir is None:
        out_dir = media.parent / "_ocr_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 清理旧帧
    for old in out_dir.glob("frame_*.jpg"):
        try:
            old.unlink()
        except Exception:
            pass

    ff = _find_ffmpeg()
    duration = max(0.5, end_t - start_t)
    
    # ffmpeg crop 滤镜: crop=in_w:in_h*ratio:0:in_h*(1-ratio)
    vf = f"crop=iw:ih*{crop_ratio}:0:ih*(1-{crop_ratio}),fps={fps}"
    
    cmd = [
        ff, "-hide_banner", "-v", "error", "-y",
        "-ss", f"{start_t:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(media),
        "-vf", vf,
        "-q:v", "2",
        str(out_dir / "frame_%04d.jpg")
    ]
    
    subprocess.run(cmd, check=True)
    
    frame_files = sorted(out_dir.glob("frame_*.jpg"))
    result = []
    for idx, f in enumerate(frame_files):
        frame_time = start_t + (idx / fps)
        result.append((frame_time, f))
        
    return result


def run_ocr_on_frames(frames: list[tuple[float, Path]]) -> list[dict]:
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    
    results = []
    last_text = ""
    
    for t, frame_path in frames:
        try:
            ocr_res, elapse = ocr(str(frame_path))
            if not ocr_res:
                continue
            
            # ocr_res 格式: [[box, text, score], ...]
            texts = [item[1].strip() for item in ocr_res if item[1].strip()]
            combined_text = " ".join(texts)
            avg_score = sum(item[2] for item in ocr_res) / len(ocr_res) if ocr_res else 0.0
            
            # 去除相邻相近字样的重复
            if combined_text and combined_text != last_text:
                results.append({
                    "time": round(t, 2),
                    "timestamp": format_time(t),
                    "text": combined_text,
                    "confidence": round(avg_score, 3),
                    "frame": str(frame_path).replace("\\", "/")
                })
                last_text = combined_text
        except Exception as e:
            continue
            
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="视频底部字幕精确定点 OCR 重检工具")
    ap.add_argument("target", help="视频文件路径、BV号、URL或已分析的缓存目录")
    ap.add_argument("--from", dest="from_t", default=None, help="起始时间 (格式 01:23 或秒数)")
    ap.add_argument("--to", dest="to_t", default=None, help="结束时间 (格式 01:45 或秒数)")
    ap.add_argument("--at", default=None, help="定点时间 (格式 01:30)，默认核查前后 5 秒")
    ap.add_argument("--fps", type=float, default=2.0, help="抽帧频率 (默认每秒2帧)")
    ap.add_argument("--crop", type=float, default=0.20, help="底部条带截取比例 (默认底部 0.20)")
    ap.add_argument("--json", action="store_true", help="仅输出 JSON 格式")
    args = ap.parse_args()

    media = resolve_media_path(args.target)
    
    # 确定时间窗口
    if args.at:
        center = parse_time(args.at)
        start_t = max(0.0, center - 5.0)
        end_t = center + 5.0
    else:
        start_t = parse_time(args.from_t) if args.from_t else 0.0
        end_t = parse_time(args.to_t) if args.to_t else (start_t + 15.0)

    if end_t <= start_t:
        end_t = start_t + 10.0

    print(f"[OCR Spotcheck] 正在对 {media.name} 的区间 [{format_time(start_t)} --> {format_time(end_t)}] 进行字幕条带定点重检...", file=sys.stderr)

    tmp_dir = media.parent / f"_ocr_{int(start_t)}_{int(end_t)}"
    frames = extract_strip_frames(media, start_t, end_t, fps=args.fps, crop_ratio=args.crop, out_dir=tmp_dir)
    
    ocr_items = run_ocr_on_frames(frames)
    
    # 清理临时帧
    try:
        shutil.rmtree(tmp_dir)
    except Exception:
        pass

    output = {
        "status": "success",
        "media": str(media).replace("\\", "/"),
        "window": {
            "from": format_time(start_t),
            "to": format_time(end_t),
            "from_sec": start_t,
            "to_sec": end_t
        },
        "count": len(ocr_items),
        "results": ocr_items
    }

    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    # 打印给模型与用户直接查看的结构化对齐报告
    print("\n" + "="*60)
    print(f"🔍 底部字幕精确 OCR 定点重检报告: [{format_time(start_t)} --> {format_time(end_t)}]")
    print("="*60)
    if not ocr_items:
        print("（在此时间窗口内未检测到底部文字变动或字幕）")
    else:
        for item in ocr_items:
            print(f"[{item['timestamp']}] (置信度: {item['confidence']:.2f})  {item['text']}")
    print("="*60 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

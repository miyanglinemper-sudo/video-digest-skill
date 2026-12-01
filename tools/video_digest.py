#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""video_digest — 一个视频进来，判断风格、选最优管线、产出证据包与分镜。

用法:
  python tools/video_digest.py <url|file|BV号> [--out _digest_cache] [--goal "..."]
         [--lang auto] [--glossary terms.txt] [--model PATH] [--device auto]
         [--no-asr] [--force]

产物 (<out>/<hash12>/):
  probe.json          ffprobe 元信息
  features.json       分类器特征
  policy.json         style / engine / plan / 判定理由
  transcript.json     [{start,end,text,avg_logprob}]
  transcript.srt
  sentences.json      重整句单位
  chapters.json       [{start,end,title_hint,chars}]
  turns.json          Q/A 轮次
  digest.md           结构化证据包（元信息 + 章节索引 + 带时间戳全文）
  thumbs/             分类用 60 张缩略图
  storyboard.png      若为 S1/S3/S5，自动生成的宫格分镜图
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- 环境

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


def _find_ffprobe() -> str:
    ff = _find_ffmpeg()
    p = Path(ff).with_name("ffprobe.exe")
    return str(p) if p.exists() else "ffprobe"


def _find_ytdlp() -> str | None:
    cands = [
        shutil.which("yt-dlp"),
        str(Path(os.environ.get("LOCALAPPDATA", "")) / "Packages/PythonSoftwareFoundation.Python.3.10_qbz5n2kfra8p0/LocalCache/local-packages/Python310/Scripts/yt-dlp.exe"),
    ]
    for c in cands:
        if c and Path(c).exists():
            return c
    return None


def _find_cookies() -> str | None:
    for cand in (
        os.environ.get("VIDEO_DIGEST_COOKIES"),
        os.environ.get("BILIBILI_COOKIES"),
        str(Path(__file__).resolve().parent.parent / "bili-cookies.txt"),
        str(Path.cwd() / "bili-cookies.txt"),
        str(Path.cwd() / "cookies.txt"),
        str(Path.home() / ".video-digest" / "cookies.txt"),
        str(Path.home() / ".config" / "video-digest" / "cookies.txt"),
    ):
        if cand and Path(cand).exists():
            return cand
    return None


def _find_storyboard_script() -> str | None:
    cands = [
        os.environ.get("VIDEO_DIGEST_STORYBOARD_JS"),
        str(Path.cwd() / "node_modules" / "video-storyboard" / "bin" / "storyboard.mjs"),
    ]
    for c in cands:
        if c and Path(c).exists():
            return c
    return None


def _whisper_model(arg: str | None) -> str:
    cands = [
        arg,
        os.environ.get("VIDEO_DIGEST_WHISPER_MODEL"),
        str(Path.cwd() / "models" / "faster-whisper-large-v3-turbo"),
        str(Path.home() / ".cache" / "video-digest" / "models" / "fw-turbo"),
    ]
    for c in cands:
        if c and Path(c, "model.bin").exists():
            return str(c)
    raise SystemExit("找不到 whisper 模型（需要含 model.bin 的 CT2 目录）："
                     "用 --model 指定，或设置环境变量 VIDEO_DIGEST_WHISPER_MODEL")


def _add_nvidia_dlls() -> None:
    """ct2 需要 CUDA12 + cuDNN9 的 DLL；nvidia-* wheel 装了就能用。"""
    try:
        import site
    except Exception:
        return
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        base = Path(sp) / "nvidia"
        for sub in ("cublas", "cudnn", "cuda_runtime"):
            d = base / sub / "bin"
            if d.is_dir():
                os.environ["PATH"] = f"{d}{os.pathsep}{os.environ.get('PATH', '')}"
                try:
                    os.add_dll_directory(str(d))
                except Exception:
                    pass


# ---------------------------------------------------------------- 工具

def run(cmd: list[str], timeout: int | None = None) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} 失败({p.returncode}): {p.stderr[-600:]}")
    return p.stdout


def secs(t: float) -> str:
    t = max(0.0, float(t))
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def stamp(t: float) -> str:
    ms = max(0, int(round(t * 1000)))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def sha12(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- 输入解析

def normalize_input(raw: str) -> str:
    s = raw.strip()
    # 纯 BV 号或 av 号
    if re.match(r"^BV[a-zA-Z0-9]+$", s, re.IGNORECASE):
        return f"https://www.bilibili.com/video/{s}"
    if re.match(r"^av\d+$", s, re.IGNORECASE):
        return f"https://www.bilibili.com/video/{s}"
    if s.startswith("b23.tv/") or s.startswith("www.bilibili.com/") or s.startswith("bilibili.com/"):
        return f"https://{s}"
    return s


def resolve_input(src: str, work: Path) -> tuple[Path, dict]:
    """返回 (本地媒体路径, 来源信息)。URL 只下 360p 小体积流（缩略图+音频都用它）。"""
    src = normalize_input(src)
    if re.match(r"^https?://", src):
        ytdlp = _find_ytdlp()
        if not ytdlp:
            raise SystemExit("需要 yt-dlp 才能处理链接：pip install -U yt-dlp")
        
        cookie_file = _find_cookies()
        cmd_meta = [ytdlp, "-J", "--no-playlist"]
        if cookie_file:
            cmd_meta.extend(["--cookies", cookie_file])
        cmd_meta.append(src)
        
        meta_out = run(cmd_meta, timeout=120)
        meta = json.loads(meta_out)
        aid = meta.get("id") or "remote"
        media = work / f"{aid}.mp4"
        if not media.exists():
            fmt = "bv*[height<=360]+ba/b[height<=360]/bv*+ba/b"
            cmd_dl = [ytdlp, "-f", fmt, "--no-playlist", "--no-warnings", "--merge-output-format", "mp4",
                      "-o", str(media), "--force-overwrites"]
            if cookie_file:
                cmd_dl.extend(["--cookies", cookie_file])
            cmd_dl.append(src)
            try:
                run(cmd_dl, timeout=3600)
            except Exception as e:
                print(f"[input] 360p 下载失败（{e}），改下最佳质量", file=sys.stderr)
                cmd_fallback = [ytdlp, "-f", "bv*+ba/b", "--no-playlist", "--no-warnings",
                                "-o", str(media), "--force-overwrites"]
                if cookie_file:
                    cmd_fallback.extend(["--cookies", cookie_file])
                cmd_fallback.append(src)
                run(cmd_fallback, timeout=3600)
        if not media.exists():
            cands = [p for p in work.glob(f"{aid}.*") if p.suffix not in {".json", ".part"}]
            if not cands:
                raise RuntimeError("yt-dlp 没产出媒体文件")
            media = cands[0]
        return media, {
            "kind": "url", "url": src, "id": aid,
            "title": meta.get("title"), "uploader": meta.get("uploader"),
            "duration": meta.get("duration"),
            "subtitles": sorted((meta.get("subtitles") or {}).keys()),
            "auto_subs": sorted((meta.get("automatic_captions") or {}).keys())[:8],
        }
    p = Path(src).expanduser().resolve()
    if not p.exists():
        raise SystemExit(f"文件不存在: {p}")
    return p, {"kind": "file", "title": p.stem}


# ---------------------------------------------------------------- 探测 + 特征

def probe(media: Path) -> dict:
    out = run([_find_ffprobe(), "-v", "error", "-show_format", "-show_streams",
               "-of", "json", str(media)])
    j = json.loads(out)
    fmt = j.get("format", {})
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), None)
    fps = 0.0
    if v and v.get("avg_frame_rate", "0/0") != "0/0":
        n, d = v["avg_frame_rate"].split("/")
        fps = float(n) / float(d) if float(d) else 0.0
    return {
        "duration": float(fmt.get("duration") or 0),
        "size_mb": round(float(fmt.get("size") or 0) / 1048576, 1),
        "width": v.get("width") if v else None,
        "height": v.get("height") if v else None,
        "fps": round(fps, 2),
        "has_video": bool(v),
        "has_audio": bool(a),
        "audio_channels": a.get("channels") if a else None,
        "audio_rate": int(a.get("sample_rate") or 0) if a else 0,
    }


def extract_wav(media: Path, wav: Path) -> None:
    run([_find_ffmpeg(), "-hide_banner", "-v", "error", "-y", "-i", str(media),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], timeout=1800)


def make_thumbs(media: Path, dur: float, out_dir: Path, n: int = 60) -> list[Path]:
    """按时间点跳采，避免为 60 张图解码整片（长视频能省几分钟）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.jpg"):
        f.unlink()
    if dur <= 0:
        return []
    ff = _find_ffmpeg()
    made = []
    for i in range(n):
        t = dur * (i + 0.5) / n
        dst = out_dir / f"{i:03d}.jpg"
        try:
            run([ff, "-hide_banner", "-v", "error", "-y", "-ss", f"{t:.3f}",
                 "-i", str(media), "-frames:v", "1", "-vf", "scale=160:-2",
                 "-q:v", "5", str(dst)], timeout=120)
        except Exception:
            continue
        if dst.exists():
            made.append(dst)
    return made


def compute_features(thumbs: list[Path]) -> dict:
    import numpy as np
    from PIL import Image

    if not thumbs:
        return {"frames": 0, "scene_rate": 0, "slide_score": 0, "face_score": 0,
                "sub_strip": 0, "note": "no frames"}

    def dhash(img) -> int:
        g = img.convert("L").resize((9, 8), Image.LANCZOS)
        px = list(g.getdata())
        bits = 0
        for y in range(8):
            row = y * 9
            for x in range(8):
                bits = (bits << 1) | (1 if px[row + x] < px[row + x + 1] else 0)
        return bits

    dh, slide, face, sub = [], [], [], []
    for t in thumbs:
        im = Image.open(t)
        dh.append(dhash(im))

        a = np.asarray(im.convert("RGB").resize((96, 54))).astype(np.int16)
        mn = a.min(2)
        mx = a.max(2)
        white = float((mn > 200).mean())
        dark = float((mx < 90).mean())
        g = np.asarray(im.convert("L").resize((96, 54))).astype(np.float32)
        edge = float(((np.abs(np.diff(g, axis=1)) > 25).mean()
                      + (np.abs(np.diff(g, axis=0)) > 25).mean()) / 2)
        sc = 0.0
        if white > 0.42 and edge > 0.015:
            sc = min(1.0, white * 1.5)
        elif dark > 0.55 and edge > 0.015:
            sc = min(1.0, dark * 1.3)
        slide.append(sc)

        small = np.asarray(im.convert("RGB").resize((64, 36))).astype(np.float32)
        R, G, B = small[..., 0], small[..., 1], small[..., 2]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        Cb = 128 - 0.168736 * R - 0.331264 * G + 0.5 * B
        Cr = 128 + 0.5 * R - 0.418688 * G - 0.081312 * B
        skin = (Y > 60) & (Cb > 77) & (Cb < 127) & (Cr > 133) & (Cr < 173)
        h, w = skin.shape
        face.append(float(skin[int(h * .2):int(h * .8), int(w * .2):int(w * .8)].mean()))

        band = np.asarray(im.convert("L").resize((160, 90))).astype(np.float32)[int(90 * .82):]
        bright = float((band > 200).mean())
        be = float((np.abs(np.diff(band, axis=1)) > 40).mean())
        sub.append(1.0 if (bright > 0.008 and be > 0.015) else 0.0)

    def ham(x, y):
        return bin(x ^ y).count("1")

    scene = sum(1 for i in range(1, len(dh)) if ham(dh[i - 1], dh[i]) > 10) / max(1, len(dh) - 1)
    return {
        "frames": len(dh),
        "scene_rate": round(scene, 3),
        "slide_score": round(float(np.median(slide)), 3),
        "face_score": round(float(np.median(face)), 3),
        "sub_strip": round(float(np.mean(sub)), 3),
    }


# ---------------------------------------------------------------- 字幕轨（CC）

TS_LINE = re.compile(
    r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
    r"\s*-->\s*"
    r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})")


def sub_time(s: str) -> float:
    s = s.strip().replace(",", ".")
    m = re.match(r"(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)$", s)
    if not m:
        return 0.0
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _parse_json_subs(text: str) -> list[dict]:
    j = json.loads(text)
    rows = []
    if isinstance(j, dict) and isinstance(j.get("body"), list):        # B 站 CC
        for x in j["body"]:
            t = str(x.get("content") or "").strip()
            if t:
                rows.append({"start": float(x.get("from") or 0), "end": float(x.get("to") or 0),
                             "text": t, "avg_logprob": 0.0})
        return rows
    for e in (j.get("events") or []):                                   # YouTube json3
        t = "".join(str(s.get("utf8") or "") for s in (e.get("segs") or []))
        t = re.sub(r"\s+", " ", t).strip()
        if not t:
            continue
        a = float(e.get("tStartMs") or 0) / 1000.0
        d = float(e.get("dDurationMs") or 2000) / 1000.0
        rows.append({"start": a, "end": a + d, "text": t, "avg_logprob": 0.0})
    return rows


def parse_subtitle(path: Path) -> list[dict]:
    """SRT / VTT / json3 / B站 JSON → [{start,end,text,avg_logprob}]，并去掉滚动重复。"""
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() in {".json", ".json3"}:
        raw = _parse_json_subs(text)
    else:
        raw, cur = [], None
        for line in text.splitlines():
            m = TS_LINE.search(line)
            if m:
                if cur:
                    raw.append(cur)
                cur = {"start": sub_time(m.group(1)), "end": sub_time(m.group(2)),
                       "text": "", "avg_logprob": 0.0}
                continue
            t = line.strip()
            if not t or t.isdigit():
                continue
            if t.upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
                continue
            if cur is not None:
                cur["text"] = (cur["text"] + " " + t).strip()
        if cur:
            raw.append(cur)
    rows: list[dict] = []
    for r in raw:
        t = re.sub(r"<[^>]+>", "", r["text"]).strip()
        if not t:
            continue
        if rows:
            prev = rows[-1]["text"]
            if t == prev:
                rows[-1]["end"] = max(rows[-1]["end"], r["end"])
                continue
            if len(prev) > 2 and t.startswith(prev):
                t = t[len(prev):].strip()
                if not t:
                    rows[-1]["end"] = max(rows[-1]["end"], r["end"])
                    continue
        rows.append({"start": r["start"], "end": max(r["end"], r["start"] + 0.2),
                     "text": t, "avg_logprob": 0.0})
    return rows


def fetch_platform_subs(url: str, work: Path, langs: str, aid: str = "") -> tuple[Path | None, str]:
    """先用站方人工字幕，再试自动字幕。返回 (字幕文件, 来源标签)。"""
    ytdlp = _find_ytdlp()
    if not ytdlp:
        print("[subs] 没有 yt-dlp，跳过站方字幕", file=sys.stderr)
        return None, ""
    cookie_file = _find_cookies()
    for flag, tag in (("--write-subs", "cc-manual"), ("--write-auto-subs", "cc-auto")):
        d = work / tag / aid if aid else work / tag
        d.mkdir(parents=True, exist_ok=True)
        try:
            cmd = [ytdlp, "--skip-download", flag, "--sub-langs", langs,
                   "--sub-format", "srt/vtt/json3/best", "--convert-subs", "srt",
                   "--no-warnings", "--no-playlist"]
            if cookie_file:
                cmd.extend(["--cookies", cookie_file])
            cmd.extend(["-o", str(d / "%(id)s.%(ext)s"), url])
            run(cmd, timeout=300)
        except Exception as e:
            print(f"[subs] {tag} 调用失败: {e}", file=sys.stderr)
        got = [p for p in d.iterdir() if p.suffix.lower() in {".srt", ".vtt", ".json3"} and "danmaku" not in p.name.lower()]
        if aid:
            got = [p for p in got if p.name.startswith(aid)]
        if got:
            got.sort(key=lambda p: (0 if re.search(r"(zh|cn|chinese|ai-zh)", p.stem.lower()) else 1, p.name))
            return got[0], tag
    return None, ""


def _sub_streams(media: Path) -> list[dict]:
    try:
        out = run([_find_ffprobe(), "-v", "error", "-select_streams", "s",
                   "-show_entries", "stream=index:stream_tags=language,title",
                   "-of", "json", str(media)], timeout=60)
        return json.loads(out).get("streams", []) or []
    except Exception:
        return []


def extract_embedded_subs(media: Path, out: Path) -> Path | None:
    """容器内嵌字幕（mp4 mov_text / mkv SRT 等）。"""
    streams = _sub_streams(media)
    if not streams:
        return None
    srt = out / "embedded.srt"
    try:
        run([_find_ffmpeg(), "-hide_banner", "-v", "error", "-y", "-i", str(media),
             "-map", "0:s:0", "-c:s", "srt", str(srt)], timeout=600)
    except Exception as e:
        print(f"[subs] 内嵌字幕提取失败: {e}", file=sys.stderr)
        return None
    if srt.exists() and srt.stat().st_size > 20 and parse_subtitle(srt):
        return srt
    return None


def _guess_lang(rows: list[dict], hint: str) -> str:
    if hint and hint != "auto":
        return hint
    sample = "".join(r["text"] for r in rows[:200])
    cjk = sum(1 for ch in sample if "\u4e00" <= ch <= "\u9fff")
    return "zh" if cjk > len(sample) * 0.2 else "en"


# ---------------------------------------------------------------- ASR

def transcribe(wav: Path, model_dir: str, device: str, lang: str,
               prompt: str | None, threads: int) -> tuple[list[dict], dict]:
    _add_nvidia_dlls()
    from faster_whisper import WhisperModel

    dev = device
    if dev == "auto":
        dev = "cuda"
    try:
        m = WhisperModel(model_dir, device=dev, compute_type="float16" if dev == "cuda" else "int8",
                         cpu_threads=threads)
        return _run_asr(m, wav, lang, prompt)
    except Exception as exc:
        if device != "auto" or dev != "cuda":
            raise
        print(f"[asr] cuda 不可用({type(exc).__name__})，回落 CPU int8", file=sys.stderr)
        m = WhisperModel(model_dir, device="cpu", compute_type="int8", cpu_threads=threads)
        return _run_asr(m, wav, lang, prompt)


ZH_PROMPT = "以下是普通话的句子，请使用简体中文，并加上标点符号。"


def _detect_lang(model, wav: Path) -> tuple[str, float]:
    segs, info = model.transcribe(str(wav), language=None, beam_size=1,
                                  vad_filter=True, condition_on_previous_text=False,
                                  clip_timestamps=[0, 30])
    for _ in segs:
        pass
    return info.language, float(info.language_probability)


def _run_asr(model, wav: Path, lang: str, prompt: str | None):
    detected = None
    if lang in ("auto", "", None):
        detected, prob = _detect_lang(model, wav)
        lang = detected if prob >= 0.6 else None
        print(f"[asr] 语言探测: {detected} ({prob:.2f}) -> 使用 {lang}", file=sys.stderr)
    if lang and lang.startswith("zh") and not prompt:
        prompt = ZH_PROMPT
    elif lang and lang.startswith("zh") and prompt:
        prompt = f"{prompt}{ZH_PROMPT}"
    kwargs = dict(
        language=lang,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        beam_size=5,
        condition_on_previous_text=False,
        initial_prompt=prompt,
    )
    segments, info = model.transcribe(str(wav), **kwargs)
    rows = []
    for s in segments:
        text = (s.text or "").strip()
        if not text:
            continue
        rows.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": text,
                     "avg_logprob": round(float(getattr(s, "avg_logprob", 0.0)), 3)})
    meta = {"language": info.language, "language_probability": round(info.language_probability, 3),
            "duration": round(info.duration, 3), "segments": len(rows),
            "prompt": "zh-punct" if prompt == ZH_PROMPT else ("custom" if prompt else None),
            "chars": sum(len(r["text"]) for r in rows)}
    return rows, meta


END_PUNCT = "。！？…!?."


def _norm_punct(text: str, cjk: bool) -> str:
    if not cjk:
        return text
    m = {",": "，", "?": "？", "!": "！", ";": "；", ":": "："}
    for a, b in m.items():
        text = text.replace(a, b)
    return text


def _split_pieces(row: dict, cjk: bool) -> list[dict]:
    text = _norm_punct((row.get("text") or "").strip(), cjk)
    start, end = float(row["start"]), float(row["end"])
    if not text:
        return []
    if cjk:
        parts = [p for p in re.split(r"(?<=[。！？])", text) if p.strip()]
    else:
        parts = [p for p in re.split(r"(?<=[\.!?])\s+", text) if p.strip()]
    if len(parts) <= 1:
        return [{"start": start, "end": end, "text": text,
                 "lp": row.get("avg_logprob", row.get("lp", 0.0)), "n": 1}]
    total = sum(len(p) for p in parts) or 1
    out, acc = [], 0
    for p in parts:
        a = start + (end - start) * acc / total
        acc += len(p)
        b = start + (end - start) * acc / total
        out.append({"start": round(a, 3), "end": round(b, 3), "text": p,
                    "lp": row.get("avg_logprob", row.get("lp", 0.0)), "n": 1})
    return out


def to_sentences(rows: list[dict], max_len: int = 220) -> list[dict]:
    if not rows:
        return []
    total_chars = sum(len(r["text"]) for r in rows)
    cjk = sum(1 for r in rows for ch in r["text"] if "\u4e00" <= ch <= "\u9fff") > total_chars * 0.3
    pieces: list[dict] = []
    for r in rows:
        pieces.extend(_split_pieces(r, cjk))
    out: list[dict] = []
    cur = None
    for p in pieces:
        if cur is None:
            cur = dict(p)
            continue
        gap = p["start"] - cur["end"]
        joined = cur["text"] + (("" if cjk else " ") + p["text"])
        if cur["text"].rstrip()[-1:] in END_PUNCT or gap > 1.2 or len(joined) > max_len:
            out.append(cur)
            cur = dict(p)
        else:
            cur["text"] = joined
            cur["end"] = p["end"]
            cur["lp"] = min(cur["lp"], p["lp"])
            cur["n"] += p["n"]
    if cur:
        out.append(cur)
    return out


def write_srt(rows: list[dict], path: Path) -> None:
    out = []
    for i, r in enumerate(rows, 1):
        out.append(f"{i}\n{stamp(r['start'])} --> {stamp(r['end'])}\n{r['text']}\n")
    path.write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------- 章节 / 轮次

def _bigrams(text: str) -> Counter:
    t = re.sub(r"\s+", "", text)
    return Counter(t[i:i + 2] for i in range(max(0, len(t) - 1)))


def _cos(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    inter = sum((a & b).values())
    return inter / math.sqrt(sum(a.values()) * sum(b.values()))


def text_at_range(rows: list[dict], a: float, b: float) -> str:
    return "".join(r["text"] for r in rows if r["end"] > a and r["start"] < b)


LEAD_STOP = ("因为", "所以", "但是", "但", "而", "那", "然后", "不过这", "不过", "接着",
             "And ", "But ", "So ", "Well,", "Okay", "Yeah", "I mean", "Then ")


def _first_sentence(seg: list[dict]) -> str:
    for r in seg[:6]:
        t = (r.get("text") or "").strip()
        if len(t) < 12 or t.startswith(LEAD_STOP):
            continue
        m = re.match(r"(.{6,60}?[。！？!?])", t)
        hint = (m.group(1) if m else t[:44]).strip()
        return hint + ("…" if len(hint) < len(t) else "")
    t = "".join((r.get("text") or "") for r in seg).strip()
    m = re.match(r"(.{6,70}?[。！？!?])", t)
    hint = (m.group(1) if m else t[:48]).strip()
    return hint + ("…" if len(hint) < len(t) else "")


def _uniform_chapters(rows: list[dict], duration: float) -> list[dict]:
    n = max(1, int(duration // 300) + 1)
    step = duration / n
    out = []
    for i in range(n):
        a, b = i * step, min(duration, (i + 1) * step)
        seg = [r for r in rows if r["start"] < b and r["end"] > a]
        out.append({"start": round(a, 2), "end": round(b, 2),
                    "title_hint": _first_sentence(seg), "chars": sum(len(r["text"]) for r in seg)})
    return out


def find_chapters(rows: list[dict], duration: float, window: float = 90.0,
                  min_gap: float = 180.0, target_sec: float = 420.0) -> list[dict]:
    if not rows:
        return [{"start": 0.0, "end": duration, "title_hint": "", "chars": 0}]
    scores = []
    for i in range(1, len(rows)):
        t = rows[i]["start"]
        if t < min_gap or t > duration - min_gap:
            continue
        gap = rows[i]["start"] - rows[i - 1]["end"]
        before = _bigrams(text_at_range(rows, t - window, t))
        after = _bigrams(text_at_range(rows, t, t + window))
        shift = 1.0 - _cos(before, after)
        scores.append((t, shift + (0.12 if gap > 1.0 else 0.0)))
    if not scores:
        return _uniform_chapters(rows, duration)
    target = max(2, int(round(duration / target_sec))) if duration >= 240 else 1
    mean = sum(s for _, s in scores) / len(scores)
    floor = mean * 0.85
    picked = []
    for t, s in sorted(scores, key=lambda x: -x[1]):
        if len(picked) >= target - 1:
            break
        if s < floor:
            break
        if all(abs(t - p) >= min_gap for p in picked):
            picked.append(t)
    picked.sort()
    bounds = [0.0] + picked + [duration]
    chapters = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = [r for r in rows if r["start"] < b and r["end"] > a]
        hint = _first_sentence(seg)
        chapters.append({"start": round(a, 2), "end": round(b, 2),
                         "title_hint": hint, "chars": sum(len(r["text"]) for r in seg)})
    return chapters


QUESTION = re.compile(r"[?？]\s*$")


def is_question(text: str) -> bool:
    t = text.strip()
    return bool(QUESTION.search(t)) and len(t) <= 160


def mark_turns(rows: list[dict]) -> list[dict]:
    turns: list[dict] = []
    for r in rows:
        role = "Q" if is_question(r["text"]) else "A"
        if turns and turns[-1]["role"] == role:
            turns[-1]["end"] = r["end"]
            turns[-1]["text"] += " " + r["text"]
        else:
            turns.append({"role": role, "start": r["start"], "end": r["end"],
                          "text": r["text"]})
    return turns


# ---------------------------------------------------------------- 分类 / 计划

def classify(probe_v: dict, feat: dict, rows: list[dict], asr_meta: dict) -> dict:
    dur = probe_v["duration"]
    chars = asr_meta.get("chars", 0)
    cjk = sum(1 for r in rows for ch in r["text"] if "\u4e00" <= ch <= "\u9fff")
    lang = asr_meta.get("language") or "?"
    if chars == 0:
        style, conf, why = "S5", "high", "无可用台词（无人声/ASR 失败）"
        rate = 0.0
    else:
        rate = chars / max(1.0, dur)
        slide, face, scene = feat["slide_score"], feat["face_score"], feat["scene_rate"]
        if slide >= 0.45 and face < 0.35:
            style, conf = "S1", "high" if (slide - 0.45 > 0.08 or face < 0.27) else "low"
            why = f"幻灯片得分 {slide}（版面文字为主）+ 人脸 {face}"
        elif face >= 0.40 and slide < 0.18:
            style, conf = "S2", "high" if face >= 0.45 else "low"
            why = f"人脸占比 {face}、版面 {slide}（人物主体，台词优先）"
        elif slide >= 0.30 and feat["sub_strip"] >= 0.40:
            style, conf = "S3", "high"
            why = f"版面文字 {slide} + 底部硬字幕 {feat['sub_strip']}（屏幕录制）"
        else:
            style, conf, why = "S4", "low", f"特征混合：slide={slide} face={face} scene={scene}"
    cjk_ratio = cjk / max(1, chars)
    unit = "chars" if cjk_ratio > 0.3 else "words"
    rate_unit = rate if unit == "chars" else chars / max(1.0, dur)
    return {"style": style, "confidence": conf, "why": why, "lang": lang,
            "cjk_ratio": round(cjk_ratio, 3), "rate": round(rate, 2), "rate_unit": unit}


def make_plan(style: str, dur: float, chars: int, rate_unit: str, budget_cell: int = 400,
              max_chars: int = 20000) -> dict:
    rate = chars / max(1.0, dur)
    if style == "S2":
        pages = max(1, math.ceil(chars / max_chars))
        return {"engine": "transcript", "pages": pages,
                "note": f"全文 {chars} 字，约 {pages} 页，无 400 字上限"}
    if style == "S5":
        return {"engine": "storyboard", "cells": 12, "sheets": 1, "detail": "low",
                "windows": 1, "note": "无对白：只看画面"}
    cell_seconds = budget_cell / max(0.1, rate)
    ideal = max(4, math.ceil(dur / max(1.0, cell_seconds)))
    windows = max(1, math.ceil(ideal / 64))
    per_window = math.ceil(dur / windows)
    cells = 16
    sheets = max(1, min(4, math.ceil(ideal / windows / cells)))
    detail = "high"
    actual_cell = per_window / max(1, cells * sheets)
    note = (f"{rate:.1f} 字/秒 → 预算每格 {cell_seconds:.0f}s；"
            f"实际 {cells}×{sheets}={cells * sheets} 格/窗 → 每格 {actual_cell:.0f}s、约 {actual_cell * rate:.0f} 字")
    if windows > 1:
        note += f"；分 {windows} 窗，每窗 {per_window:.0f}s（区间见 windows_detail）"
    if actual_cell > cell_seconds * 1.15:
        note += "；⚠ 每格超预算，台词会被截断"
    wd = []
    for i in range(windows):
        a = i * per_window
        b = min(dur, (i + 1) * per_window)
        wd.append({"from": round(a, 1), "to": round(b, 1)})
    return {"engine": "storyboard", "cells": cells, "sheets": sheets, "detail": detail,
            "windows": windows, "windows_detail": wd, "note": note}


# ---------------------------------------------------------------- 证据包

def _lp(r: dict) -> float:
    return float(r.get("avg_logprob", r.get("lp", 0.0)) or 0.0)


def build_digest(meta: dict, policy: dict, chapters: list[dict], turns: list[dict],
                 rows: list[dict], out: Path, goal: str | None) -> str:
    lines = [f"# {meta.get('title') or 'video'}", ""]
    lines.append(f"duration: {secs(meta['duration'])} ({meta['duration']:.0f}s) · "
                 f"lang: {policy['asr']['lang']} · chars: {meta['chars']} · "
                 f"sentences: {len(rows)}")
    lines.append(f"style: {policy['style']} (confidence {policy['confidence']}) — {policy['why']}")
    src = policy["asr"].get("source")
    if src and src != "asr":
        label = {"cc-manual": "站方人工字幕", "cc-auto": "站方自动字幕",
                 "embedded": "容器内嵌字幕", "sub-file": "外部字幕文件"}.get(src, src)
        lines.append(f"台词来源: {label}（{src}，未经 ASR，术语/人名按字幕原文）")
    lines.append(f"engine: {policy['plan']['engine']} · {policy['plan'].get('note','')}")
    plan = policy["plan"]
    if plan.get("engine") == "storyboard":
        lines.append(f"storyboard 参数: --cells {plan['cells']} --sheets {plan['sheets']} "
                     f"--detail {plan['detail']}")
        for w in plan.get("windows_detail", [])[1:]:
            lines.append(f"续窗: --from {w['from']} --to {w['to']}")
    if goal:
        lines.append(f"goal: {goal}")
    if meta.get("url"):
        lines.append(f"source: {meta['url']}")
    low = [r for r in rows if _lp(r) < -1.0]
    if low:
        lines.append(f"⚠ 低置信句 {len(low)} 条（标记 ⚠；引用时用『大意是』）")
    lines.append("阅读方式: 先读章节索引定位，再读对应章节全文；引用带时间戳。")
    lines += ["", "## 章节索引", ""]
    for i, c in enumerate(chapters, 1):
        lines.append(f"{i}. {secs(c['start'])}–{secs(c['end'])} "
                     f"({c['end']-c['start']:.0f}s, {c['chars']} 字) {c['title_hint']}")
    lines += ["", "## 全文（[时间] 角色: 内容）", ""]
    for c in chapters:
        lines.append(f"### {secs(c['start'])}–{secs(c['end'])}")
        for r in rows:
            if r["start"] < c["start"] or r["start"] >= c["end"]:
                continue
            role = "Q" if is_question(r["text"]) else "A"
            flag = " ⚠" if _lp(r) < -1.0 else ""
            lines.append(f"[{secs(r['start'])}] {role}: {r['text']}{flag}")
        lines.append("")
    text = "\n".join(lines)
    (out / "digest.md").write_text(text, encoding="utf-8")
    return text


def maybe_render_storyboard(media: Path, plan: dict, srt_path: Path, out_dir: Path) -> str | None:
    """若为分镜管线，调用 Node.js 的 storyboard.mjs 生成真实宫格图。"""
    script = _find_storyboard_script()
    if not script:
        return None
    node = shutil.which("node") or r"C:\Program Files\nodejs\node.exe"
    if not Path(node).exists():
        return None
    out_png = out_dir / "storyboard.png"
    cells = plan.get("cells", 16)
    sheets = plan.get("sheets", 1)
    detail = plan.get("detail", "high")
    
    cmd = [node, script, str(media), "--cells", str(cells), "--sheets", str(sheets),
           "--detail", str(detail), "--out", str(out_png)]
    if srt_path.exists():
        cmd.extend(["--transcript-file", str(srt_path)])
    
    try:
        print("[storyboard] 正在生成分镜宫格图…", file=sys.stderr)
        run(cmd, timeout=300)
        if out_png.exists():
            return str(out_png)
    except Exception as e:
        print(f"[storyboard] 生成分镜失败（非致命）: {e}", file=sys.stderr)
    return None


# ---------------------------------------------------------------- 主流程

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="_digest_cache")
    ap.add_argument("--goal", default=None)
    ap.add_argument("--lang", default="auto")
    ap.add_argument("--glossary", default=None, help="术语表（每行一个，或逗号分隔）")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--threads", type=int, default=max(4, (os.cpu_count() or 8) - 2))
    ap.add_argument("--thumbs", type=int, default=60)
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--subs", default="auto", choices=["auto", "off", "only"],
                    help="auto=先找站方/内嵌字幕，没有再用 ASR；off=只用 ASR；only=没有字幕就失败")
    ap.add_argument("--sub-langs", default="zh.*,zh,ai-zh,ai-.*,en.*,en,all",
                    help="找站方字幕时的语言优先级（yt-dlp 语法）")
    ap.add_argument("--sub-file", default=None, help="直接用现成字幕文件（srt/vtt/json3）")
    ap.add_argument("--no-storyboard", action="store_true", help="禁用 storyboard.png 生成")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    root = Path(args.out).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / "_src"
    tmp.mkdir(exist_ok=True)

    media, src_info = resolve_input(args.input, tmp)
    key = sha12(media)
    out = root / key
    out.mkdir(exist_ok=True)
    print(f"[input] {media}  ({src_info.get('title','')})", file=sys.stderr)

    pv = probe(media)
    dur = pv["duration"] or float(src_info.get("duration") or 0)
    pv["duration"] = dur
    (out / "probe.json").write_text(json.dumps({**pv, **src_info}, ensure_ascii=False, indent=1),
                                    encoding="utf-8")

    fpath = out / "features.json"
    if fpath.exists() and not args.force:
        feat = json.loads(fpath.read_text(encoding="utf-8"))
        print(f"[features] 复用缓存 {feat}", file=sys.stderr)
    else:
        thumbs = make_thumbs(media, dur, out / "thumbs", args.thumbs)
        feat = compute_features(thumbs)
        fpath.write_text(json.dumps(feat, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[features] {feat}", file=sys.stderr)

    rows, asr_meta, wav = [], {"language": args.lang, "chars": 0, "segments": 0,
                                "source": "none"}, None
    tpath = out / "transcript.json"
    srt_path = out / "transcript.srt"

    sub_path: Path | None = None
    subs_src = ""
    if args.sub_file:
        sub_path = Path(args.sub_file).expanduser().resolve()
        subs_src = "sub-file"
        if not sub_path.exists():
            raise SystemExit(f"字幕文件不存在: {sub_path}")
    elif args.subs != "off":
        if src_info.get("kind") == "url":
            sub_path, subs_src = fetch_platform_subs(src_info["url"], tmp, args.sub_langs, src_info.get("id", ""))
        else:
            sub_path = extract_embedded_subs(media, out)
            subs_src = "embedded" if sub_path else ""
        if sub_path:
            print(f"[subs] 命中 {subs_src}: {sub_path.name}", file=sys.stderr)
        else:
            print("[subs] 无可用字幕轨，回退 ASR", file=sys.stderr)
            if args.subs == "only":
                raise SystemExit("--subs only：这条视频没有字幕轨")

    if sub_path is not None:
        rows = parse_subtitle(sub_path)
        if not rows:
            raise SystemExit(f"字幕文件解析为空: {sub_path}")
        asr_meta = {"language": _guess_lang(rows, args.lang),
                    "chars": sum(len(r["text"]) for r in rows), "segments": len(rows),
                    "source": subs_src, "sub_file": sub_path.name}
        tpath.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        write_srt(rows, srt_path)
        (out / "asr_meta.json").write_text(json.dumps(asr_meta, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
        print(f"[subs] {asr_meta}", file=sys.stderr)
    elif not args.no_asr and pv["has_audio"] and (args.force or not tpath.exists()):
        wav = out / "audio.wav"
        if not wav.exists():
            extract_wav(media, wav)
        prompt = None
        try:
            from tools import glossary_manager
            gdata = glossary_manager.load_glossary()
            auto_hot = glossary_manager.get_prompt_hotwords(gdata)
            if auto_hot:
                prompt = auto_hot
        except Exception:
            pass
        if args.glossary:
            terms = [t.strip() for t in re.split(r"[\n,，;；]+", Path(args.glossary).read_text(encoding="utf-8")) if t.strip()]
            if terms:
                prompt = (prompt or "") + "术语：" + "、".join(terms) + "。"
        print("[asr] 开始转写…", file=sys.stderr)
        rows, asr_meta = transcribe(wav, _whisper_model(args.model), args.device,
                                    args.lang, prompt, args.threads)
        asr_meta["source"] = "asr"
        tpath.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        write_srt(rows, srt_path)
        (out / "asr_meta.json").write_text(json.dumps(asr_meta, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
        print(f"[asr] {asr_meta}", file=sys.stderr)
    elif tpath.exists():
        rows = json.loads(tpath.read_text(encoding="utf-8"))
        mpath = out / "asr_meta.json"
        asr_meta = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {
            "language": args.lang, "chars": sum(len(r["text"]) for r in rows), "segments": len(rows)}
        print(f"[asr] 复用缓存 ({len(rows)} 段)", file=sys.stderr)

    # 自动应用长效术语库纠正（对 ASR / 平台字幕统一进行错词校准）
    try:
        from tools import glossary_manager
        gdata = glossary_manager.load_glossary()
        rows, fixed_hits = glossary_manager.apply_replacements_to_rows(rows, gdata)
        if fixed_hits > 0:
            print(f"[glossary] 自动应用自进化术语纠正: 修正 {fixed_hits} 处", file=sys.stderr)
            asr_meta["terms_corrected"] = fixed_hits
            tpath.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            write_srt(rows, srt_path)
    except Exception as e:
        pass

    asr_meta.setdefault("chars", sum(len(r["text"]) for r in rows))
    asr_meta.setdefault("segments", len(rows))

    sents = to_sentences(rows)
    (out / "sentences.json").write_text(json.dumps(sents, ensure_ascii=False, indent=1),
                                        encoding="utf-8")

    cls = classify(pv, feat, rows, asr_meta)
    plan = make_plan(cls["style"], dur, asr_meta["chars"], cls["rate_unit"])
    chapters = find_chapters(sents or rows, dur)
    turns = mark_turns(sents or rows)

    policy = {"style": cls["style"], "confidence": cls["confidence"], "why": cls["why"],
              "asr": {"lang": asr_meta.get("language"), "chars": asr_meta["chars"],
                      "source": asr_meta.get("source", "asr"),
                      "segments": asr_meta["segments"], "sentences": len(sents),
                      "rate": cls["rate"], "rate_unit": cls["rate_unit"],
                      "cjk_ratio": cls["cjk_ratio"]},
              "plan": plan, "features": feat, "probe": pv}
    (out / "policy.json").write_text(json.dumps(policy, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "chapters.json").write_text(json.dumps(chapters, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "turns.json").write_text(json.dumps(turns, ensure_ascii=False, indent=1), encoding="utf-8")

    meta = {"title": src_info.get("title"), "url": src_info.get("url"),
            "duration": dur, "chars": asr_meta["chars"]}
    build_digest(meta, policy, chapters, turns, sents or rows, out, args.goal)

    storyboard_file = None
    if plan["engine"] == "storyboard" and not args.no_storyboard:
        storyboard_file = maybe_render_storyboard(media, plan, srt_path, out)

    res = {
        "status": "success",
        "hash": key,
        "out_dir": str(out).replace("\\", "/"),
        "title": src_info.get("title"),
        "url": src_info.get("url"),
        "style": cls["style"],
        "confidence": cls["confidence"],
        "engine": plan["engine"],
        "duration": round(dur, 1),
        "chars": asr_meta["chars"],
        "chapters": len(chapters),
        "turns": len(turns),
        "digest": str(out / "digest.md").replace("\\", "/"),
        "policy": str(out / "policy.json").replace("\\", "/"),
    }
    if storyboard_file:
        res["storyboard"] = storyboard_file.replace("\\", "/")

    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_digest.py — Dual-Track Multimodal Video Digest & Agent Skill Runner.

Features:
1. Auto-discovers a Python interpreter with `faster-whisper` installed (falls back to current `sys.executable`).
2. Injects configurable environment variables (`VIDEO_DIGEST_WHISPER_MODEL`, `VIDEO_DIGEST_COOKIES`, `VIDEO_DIGEST_FFMPEG`).
3. Routes CLI invocations across 5 specialized tools:
   - Default: Fast Decoupled Digest (S1-S5 style classification, Whisper ASR, DP chapters, Q/A turns, 16-grid storyboard)
   - `--ocr`: Timestamp-targeted bottom subtitle strip OCR spotcheck
   - `--register` / `--list-terms`: Self-healing terminology & ASR hotword glossary manager
   - `--clip` / `--inspect`: High-FPS motion energy & kinetic clip inspector
   - `--comments` / `--leads`: Comment lead miner (WBI signing + ~90% noise filtering + verification queries)

Usage:
  python run_digest.py BV1xxxxxxxxx
  python run_digest.py "https://www.bilibili.com/video/BV1xxxxxxxxx" --goal "Summarize core arguments"
  python run_digest.py --ocr BV1xxxxxxxxx --from 01:25 --to 01:40
  python run_digest.py --clip BV1xxxxxxxxx --from 01:20 --to 01:25 --fps 10
  python run_digest.py BV1xxxxxxxxx --comments --pages 3
  python run_digest.py --register "DeepSeek-V3" --alias "deep seek v3"
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

WORKSPACE = Path(__file__).parent.resolve()
TOOLS_DIR = WORKSPACE / "tools"
DIGEST_SCRIPT = TOOLS_DIR / "video_digest.py"


def check_faster_whisper(py_exe: str) -> bool:
    try:
        res = subprocess.run(
            [py_exe, "-c", "import faster_whisper; print('OK')"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return "OK" in res.stdout
    except Exception:
        return False


def find_capable_python() -> str:
    """Prefer current Python; optionally probe `VIDEO_DIGEST_PYTHON` or system python3."""
    if check_faster_whisper(sys.executable):
        return sys.executable

    extra_cands = [
        os.environ.get("VIDEO_DIGEST_PYTHON", ""),
        shutil.which("python3") or "",
        shutil.which("python") or "",
    ]
    for cand in extra_cands:
        if cand and cand != sys.executable and Path(cand).exists():
            if check_faster_whisper(cand):
                return cand

    return sys.executable


def setup_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    # Auto-detect optional local cookies file (ignored by .gitignore)
    if "VIDEO_DIGEST_COOKIES" not in env:
        for name in ("cookies.txt", "bili-cookies.txt"):
            cand = WORKSPACE / name
            if cand.exists():
                env["VIDEO_DIGEST_COOKIES"] = str(cand)
                break

    return env


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0

    target_py = find_capable_python()
    env = setup_env()

    if "--ocr" in sys.argv:
        ocr_args = [arg for arg in sys.argv[1:] if arg != "--ocr"]
        cmd = [target_py, str(TOOLS_DIR / "ocr_spotcheck.py")] + ocr_args
        return subprocess.Popen(cmd, env=env, cwd=str(WORKSPACE)).wait()

    if "--register" in sys.argv:
        reg_args = ["add"] + [arg for arg in sys.argv[1:] if arg != "--register"]
        cmd = [target_py, str(TOOLS_DIR / "glossary_manager.py")] + reg_args
        return subprocess.Popen(cmd, env=env, cwd=str(WORKSPACE)).wait()

    if "--list-terms" in sys.argv or "--terms" in sys.argv:
        cmd = [target_py, str(TOOLS_DIR / "glossary_manager.py"), "list"]
        return subprocess.Popen(cmd, env=env, cwd=str(WORKSPACE)).wait()

    if "--clip" in sys.argv or "--inspect" in sys.argv:
        clip_args = [arg for arg in sys.argv[1:] if arg not in ("--clip", "--inspect")]
        cmd = [target_py, str(TOOLS_DIR / "motion_clip_inspector.py")] + clip_args
        return subprocess.Popen(cmd, env=env, cwd=str(WORKSPACE)).wait()

    if any(flag in sys.argv for flag in ("--comments", "--leads", "--factcheck-comments", "--comment-leads")):
        flags = {"--comments", "--leads", "--factcheck-comments", "--comment-leads"}
        c_args = [arg for arg in sys.argv[1:] if arg not in flags]
        if "--out" not in c_args:
            c_args.extend(["--out", str(WORKSPACE / "_digest_cache" / "comments")])
        cmd = [target_py, str(TOOLS_DIR / "comment_miner.py")] + c_args
        return subprocess.Popen(cmd, env=env, cwd=str(WORKSPACE)).wait()

    cmd = [target_py, str(DIGEST_SCRIPT)] + sys.argv[1:]
    if "--out" not in sys.argv:
        cmd.extend(["--out", str(WORKSPACE / "_digest_cache")])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=str(WORKSPACE),
    )
    stdout, stderr = proc.communicate()

    if stderr:
        sys.stderr.write(stderr)
        sys.stderr.flush()

    if proc.returncode != 0:
        err_msg = {
            "status": "error",
            "returncode": proc.returncode,
            "error": stderr[-600:] if stderr else "Unknown execution error",
        }
        print(json.dumps(err_msg, ensure_ascii=False, indent=2))
        return proc.returncode

    output_lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    json_text = ""
    for i in range(len(output_lines) - 1, -1, -1):
        if output_lines[i] == "}" or output_lines[i].endswith("}"):
            for j in range(i, -1, -1):
                if output_lines[j].startswith("{"):
                    candidate = "\n".join(output_lines[j : i + 1])
                    try:
                        parsed = json.loads(candidate)
                        json_text = json.dumps(parsed, ensure_ascii=False, indent=2)
                        break
                    except Exception:
                        pass
            if json_text:
                break

    print(json_text if json_text else stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())

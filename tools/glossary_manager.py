#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""glossary_manager.py — 视频识别专有术语库与错词自进化映射管理模块。

核心功能：
1. 预热偏置（Pre-ASR Prompt）：将高频专有名词组织成 Whisper 的 initial_prompt，从声学解码端施加正偏置。
2. 确定性替换（Post-ASR Correction）：对转写结果进行字典级/正则级精确替换（如 "6.1STRA" -> "6.1Astra"）。
3. 持续自进化（Evolution Registry）：一旦 OCR 或人工比对发现新错词，一键登记，永久自愈！
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
from pathlib import Path

DEFAULT_GLOSSARY_PATH = Path(__file__).resolve().parent.parent / "config" / "glossary.json"


def load_glossary(path: Path | str = None) -> dict:
    p = Path(path) if path else DEFAULT_GLOSSARY_PATH
    if not p.exists():
        return {"version": "1.0", "hotwords": [], "replacements": {}, "history": []}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"version": "1.0", "hotwords": [], "replacements": {}, "history": []}


def save_glossary(data: dict, path: Path | str = None) -> None:
    p = Path(path) if path else DEFAULT_GLOSSARY_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_prompt_hotwords(data: dict = None, max_terms: int = 30) -> str:
    if data is None:
        data = load_glossary()
    words = data.get("hotwords", [])[:max_terms]
    if not words:
        return ""
    return "专有名词术语：" + "、".join(words) + "。"


def apply_replacements(text: str, data: dict = None) -> tuple[str, int]:
    """对单行或长文本应用已登记的词条替换，返回 (修正后文本, 替换次数)。"""
    if data is None:
        data = load_glossary()
    reps = data.get("replacements", {})
    if not reps or not text:
        return text, 0

    count = 0
    # 优先替换长度更长的短语，避免子串覆盖
    sorted_patterns = sorted(reps.keys(), key=len, reverse=True)
    for wrong in sorted_patterns:
        correct = reps[wrong]
        if wrong in text:
            occurrences = text.count(wrong)
            text = text.replace(wrong, correct)
            count += occurrences

    return text, count


def apply_replacements_to_rows(rows: list[dict], data: dict = None) -> tuple[list[dict], int]:
    """批量对 transcript rows 进行确定性替换。"""
    if data is None:
        data = load_glossary()
    total_fixed = 0
    for r in rows:
        if "text" in r and r["text"]:
            new_text, hits = apply_replacements(r["text"], data)
            if hits > 0:
                r["text"] = new_text
                total_fixed += hits
    return rows, total_fixed


def register_term(
    correct: str,
    aliases: list[str] = None,
    add_hotword: bool = True,
    source: str = "manual",
    path: Path | str = None
) -> dict:
    """登记一条正确的术语以及其常见的错误别名/同音字。"""
    data = load_glossary(path)
    aliases = [a.strip() for a in (aliases or []) if a.strip()]

    # 添加到热词列表
    if add_hotword and correct not in data["hotwords"]:
        data["hotwords"].append(correct)

    # 建立替换映射
    for wrong in aliases:
        if wrong != correct:
            data["replacements"][wrong] = correct

    # 记录学习历史
    now_str = datetime.datetime.now().isoformat(timespec="seconds")
    data.setdefault("history", []).append({
        "term": correct,
        "aliases": aliases,
        "source": source,
        "timestamp": now_str
    })

    save_glossary(data, path)
    return {
        "status": "success",
        "term": correct,
        "aliases": aliases,
        "total_hotwords": len(data["hotwords"]),
        "total_replacements": len(data["replacements"])
    }


def main():
    ap = argparse.ArgumentParser(description="自进化术语库管理工具")
    sub = ap.add_subparsers(dest="cmd")

    add_p = sub.add_parser("add", help="登记一条术语或错词映射")
    add_p.add_argument("term", help="正确术语，如 Astra")
    add_p.add_argument("--alias", action="append", help="错误别名/同音字（可多次传入），如 --alias STRA")
    add_p.add_argument("--source", default="manual", help="记录来源，如 ocr_verified / manual")
    add_p.add_argument("--no-hotword", action="store_true", help="不加入 Whisper 预热词")

    list_p = sub.add_parser("list", help="查看当前术语库统计与最新词条")
    test_p = sub.add_parser("test", help="测试一段文本的自动校正效果")
    test_p.add_argument("text", help="测试文本")

    args = ap.parse_args()
    if args.cmd == "add":
        res = register_term(
            correct=args.term,
            aliases=args.alias,
            add_hotword=not args.no_hotword,
            source=args.source
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "list":
        data = load_glossary()
        print(f"当前热词数量: {len(data.get('hotwords', []))}")
        print(f"当前替换映射: {len(data.get('replacements', []))}")
        print("\n最近登记的 5 条历史:")
        for h in data.get("history", [])[-5:]:
            print(f"  • {h['term']} <- {h.get('aliases', [])}  [{h.get('source')}]")
    elif args.cmd == "test":
        data = load_glossary()
        fixed, count = apply_replacements(args.text, data)
        print(f"原文: {args.text}")
        print(f"校正: {fixed}  (替换次数: {count})")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

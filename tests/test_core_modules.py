# -*- coding: utf-8 -*-
"""Offline unit tests for core video-digest-skill modules (no network/GPU required)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import comment_miner
import glossary_manager
import ocr_spotcheck


class TestVideoDigestCore(unittest.TestCase):
    def test_comment_high_entropy_scoring_filters_noise(self) -> None:
        noisy_score, noisy_ents, _ = comment_miner.score_comment("哈哈哈支持顶", [])
        tech_score, tech_ents, tech_queries = comment_miner.score_comment(
            "按斯特藩-玻尔兹曼定律验算，ISS EATCS 散热器约 14kW / 741kg，NASA NTRS 论文有完整温标数据。",
            ["补充：谷歌与 Planet 的 TPU 在轨散热测试也给出明确热容上限。"],
        )

        self.assertEqual(noisy_score, 0.0)
        self.assertEqual(noisy_ents, [])
        self.assertGreater(tech_score, 5.0)
        self.assertGreaterEqual(len(tech_ents), 1)
        self.assertIsInstance(tech_queries, list)

    def test_parse_bvid(self) -> None:
        self.assertEqual(comment_miner.parse_bvid("BV1NYpf6NEfD"), "BV1NYpf6NEfD")
        self.assertEqual(
            comment_miner.parse_bvid("https://www.bilibili.com/video/BV13fxa6VEe7/?spm_id_from=333"),
            "BV13fxa6VEe7",
        )

    def test_glossary_replacement_and_hotwords(self) -> None:
        sample = "我们对比了 Cloud模型 与 deep seek v3 在 EM Context 下的表现。"
        fixed, count = glossary_manager.apply_replacements(sample)
        self.assertEqual(count, 3)
        self.assertIn("Claude模型", fixed)
        self.assertIn("DeepSeek-V3", fixed)
        self.assertIn("1M Context", fixed)

        hotwords = glossary_manager.get_prompt_hotwords()
        self.assertIn("DeepSeek", hotwords)

    def test_ocr_time_parsing(self) -> None:
        self.assertAlmostEqual(ocr_spotcheck.parse_time("01:25"), 85.0)
        self.assertAlmostEqual(ocr_spotcheck.parse_time("01:02:03"), 3723.0)
        self.assertEqual(ocr_spotcheck.format_time(85.0), "01:25.000")

    def test_syntax_all_python_modules(self) -> None:
        for py_file in [ROOT / "run_digest.py", *sorted(TOOLS.glob("*.py"))]:
            spec = importlib.util.spec_from_file_location(py_file.stem, py_file)
            self.assertIsNotNone(spec, f"Failed spec for {py_file}")


if __name__ == "__main__":
    unittest.main()

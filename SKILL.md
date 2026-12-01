---
name: video-digest-skill
description: Dual-track multimodal video analysis skill (Bilibili BV/URL or local video). Routes between low-token fast decoupled digest (Whisper ASR + DP chapters + 16-grid storyboard), native multimodal zoom clipping, timestamp-targeted OCR spotcheck, self-healing glossary, and high-entropy comment lead mining.
---

# video-digest-skill: Dual-Track Multimodal Video Analysis Protocol

## 0. Pre-Flight Intent Triage (Text vs Visual)

Before invoking any tool, classify the user's primary intent into one of two tracks (plus an optional orthogonal fact-checking probe):

1. **Track 1 — Fast Decoupled Digest (`Text / Logic Driven`)**
   - **Best for**: Slides/PPT talks (S1), interviews/podcasts (S2), conceptual explainers.
   - **Command**: `python run_digest.py "<URL_or_BV_or_LocalPath>"`
   - **Outputs**: `policy.json`, `chapters.json`, `turns.json`, `digest.md`, and optional 16-grid `storyboard.png`.
2. **Track 2 — Native Multimodal & Kinetic Zoom (`Visual / UI Operation Driven`)**
   - **Best for**: Software tutorials (S3), IDE debugging, UI clicks, CAD/modeling, kinetic motion/AMV (S5).
   - **Command**: `python run_digest.py --clip "<URL_or_BV>" --from mm:ss --to mm:ss --fps 10`
   - **Outputs**: Cropped `clip.mp4`, dense frame sequence, and `inspect.json` (`peak_energy_moment`, `peak_accel_moment`).
3. **Orthogonal Add-on — Comment Lead Mining & Fact-Check (`Controversy / Speculation`)**
   - **Rule**: Never treat comments as ground truth; treat them strictly as a **high-entropy lead generator** (filtering ~90% emotional noise to surface engineering metrics, papers, or counter-claims).
   - **Command**: `python run_digest.py "<URL_or_BV>" --comments --pages 3`
   - **Closed Loop**: Read `comments_leads.json` -> run external web search against `suggested_verification_queries` -> issue a verified fact-check verdict.

## 1. Verification on Doubt (Targeted OCR & Self-Healing Glossary)

Whenever ASR transcripts contain suspicious homophones, conflicting numbers, or model codenames:

```bash
# Spotcheck bottom 20% subtitle strip via timestamp-targeted OCR
python run_digest.py --ocr "<URL_or_BV>" --from 01:25 --to 01:40

# Register verified term so future transcripts self-heal automatically
python run_digest.py --register "CanonicalTerm" --alias "WrongASRText"
```

## 2. Quality Guardrails

- **Never fabricate timestamps**: Every `[mm:ss]` reference must originate from `digest.md`, `storyboard.png`, or `inspect.json`.
- **Hybrid Zoom Pattern**: For long tutorials, run Track 1 first to locate high-density hands-on intervals, then run `--clip` only on the target segment before sending to a native multimodal model.

# Video Digest Skill (`video-digest-skill`)

> **Dual-Track Multimodal Video Analysis Engine & Standard AI Agent Skill Plugin.**
>
> 面向 AI Agent 与长视频理解场景的低 Token 多模态解耦分析引擎：以**前置意图路由（文字/逻辑 vs 画面/实操）**驱动双主轨管线，集成 **Whisper ASR + 动态规划（DP）自适应章节切分 + 16 宫格分镜拼图 + 时间码定点 OCR 热词自愈 + 评论区高熵线索挖掘**，并遵循标准 `SKILL.md` 规范封装，可直接作为外部 Agent Skill 插件调度。

---

## 核心痛点与架构设计

直接将 20–60 分钟的长视频全量送入多模态大模型面临三大工程瓶颈：
1. **Token 与算力成本失控**：静态 PPT 演讲或人物访谈按 1 FPS 抽帧会消耗数十万视觉 Token，信噪比极低；
2. **ASR 专有名词失真**：语音识别在前沿模型代号、英文缩写与学科术语上易产生同音错字（如 `Claude` → `Cloud`、`DeepSeek-V3` → `deep seek 3`）；
3. **单源信息盲区**：热点科普或行业争议视频常包含片面推论，而评论区 90%+ 为情绪化水军，人工翻检效率极低。

### 双主轨路由 + 正交考据外挂架构

```mermaid
flowchart LR
    Input["Video Input\n(Bilibili BV / URL / Local MP4)"] --> Triage{"前置意图路由\nText vs Visual"}

    Triage -->|"口播 / PPT (S1) / 访谈 (S2)"| Track1["主轨一：极速低 Token 解耦流"]
    Triage -->|"软件实操 (S3) / 动效卡点 (S5)"| Track2["主轨二：原生多模态 & 局部显微镜流"]

    subgraph Decoupled["Fast Decoupled Pipeline"]
        Track1 --> Feat["60帧特征采样 & S1-S5 风格判定"]
        Feat --> ASR["字幕优先 / Whisper ASR + 热词注入"]
        ASR --> DP["动态规划 (DP) 自适应章节 & Q/A 轮次"]
        Feat --> Grid["16宫格关键分镜 (storyboard.png)"]
        DP --> Digest["结构化证据包 (digest.md + JSON)"]
        Grid --> Digest
    end

    subgraph Verify["Verification & Zoom"]
        Digest -->|"台词存疑 / 术语冲突"| OCR["时间码底部字幕条带定点 OCR\n(ocr_spotcheck.py)"]
        OCR -->|"见过一次，永久自愈"| Gloss["自进化热词映射库\n(glossary_manager.py)"]
        Track2 --> Clip["高频密集切片 & 像素位移能量\n(motion_clip_inspector.py)"]
    end

    subgraph FactCheck["正交外挂：评论区高熵线索探针"]
        Input -.->|"--comments"| WBI["WBI 动态签名抓取"]
        WBI --> Funnel["多维规则打分漏斗\n(过滤 ~90% 情绪噪音)"]
        Funnel --> Queries["提取工程参数/争议点\n生成 Verification Queries 供 Agent 交叉核验"]
    end
```

---

## 核心模块一览

| 模块文件 | 职责与核心技术 |
| :--- | :--- |
| `run_digest.py` | 统一 CLI 调度与环境探测入口，返回标准化 JSON 结果包供 Agent 直接消费 |
| `tools/video_digest.py` | 60 帧特征采样、S1–S5 风格判定、字幕优先提取 / `faster-whisper` ASR、DP 自适应章节切分、Q/A 轮次抽取与 16 宫格分镜联动 |
| `tools/ocr_spotcheck.py` | 针对 ASR 低置信度区间，按精确时间码截取画面底部 20% 字幕条带执行真机 OCR 校准 |
| `tools/glossary_manager.py` | 专有名词热词库与错词映射自愈管理器（`config/glossary.json`），支持实时登记与批量替换 |
| `tools/comment_miner.py` | Bilibili WBI 签名评论抓取 + 高熵技术线索评分漏斗（过滤 ~90% 情绪噪音，输出待核验检索词） |
| `tools/motion_clip_inspector.py` | 高频切片（10–15 FPS）+ OpenCV 帧间像素位移能量与加速度峰值计算，服务于实操变焦与动效卡点 |
| `SKILL.md` | 标准化 AI Agent Skill 指令规范（可直接挂载至支持 Skill 协议的 Agent 框架） |

---

## 快速开始 (Quick Start)

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

- **必备系统工具**：`ffmpeg` / `ffprobe`（加入系统 `PATH` 或通过环境变量 `VIDEO_DIGEST_FFMPEG` 指定）
- **可选加速组件**：
  - 本地离线 ASR：`pip install faster-whisper`（可通过 `VIDEO_DIGEST_WHISPER_MODEL` 指定本地模型目录）
  - 定点字幕 OCR：`pip install rapidocr-onnxruntime`（或 `paddleocr`）
  - 可选 Bilibili 登录态：如需访问高清晰度流或深层评论，可通过环境变量 `VIDEO_DIGEST_COOKIES=/path/to/cookies.txt` 指定（切勿提交到仓库）

### 2. 命令行用法

```bash
# 1. 主轨一：极速低 Token 解耦分析（支持 BV 号 / URL / 本地 MP4）
python run_digest.py BV1xxxxxxxxx
python run_digest.py "https://www.bilibili.com/video/BV1xxxxxxxxx" --goal "梳理核心技术论证与分歧"

# 2. 疑点时间码定点 OCR 字幕校准
python run_digest.py --ocr BV1xxxxxxxxx --from 01:25 --to 01:40
python run_digest.py --ocr BV1xxxxxxxxx --at 01:28

# 3. 术语库自愈登记（见过一次，后续 ASR 自动修正）
python run_digest.py --register "DeepSeek-V3" --alias "deep seek v3" --alias "deepseek 3"
python run_digest.py --list-terms

# 4. 局部显微镜 / 动效动力学高频切片
python run_digest.py --clip BV1xxxxxxxxx --from 01:20 --to 01:25 --fps 10

# 5. 正交外挂：评论区高熵线索淘金（过滤 ~90% 情绪噪音，输出交叉核验检索词）
python run_digest.py BV1xxxxxxxxx --comments --pages 3
```

### 3. 运行离线单元测试

```bash
python -m unittest discover -s tests -v
```

---

## 作为 AI Agent Skill 插件接入

将本仓库中的 `SKILL.md` 挂载至你的 Agent Skill 目录，并在 Agent 工具环境中暴露 `run_digest.py` 的 CLI 调度权限即可实现：
- 自动根据用户提问意图判定走「极速解耦流」还是「原生多模态实操流」；
- 自动在台词出现同音术语冲突时触发 `--ocr` 闭环校验并调用 `--register` 更新热词库；
- 面对争议科普视频自动触发 `--comments` 获取高熵线索，再结合 Agent 的 Web Search 工具完成事实核查闭环。

## License

MIT License

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""comment_miner.py — Bilibili 视频评论区盲点探针与高价值线索抽取器。

定位与设计哲学：
1. 评论区不是真理库，而是高熵线索生成器（Lead Generator）。
2. 从大量情绪与立场宣泄中，以极高信噪比筛选出具备【具体实体、定量参数、机理纠错、一手文献】的高价值评论。
3. 自动化生成检验假设（Hypotheses）与二次考据检索词（Verification Queries），供 AI Agent 执行交叉核查。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from functools import reduce
from pathlib import Path

# 控制台编码自愈
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

MIXIN_KEY_ENC_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49,
    33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40,
    61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11,
    36, 20, 34, 44, 52
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.bilibili.com",
}


def get_mixin_key(orig: str) -> str:
    return reduce(lambda s, i: s + orig[i], MIXIN_KEY_ENC_TAB, "")[:32]


def enc_wbi(params: dict, img_key: str, sub_key: str) -> dict:
    mixin_key = get_mixin_key(img_key + sub_key)
    curr_time = round(time.time())
    params["wts"] = curr_time
    params = dict(sorted(params.items()))
    params = {
        k: "".join(filter(lambda c: c not in "!'()*", str(v)))
        for k, v in params.items()
    }
    query = urllib.parse.urlencode(params)
    wbi_sign = hashlib.md5((query + mixin_key).encode("utf-8")).hexdigest()
    params["w_rid"] = wbi_sign
    return params


def get_wbi_keys() -> tuple[str, str]:
    url = "https://api.bilibili.com/x/web-interface/nav"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=10) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        wbi_img = res.get("data", {}).get("wbi_img", {})
        img_url = wbi_img.get("img_url", "")
        sub_url = wbi_img.get("sub_url", "")
        img_key = img_url.rsplit("/", 1)[1].split(".")[0]
        sub_key = sub_url.rsplit("/", 1)[1].split(".")[0]
        return img_key, sub_key


def parse_bvid(target: str) -> str:
    target = target.strip()
    match = re.search(r"BV[0-9A-Za-z]{10}", target)
    if match:
        return match.group(0)
    return target


def fetch_video_meta(bvid: str) -> dict:
    url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=10) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        if res.get("code") == 0:
            return res.get("data", {})
        raise RuntimeError(f"获取视频元数据失败: {res.get('message')}")


# --- 线索特征判定与打分引擎 ---
RE_UNITS = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:kw|w|mw|gw|kg|t|吨|度|k|m|cm|m²|m2|w/m|w/m²|v|a|h|min|分钟|秒|年)\b",
    re.I,
)
RE_TECHNICAL_TERMS = re.compile(
    r"(stefan|boltzmann|斯特藩|玻尔兹曼|辐射|对流|传导|热管|散热|液氨|换热|温标|开尔文|绝对零度|"
    r"黑体|吸收率|发射率|emissivity|功率|功耗|热阻|相变|潜热|逆卡诺|制冷|导热率|热容)",
    re.I,
)
RE_ENTITIES = re.compile(
    r"(iss|eatcs|pvr|nasa|cnsa|esa|spacex|starlink|星链|空间站|天和|天宫|卫星|轨道|太阳同步|"
    r"微波背景|tpu|gpu|英伟达|gb200|gb300|h100|b200|suncatcher|芯片|算力|数据中心|散热器)",
    re.I,
)
RE_CITATIONS = re.compile(
    r"(论文|文献|doi|白皮书|财报|招股书|法案|公报|投票|ballot|ordinance|听证会|外媒|报道|原话|采访|手册|标准)",
    re.I,
)
RE_FORMULAS = re.compile(
    r"(t\^4|t4|四次方|根号|除以|乘以|反比|正比|常数|数量级|10\^-8|10\^|公式)",
    re.I,
)

# 纯垃圾/情绪词负向惩罚
RE_NOISE = re.compile(
    r"^(哈哈+|笑死|卧槽|太牛了|支持|顶|打卡|第一|前排|马圣|殖人|水军|急了|乐|小丑|\?+|？+|!+|！+)+$"
)


def score_comment(text: str, sub_texts: list[str]) -> tuple[float, list[str], list[str]]:
    """为单条评论计算信息量与线索得分，提取关键实体与潜在检验 Query。"""
    full_text = text + " " + " ".join(sub_texts)
    if RE_NOISE.match(text.strip()):
        return 0.0, [], []

    score = 0.0
    detected_entities = []

    # 1. 单位与定量参数 (每匹配到一组 +2 分)
    unit_matches = [m.group(0).strip() for m in RE_UNITS.finditer(full_text)]
    if unit_matches:
        score += min(len(unit_matches) * 2.0, 6.0)

    # 2. 技术热学概念 (+2.5 分)
    tech_found = RE_TECHNICAL_TERMS.findall(full_text)
    if tech_found:
        unique_tech = list(set(t.lower() for t in tech_found))
        score += min(len(unique_tech) * 2.5, 7.5)
        detected_entities.extend(unique_tech)

    # 3. 航天/芯片具体实体 (+3.0 分)
    ent_found = RE_ENTITIES.findall(full_text)
    if ent_found:
        unique_ent = list(set(e.lower() for e in ent_found))
        score += min(len(unique_ent) * 3.0, 9.0)
        detected_entities.extend(unique_ent)

    # 4. 论文与信源引用 (+3.0 分)
    cite_found = RE_CITATIONS.findall(full_text)
    if cite_found:
        unique_cite = list(set(c.lower() for c in cite_found))
        score += min(len(unique_cite) * 3.0, 6.0)
        detected_entities.extend(unique_cite)

    # 5. 公式/机理指瑕 (+2.5 分)
    form_found = RE_FORMULAS.findall(full_text)
    if form_found:
        score += 2.5

    # 6. 长度与结构加分
    if len(text) > 80:
        score += 2.0
    if len(text) > 200:
        score += 2.0

    detected_entities = list(set(detected_entities))

    # 生成二次验证检索词
    verification_queries = []
    if detected_entities:
        top_terms = detected_entities[:3]
        if unit_matches:
            sample_unit = unit_matches[0]
            verification_queries.append(f'"{top_terms[0]}" "{sample_unit}"')
        verification_queries.append(" ".join([f'"{t}"' for t in top_terms]))

    return round(score, 2), detected_entities, verification_queries


def fetch_comments(
    aid: int,
    max_pages: int = 4,
    cookies_file: str | None = None,
) -> list[dict]:
    """通过 WBI 接口分页爬取热门评论及其热门楼中楼。"""
    img_key, sub_key = get_wbi_keys()
    comments = []
    current_offset = ""

    req_headers = dict(HEADERS)
    # 如果提供了 cookies 文件，解析其内容注入
    if cookies_file and os.path.exists(cookies_file):
        cookie_parts = []
        try:
            with open(cookies_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 7:
                        cookie_parts.append(f"{parts[5]}={parts[6]}")
            if cookie_parts:
                req_headers["Cookie"] = "; ".join(cookie_parts)
        except Exception:
            pass

    for page in range(max_pages):
        p_str = (
            json.dumps({"offset": current_offset}, separators=(",", ":"))
            if current_offset
            else '{"offset":""}'
        )
        params = {
            "oid": aid,
            "type": 1,
            "mode": 3,
            "pagination_str": p_str,
            "plat": 1,
            "web_location": 1315875,
        }
        signed_params = enc_wbi(params, img_key, sub_key)
        query_str = urllib.parse.urlencode(signed_params)
        url = f"https://api.bilibili.com/x/v2/reply/wbi/main?{query_str}"

        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                d = res.get("data", {})
                replies = d.get("replies", []) or []
                if not replies:
                    break

                for r in replies:
                    sub_list = []
                    for sr in r.get("replies") or []:
                        sub_list.append(
                            {
                                "rpid": sr.get("rpid"),
                                "user": sr.get("member", {}).get("uname"),
                                "like": sr.get("like", 0),
                                "message": sr.get("content", {}).get("message", ""),
                            }
                        )
                    comments.append(
                        {
                            "rpid": r.get("rpid"),
                            "user": r.get("member", {}).get("uname"),
                            "like": r.get("like", 0),
                            "rcount": r.get("rcount", 0),
                            "message": r.get("content", {}).get("message", ""),
                            "sub_replies": sub_list,
                        }
                    )

                cursor = d.get("cursor", {})
                if cursor.get("is_end"):
                    break
                next_offset = cursor.get("pagination_reply", {}).get("next_offset")
                if not next_offset or next_offset == current_offset:
                    break
                current_offset = next_offset
                time.sleep(0.3)
        except Exception as e:
            sys.stderr.write(f"爬取评论分页失败 page={page+1}: {e}\n")
            break

    return comments


def mine_leads(
    bvid_or_url: str,
    max_pages: int = 4,
    out_dir: Path | None = None,
    use_cookies: bool = False,
) -> dict:
    """对指定视频爬取评论并提纯出高信息量考据线索包。"""
    bvid = parse_bvid(bvid_or_url)
    meta = fetch_video_meta(bvid)
    aid = meta.get("aid")
    title = meta.get("title", "")
    total_reply_count = meta.get("stat", {}).get("reply", 0)

    # 默认使用匿名 WBI 抓取（B站对匿名 WBI 开放完整的 20条/页分页；某些静态 Cookie 反而会被限制为仅 3 条置顶）
    cookie_path = (os.environ.get("VIDEO_DIGEST_COOKIES") or os.environ.get("BILIBILI_COOKIES")) if use_cookies else None
    raw_comments = fetch_comments(aid, max_pages=max_pages, cookies_file=cookie_path)
    if not raw_comments and not use_cookies and (os.environ.get("VIDEO_DIGEST_COOKIES") or os.environ.get("BILIBILI_COOKIES")):
        # 匿名抓取失败时尝试带 Cookie 兜底
        raw_comments = fetch_comments(
            aid, max_pages=max_pages, cookies_file=(os.environ.get("VIDEO_DIGEST_COOKIES") or os.environ.get("BILIBILI_COOKIES"))
        )

    scored_leads = []
    noise_count = 0

    for c in raw_comments:
        msg = c["message"]
        sub_msgs = [s["message"] for s in c.get("sub_replies", [])]
        score, entities, queries = score_comment(msg, sub_msgs)

        if score >= 4.0:
            scored_leads.append(
                {
                    "rpid": c["rpid"],
                    "user": c["user"],
                    "like": c["like"],
                    "rcount": c["rcount"],
                    "lead_score": score,
                    "comment_text": msg,
                    "top_sub_replies": [s["message"] for s in c["sub_replies"][:2]],
                    "detected_entities": entities,
                    "suggested_verification_queries": queries,
                }
            )
        else:
            noise_count += 1

    # 按线索得分与点赞量综合降序排列
    scored_leads.sort(key=lambda x: (x["lead_score"], x["like"]), reverse=True)

    result_package = {
        "status": "ok",
        "video_info": {
            "bvid": bvid,
            "aid": aid,
            "title": title,
            "total_comments_in_thread": total_reply_count,
            "sampled_comments": len(raw_comments),
            "filtered_noise_count": noise_count,
            "high_value_leads_count": len(scored_leads),
        },
        "high_potential_leads": scored_leads,
    }

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file = out_dir / "comments_leads.json"
        with open(save_file, "w", encoding="utf-8") as f:
            json.dump(result_package, f, ensure_ascii=False, indent=2)
        result_package["saved_to"] = str(save_file)

    return result_package


def main() -> int:
    parser = argparse.ArgumentParser(description="Bilibili 视频评论区盲点探针与高价值线索抽取器")
    parser.add_argument("target", help="Bilibili 视频 URL、BV 号或 AID")
    parser.add_argument("--pages", type=int, default=4, help="爬取页数 (每页20条，默认4页80条)")
    parser.add_argument("--out", type=str, default="", help="输出目录 (保存 comments_leads.json)")
    parser.add_argument("--use-cookies", action="store_true", help="强制使用本地 cookies.txt（通过 VIDEO_DIGEST_COOKIES 指定）")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else None
    leads_pkg = mine_leads(args.target, max_pages=args.pages, out_dir=out_path, use_cookies=args.use_cookies)

    # 终端输出精简 JSON 证据包
    print(json.dumps(leads_pkg, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

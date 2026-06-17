"""抽样测试 iTunes Search API 对 Liked Songs 的命中率。

用法：
    python scripts/probe_itunes_coverage.py [sample_size]

默认随机抽 50 首。
"""

import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT_DIR / "data" / "spotify_metadata.json"

ITUNES_ENDPOINT = "https://itunes.apple.com/search"


def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)  # 去掉括号注释 (Remastered) [Live] 等
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def artist_match(spotify_artist: str, itunes_artist: str) -> bool:
    """判断两个艺术家名是否实质上同一人。"""
    a = normalize(spotify_artist)
    b = normalize(itunes_artist)
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    a_tokens = set(a.split())
    b_tokens = set(b.split())
    if not a_tokens or not b_tokens:
        return False
    overlap = len(a_tokens & b_tokens) / max(len(a_tokens), len(b_tokens))
    return overlap >= 0.5


def probe_one(client: httpx.Client, track: dict) -> dict:
    """查询一首歌在 iTunes 的匹配情况。"""
    title = track["name"]
    artist = track["artists"][0] if track["artists"] else ""
    query = f"{artist} {title}"

    try:
        resp = client.get(
            ITUNES_ENDPOINT,
            params={"term": query, "entity": "song", "limit": 3},
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return {"status": "error", "error": str(e), "query": query}

    results = data.get("results", [])
    if not results:
        return {"status": "no_result", "query": query}

    for r in results:
        if artist_match(artist, r.get("artistName", "")):
            return {
                "status": "hit",
                "query": query,
                "preview_url": r.get("previewUrl"),
                "matched_artist": r.get("artistName"),
                "matched_title": r.get("trackName"),
            }

    return {
        "status": "wrong_match",
        "query": query,
        "top_result_artist": results[0].get("artistName"),
        "top_result_title": results[0].get("trackName"),
    }


def main():
    sample_size = int(sys.argv[1]) if len(sys.argv) > 1 else 50

    if not METADATA_PATH.exists():
        print(f"找不到 {METADATA_PATH}，请先运行 scripts/fetch_metadata.py")
        sys.exit(1)

    with open(METADATA_PATH, encoding="utf-8") as f:
        data = json.load(f)

    tracks = list(data["tracks"].values())
    print(f"总歌曲数: {len(tracks)}")

    sample = random.sample(tracks, min(sample_size, len(tracks)))
    print(f"随机抽样 {len(sample)} 首测试 iTunes 命中率...\n")

    hits = []
    no_results = []
    wrong_matches = []
    errors = []
    has_preview = 0

    with httpx.Client() as client:
        for i, t in enumerate(sample, 1):
            r = probe_one(client, t)
            label = f"  [{i}/{len(sample)}] {t['artists'][0]} - {t['name'][:40]}"

            if r["status"] == "hit":
                hits.append((t, r))
                if r.get("preview_url"):
                    has_preview += 1
                print(f"{label} ✓")
            elif r["status"] == "no_result":
                no_results.append(t)
                print(f"{label} ✗ 无结果")
            elif r["status"] == "wrong_match":
                wrong_matches.append((t, r))
                print(f"{label} ✗ 错配 → {r['top_result_artist']} - {r['top_result_title'][:30]}")
            else:
                errors.append((t, r))
                print(f"{label} ⚠ {r['error']}")

            time.sleep(3.0)  # 避开 20/min 限流

    n = len(sample)
    hit_rate = len(hits) / n * 100
    preview_rate = has_preview / n * 100

    print(f"\n{'=' * 50}")
    print(f"抽样总数: {n}")
    print(f"命中 (artist 匹配):    {len(hits)} ({hit_rate:.1f}%)")
    print(f"  ├ 其中有 preview_url: {has_preview} ({preview_rate:.1f}%)")
    print(f"无结果:                {len(no_results)}")
    print(f"错配 (不同 artist):    {len(wrong_matches)}")
    print(f"请求出错:              {len(errors)}")

    if no_results[:5]:
        print(f"\n没结果的样例:")
        for t in no_results[:5]:
            print(f"  - {t['artists'][0]} - {t['name']}")

    if wrong_matches[:5]:
        print(f"\n错配的样例:")
        for t, r in wrong_matches[:5]:
            print(f"  - {t['artists'][0]} - {t['name']}")
            print(f"      → 返回了: {r['top_result_artist']} - {r['top_result_title']}")

    print(f"\n{'=' * 50}")
    if preview_rate >= 60:
        print("✓ 覆盖率不错，建议走 iTunes 全量方案")
    elif preview_rate >= 30:
        print("⚠ 覆盖率一般，建议 iTunes + yt-dlp 混合")
    else:
        print("✗ 覆盖率低，建议直接走 yt-dlp")


if __name__ == "__main__":
    main()

"""离线验证：last.fm 协同过滤(CF)「相似歌」能否当外部推荐的召回信号。

承接 clap_gate_validation：CLAP 音频相似度当口味闸门 AUC≈0.5（无效），结论是缺的
信号在「行为/协同」而非音频。本脚本验证 last.fm CF 召回质量。

验证思路（CF 版留一法，用你自己的库当裁判）
------------------------------------------------
从库里抽 N 首当种子 → 问 last.fm「和它相似的歌」→ 看返回里有多少**本来就在你库里**。
- 库内重叠率高 = last.fm 的「相似」和你真实口味对齐 = 它召回的【不在库里】那些歌
  就是高质量外部候选。
- 基线：随机歌的库内重叠率 ≈ 0（1287 首 / 全球曲库，几乎撞不上）。

两级召回（本轮新增）
--------------------
1. track.getSimilar —— 单曲级 CF，最准。
2. 查无结果时退到 artist.getSimilar —— 艺人级 CF，覆盖冷门歌（真功能里这一层之后
   再接 artist.getTopTracks 拿具体歌，验证阶段只看「相似艺人有多少在库」）。

匹配（本轮加固）
----------------
- _norm 保留 假名/谚文/汉字（修原 bug：原来把假名谚文删光了）。
- CJK 标题足够独特 → 放宽为「标题命中即算库内」，捞回 Jay Chou↔周杰倫 这类
  罗马化艺人名错配。拉丁标题仍要求 artist+title 双匹配（防 Hello 之类撞名）。

运行
----
    .env 需有 LASTFM_API_KEY；然后：
    D:/Anaconda3/envs/llm/python.exe scripts/validate_lastfm_cf.py
    可选： --seeds 30  --limit 50  --show 8
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from src.db.connection import conn_ctx  # noqa: E402

LASTFM_ENDPOINT = "http://ws.audioscrobbler.com/2.0/"

# 假名(U+3040–30FF) / 谚文(U+AC00–D7AF) / CJK 汉字(U+4E00–9FFF)
_CJK_RE = re.compile(r"[぀-ヿ가-힯一-鿿]")
_KEEP_RE = re.compile(r"[^a-z0-9぀-ヿ가-힯一-鿿]+")


# ---------------------------------------------------------------------------
# 归一化匹配
# ---------------------------------------------------------------------------
def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)            # 去括号内容（remaster/version 等）
    s = re.sub(r"\b(feat|ft|featuring)\b.*", "", s)  # 去 feat 之后
    s = re.sub(r"^the\s+", "", s)                    # 去开头 the
    s = _KEEP_RE.sub(" ", s)                         # 仅留 字母数字 + 假名/谚文/汉字
    return re.sub(r"\s+", " ", s).strip()


def _has_cjk(s: str) -> bool:
    return bool(_CJK_RE.search(s))


class LibIndex:
    """库内匹配索引。

    strict_pairs : {(norm_artist, norm_title)}      —— 拉丁歌要求双匹配
    cjk_titles   : {norm_title}  仅含 CJK 标题       —— 标题独特，命中即算（捞罗马化错配）
    artists      : {norm_artist}                     —— 艺人级 overlap 用
    """

    def __init__(self, library: list[tuple[str, str]]):
        self.strict_pairs: set[tuple[str, str]] = set()
        self.cjk_titles: set[str] = set()
        self.artists: set[str] = set()
        for artist, title in library:
            na, nt = _norm(artist), _norm(title)
            if na and nt:
                self.strict_pairs.add((na, nt))
            if na:
                self.artists.add(na)
            if nt and _has_cjk(title):
                self.cjk_titles.add(nt)

    def is_track(self, artist: str, title: str) -> bool:
        na, nt = _norm(artist), _norm(title)
        if (na, nt) in self.strict_pairs:
            return True
        # CJK 标题独特性放宽：标题在库且含 CJK → 视为同一首（容忍艺人名罗马化差异）
        if nt and _has_cjk(title) and nt in self.cjk_titles:
            return True
        return False

    def is_artist(self, artist: str) -> bool:
        return _norm(artist) in self.artists


# ---------------------------------------------------------------------------
# 取库
# ---------------------------------------------------------------------------
def _load_library() -> list[tuple[str, str]]:
    sql = """
        SELECT t.artists, t.name
        FROM tracks t
        WHERE t.in_liked_songs = TRUE AND t.excluded = FALSE;
    """
    out: list[tuple[str, str]] = []
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql)
        for arts, name in cur.fetchall():
            artist = (arts[0] if arts else "").strip()
            if artist and name:
                out.append((artist, name))
    return out


# ---------------------------------------------------------------------------
# last.fm
# ---------------------------------------------------------------------------
def _get(client: httpx.Client, params: dict) -> dict:
    try:
        resp = client.get(LASTFM_ENDPOINT, params=params, timeout=15.0)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:  # noqa: BLE001
        print(f"    [warn] 请求失败 {params.get('method')}: {e}")
        return {}


def _track_similar(
    client: httpx.Client, key: str, artist: str, title: str, limit: int
) -> list[tuple[str, str, float]]:
    data = _get(client, {
        "method": "track.getsimilar", "artist": artist, "track": title,
        "api_key": key, "format": "json", "limit": limit, "autocorrect": 1,
    })
    tracks = (data.get("similartracks") or {}).get("track") or []
    out = []
    for t in tracks:
        a = (t.get("artist") or {}).get("name", "")
        n = t.get("name", "")
        try:
            m = float(t.get("match", 0.0))
        except (TypeError, ValueError):
            m = 0.0
        if a and n:
            out.append((a, n, m))
    return out


def _artist_similar(
    client: httpx.Client, key: str, artist: str, limit: int
) -> list[tuple[str, float]]:
    data = _get(client, {
        "method": "artist.getsimilar", "artist": artist,
        "api_key": key, "format": "json", "limit": limit, "autocorrect": 1,
    })
    arts = (data.get("similarartists") or {}).get("artist") or []
    out = []
    for a in arts:
        name = a.get("name", "")
        try:
            m = float(a.get("match", 0.0))
        except (TypeError, ValueError):
            m = 0.0
        if name:
            out.append((name, m))
    return out


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--show", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    key = os.environ.get("LASTFM_API_KEY", "").strip()
    if not key:
        print("⚠ 没找到 LASTFM_API_KEY。https://www.last.fm/api/account/create 拿 key 后写进 .env")
        return

    library = _load_library()
    print(f"库内歌(带 artist+title): {len(library)}")
    if len(library) < 50:
        print("⚠ 库太小，结果不可信。")
        return

    idx = LibIndex(library)
    rng = random.Random(args.seed)
    seeds = rng.sample(library, min(args.seeds, len(library)))

    # track 级统计
    tk_returned = tk_in_lib = 0
    tk_overlaps: list[float] = []
    tk_examples: list[tuple[str, str, list]] = []
    # artist 级兜底统计
    fb_seeds = fb_with_result = 0
    ar_returned = ar_in_lib = 0
    ar_examples: list[tuple[str, str, list]] = []
    no_signal = 0

    with httpx.Client() as client:
        for i, (artist, title) in enumerate(seeds, 1):
            sims = _track_similar(client, key, artist, title, args.limit)
            time.sleep(0.22)
            if sims:
                marked = [(a, n, m, idx.is_track(a, n)) for a, n, m in sims]
                hit = sum(h for *_, h in marked)
                tk_returned += len(sims)
                tk_in_lib += hit
                tk_overlaps.append(hit / len(sims))
                if len(tk_examples) < args.show:
                    tk_examples.append((artist, title, marked))
                print(f"  [{i:>2d}] track  {artist} — {title}: "
                      f"返回 {len(sims)}，库内重叠 {hit} ({hit / len(sims):.0%})")
                continue

            # ---- 兜底：artist.getSimilar ----
            fb_seeds += 1
            arts = _artist_similar(client, key, artist, args.limit)
            time.sleep(0.22)
            if not arts:
                no_signal += 1
                print(f"  [{i:>2d}] none   {artist} — {title}: track+artist 均无结果")
                continue
            fb_with_result += 1
            marked = [(a, m, idx.is_artist(a)) for a, m in arts]
            hit = sum(h for *_, h in marked)
            ar_returned += len(arts)
            ar_in_lib += hit
            if len(ar_examples) < args.show:
                ar_examples.append((artist, title, marked))
            print(f"  [{i:>2d}] artist {artist} — {title}: "
                  f"相似艺人 {len(arts)}，库内 {hit} ({hit / len(arts):.0%})")

    # ---- 汇总 ----
    import statistics
    print("\n" + "=" * 70 + "\n汇总\n" + "=" * 70)
    cov = len(seeds) - no_signal
    print(f"  覆盖: {cov}/{len(seeds)} 种子有 CF 信号  "
          f"(track {len(tk_overlaps)} + artist兜底 {fb_with_result}，全无 {no_signal})")
    if tk_returned:
        print(f"\n  [单曲级] 微平均库内重叠: {tk_in_lib}/{tk_returned} = "
              f"{tk_in_lib / tk_returned:.1%}   "
              f"中位 {statistics.median(tk_overlaps):.1%}")
    if ar_returned:
        print(f"  [艺人级兜底] 相似艺人库内占比: {ar_in_lib}/{ar_returned} = "
              f"{ar_in_lib / ar_returned:.1%}")
    print(f"  基线(随机撞库): ≈ 0%")

    # ---- 例子 ----
    print("\n" + "=" * 70)
    print("单曲级例子（[库内]=召回到你已收藏；[新]=候选外部推荐）")
    print("=" * 70)
    for artist, title, marked in tk_examples:
        print(f"\n● {artist} — {title}")
        for a, n, m, hit in marked[:12]:
            print(f"    {'[库内]' if hit else '[新] '} {m:.2f}  {a} — {n}")

    if ar_examples:
        print("\n" + "=" * 70)
        print("艺人级兜底例子（冷门种子；[库内]=该相似艺人你已在听）")
        print("=" * 70)
        for artist, title, marked in ar_examples:
            print(f"\n● {artist} — {title}（冷门，退艺人级）")
            for a, m, hit in marked[:12]:
                print(f"    {'[库内]' if hit else '[新] '} {m:.2f}  {a}")

    print("\n" + "-" * 70)
    print("读法：覆盖率(有 CF 信号的种子占比) + 单曲级重叠率一起看。")
    print("  重叠率是质量下界（罗马化错配、小众簇只 1 首在库 都会压低它），看例子定性更准。")


if __name__ == "__main__":
    main()

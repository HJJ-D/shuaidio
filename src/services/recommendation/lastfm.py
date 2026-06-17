"""last.fm 协同过滤(CF)客户端 + 结果缓存。

deep_discover 的召回源（详见 docs/external_rec_cf.md §4.2 / §5）。CLAP 音频相似度当
口味闸门被证伪（AUC≈0.5），CF 是验证通过的召回信号（留一法：覆盖 100%、华语库内重叠
18–34%）。本模块提供：

1. 纯 async HTTP 客户端：track_similar / artist_similar / artist_top_tracks。
   —— 无状态、无 DB，便于单测；**并发由调用方控制**（last.fm 官方 ~5 req/s，
      orchestrator 用 Semaphore 限并发）。
2. 归一化 / CJK 匹配辅助（与 scripts/validate_lastfm_cf.py 同源，已验证）。
3. cached_* 包装：读写 lastfm_similar_cache 表。结果稳定 → 缓存让重复触发秒级、省配额；
   **负缓存**：查无结果（[]）也缓存，避免每轮重打冷门歌。

环境变量：LASTFM_API_KEY（https://www.last.fm/api/account/create 免费获取）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

import httpx

from src.db.connection import conn_ctx

log = logging.getLogger(__name__)

LASTFM_ENDPOINT = "http://ws.audioscrobbler.com/2.0/"
HTTP_TIMEOUT = 15.0
CACHE_TTL_DAYS = 30


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class SimilarTrack:
    artist: str
    title: str
    match: float


@dataclass
class SimilarArtist:
    name: str
    match: float


# ---------------------------------------------------------------------------
# 归一化 / CJK 匹配（与 scripts/validate_lastfm_cf.py 同源）
# 假名(U+3040–30FF) / 谚文(U+AC00–D7AF) / CJK 汉字(U+4E00–9FFF)
# ---------------------------------------------------------------------------
_CJK_RE = re.compile(r"[぀-ヿ가-힯一-鿿]")
_KEEP_RE = re.compile(r"[^a-z0-9぀-ヿ가-힯一-鿿]+")


def normalize(s: str) -> str:
    """归一化用于缓存键 / 库内匹配：小写、去括号/feat/the、仅留字母数字+假名/谚文/汉字。"""
    s = (s or "").lower().strip()
    s = re.sub(r"\(.*?\)|\[.*?\]", "", s)
    s = re.sub(r"\b(feat|ft|featuring)\b.*", "", s)
    s = re.sub(r"^the\s+", "", s)
    s = _KEEP_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def has_cjk(s: str) -> bool:
    return bool(_CJK_RE.search(s or ""))


# ---------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------
def get_api_key() -> str:
    key = (os.environ.get("LASTFM_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "未配置 LASTFM_API_KEY。去 https://www.last.fm/api/account/create 拿 key "
            "后写进 .env（LASTFM_API_KEY=...）。"
        )
    return key


# ---------------------------------------------------------------------------
# 纯 HTTP（失败返回 None，与"真·空结果 []"区分 —— None 不缓存，[] 负缓存）
# ---------------------------------------------------------------------------
async def _get(client: httpx.AsyncClient, params: dict) -> Optional[dict]:
    try:
        resp = await client.get(LASTFM_ENDPOINT, params=params, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:  # noqa: BLE001
        log.warning("last.fm 请求失败 method=%s err=%s", params.get("method"), e)
        return None


def _parse_float(v) -> float:  # noqa: ANN001
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


async def track_similar(
    client: httpx.AsyncClient, artist: str, title: str, limit: int = 50
) -> Optional[list[SimilarTrack]]:
    """track.getsimilar。失败返回 None；无相似歌返回 []。"""
    data = await _get(client, {
        "method": "track.getsimilar", "artist": artist, "track": title,
        "api_key": get_api_key(), "format": "json", "limit": limit, "autocorrect": 1,
    })
    if data is None:
        return None
    tracks = (data.get("similartracks") or {}).get("track") or []
    out: list[SimilarTrack] = []
    for t in tracks:
        a = (t.get("artist") or {}).get("name", "")
        n = t.get("name", "")
        if a and n:
            out.append(SimilarTrack(artist=a, title=n, match=_parse_float(t.get("match"))))
    return out


async def artist_similar(
    client: httpx.AsyncClient, artist: str, limit: int = 50
) -> Optional[list[SimilarArtist]]:
    """artist.getsimilar。失败返回 None；无结果返回 []。"""
    data = await _get(client, {
        "method": "artist.getsimilar", "artist": artist,
        "api_key": get_api_key(), "format": "json", "limit": limit, "autocorrect": 1,
    })
    if data is None:
        return None
    arts = (data.get("similarartists") or {}).get("artist") or []
    out: list[SimilarArtist] = []
    for a in arts:
        name = a.get("name", "")
        if name:
            out.append(SimilarArtist(name=name, match=_parse_float(a.get("match"))))
    return out


async def artist_top_tracks(
    client: httpx.AsyncClient, artist: str, limit: int = 10
) -> Optional[list[SimilarTrack]]:
    """artist.gettoptracks。冷门种子退到艺人级时用。match 字段缺 → 用 0。"""
    data = await _get(client, {
        "method": "artist.gettoptracks", "artist": artist,
        "api_key": get_api_key(), "format": "json", "limit": limit, "autocorrect": 1,
    })
    if data is None:
        return None
    tracks = (data.get("toptracks") or {}).get("track") or []
    out: list[SimilarTrack] = []
    for t in tracks:
        a = (t.get("artist") or {}).get("name", "") or artist
        n = t.get("name", "")
        if n:
            out.append(SimilarTrack(artist=a, title=n, match=_parse_float(t.get("match"))))
    return out


# ---------------------------------------------------------------------------
# 缓存（lastfm_similar_cache）。psycopg2 自动把 JSONB 读回 Python list。
# ---------------------------------------------------------------------------
def _cache_get(method: str, q_artist: str, q_title: str) -> Optional[list]:
    """命中且未过期 → 返回 payload(list，可能为空)；未命中/过期 → None。"""
    sql = """
        SELECT payload
        FROM lastfm_similar_cache
        WHERE method = %s AND q_artist = %s AND q_title = %s
          AND fetched_at > NOW() - make_interval(days => %s);
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, (method, q_artist, q_title, CACHE_TTL_DAYS))
        row = cur.fetchone()
    return row[0] if row else None


def _cache_put(method: str, q_artist: str, q_title: str, payload: list) -> None:
    sql = """
        INSERT INTO lastfm_similar_cache (method, q_artist, q_title, payload, fetched_at)
        VALUES (%s, %s, %s, %s::jsonb, NOW())
        ON CONFLICT (method, q_artist, q_title) DO UPDATE SET
            payload = EXCLUDED.payload,
            fetched_at = NOW();
    """
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(sql, (method, q_artist, q_title, json.dumps(payload, ensure_ascii=False)))


# ---------------------------------------------------------------------------
# cached_* 包装（deep_discover 调这些）。失败(None)不缓存；空结果([])负缓存。
# ---------------------------------------------------------------------------
async def cached_track_similar(
    client: httpx.AsyncClient, artist: str, title: str, limit: int = 50
) -> list[SimilarTrack]:
    method = "track.getsimilar"
    qa, qt = normalize(artist), normalize(title)
    cached = await asyncio.to_thread(_cache_get, method, qa, qt)
    if cached is not None:
        return [SimilarTrack(d["artist"], d["title"], d["match"]) for d in cached]

    fresh = await track_similar(client, artist, title, limit)
    if fresh is None:  # 请求失败，不缓存（避免把瞬时错误缓存 30 天）
        return []
    await asyncio.to_thread(
        _cache_put, method, qa, qt,
        [{"artist": t.artist, "title": t.title, "match": t.match} for t in fresh],
    )
    return fresh


async def cached_artist_similar(
    client: httpx.AsyncClient, artist: str, limit: int = 50
) -> list[SimilarArtist]:
    method = "artist.getsimilar"
    qa = normalize(artist)
    cached = await asyncio.to_thread(_cache_get, method, qa, "")
    if cached is not None:
        return [SimilarArtist(d["name"], d["match"]) for d in cached]

    fresh = await artist_similar(client, artist, limit)
    if fresh is None:
        return []
    await asyncio.to_thread(
        _cache_put, method, qa, "",
        [{"name": a.name, "match": a.match} for a in fresh],
    )
    return fresh


async def cached_artist_top_tracks(
    client: httpx.AsyncClient, artist: str, limit: int = 10
) -> list[SimilarTrack]:
    method = "artist.gettoptracks"
    qa = normalize(artist)
    cached = await asyncio.to_thread(_cache_get, method, qa, "")
    if cached is not None:
        return [SimilarTrack(d["artist"], d["title"], d["match"]) for d in cached]

    fresh = await artist_top_tracks(client, artist, limit)
    if fresh is None:
        return []
    await asyncio.to_thread(
        _cache_put, method, qa, "",
        [{"artist": t.artist, "title": t.title, "match": t.match} for t in fresh],
    )
    return fresh

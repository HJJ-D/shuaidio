"""并发解析 LLM 候选 (artist, title) → Spotify track_id。

Step 1 决策 2：并发上限 5-10（这里取 8）。spotipy 是同步的，
所以用 thread pool 包装。每个候选发一次 search query。

命中率经验值 ~70-85%。未命中的会被丢掉（log 一行），
由上层根据剩余数量决定是否触发兜底说明。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from src.services.recommendation.types import LLMCandidate, ResolvedCandidate

log = logging.getLogger(__name__)

DEFAULT_CONCURRENCY = 8


def _build_query(artist: str, title: str) -> str:
    """优先用 field filter 提高命中。"""
    a = (artist or "").strip().replace('"', "")
    t = (title or "").strip().replace('"', "")
    if a and t:
        return f'artist:"{a}" track:"{t}"'
    return f"{a} {t}".strip()


def _search_one_sync(
    sp,
    cand: LLMCandidate,
    required_artist_id: Optional[str] = None,
) -> Optional[ResolvedCandidate]:
    """单次同步 search，命中则返回 ResolvedCandidate，否则 None。"""
    q = _build_query(cand.artist, cand.title)
    try:
        res = sp.search(q=q, type="track", limit=1, market="from_token")
    except Exception as e:  # noqa: BLE001
        log.warning("Spotify search 失败 q=%r err=%s", q, e)
        return None

    items = (res.get("tracks") or {}).get("items") or []
    if not items:
        return None
    t = items[0]
    # artist:"X" 是搜索提示，不是严格过滤器。艺人本人曲目场景必须再次核对 ID，
    # 防止 Spotify 模糊搜索把翻唱、同名歌曲或合作方结果混进来。
    if required_artist_id and required_artist_id not in {
        a.get("id") for a in (t.get("artists") or [])
    }:
        return None
    artists = [a.get("name") for a in (t.get("artists") or []) if a.get("name")]
    return ResolvedCandidate(
        track_id=t.get("id") or "",
        artist=artists[0] if artists else cand.artist,
        title=t.get("name") or cand.title,
        spotify_uri=t.get("uri") or "",
        album=(t.get("album") or {}).get("name"),
        duration_ms=t.get("duration_ms"),
    )


async def resolve_to_track_ids(
    candidates: list[LLMCandidate],
    concurrency: int = DEFAULT_CONCURRENCY,
    required_artist_id: Optional[str] = None,
) -> list[ResolvedCandidate]:
    """并发把 LLM 候选解析成 Spotify track。未命中的直接丢掉。

    内部：用 thread pool 包同步的 spotipy；asyncio.gather + Semaphore 限并发。
    """
    if not candidates:
        return []

    from src.services.spotify.auth import get_spotify_client

    sp = get_spotify_client()
    sem = asyncio.Semaphore(concurrency)
    loop = asyncio.get_event_loop()

    async def _one(c: LLMCandidate) -> Optional[ResolvedCandidate]:
        async with sem:
            return await loop.run_in_executor(
                None, _search_one_sync, sp, c, required_artist_id
            )

    results = await asyncio.gather(*[_one(c) for c in candidates])

    # 去重（同一 track_id 可能被 LLM 推荐两次）+ 丢空
    seen: set[str] = set()
    out: list[ResolvedCandidate] = []
    for r in results:
        if r is None or not r.track_id or r.track_id in seen:
            continue
        seen.add(r.track_id)
        out.append(r)

    log.info(
        "Spotify Search 解析: %d 候选 → %d 命中 (%.0f%%)",
        len(candidates), len(out), 100 * len(out) / max(len(candidates), 1),
    )
    return out

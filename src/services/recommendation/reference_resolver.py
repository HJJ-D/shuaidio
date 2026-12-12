"""把用户的自由文本 reference 解析为 seed。

输入示例：
    "Bon Iver"
    "Bon Iver - Holocene"
    "周杰伦那种"
    "想听类似某首叫 Holocene 的歌"

逻辑：
1. 试 Spotify Search 三种解析（先 track，再 artist，最后 track+artist split）
2. 命中 track → 用该 track 的 CLAP audio embedding（本地有就读本地，否则不阻塞）
3. 命中 artist → 拿该 artist top tracks 第 1 首的 audio embedding
4. 都不命中 → 返回 kind='not_found'，让 DJ 反问用户（Step 1 决策 5）

性能：仅做必要的 Spotify Search 调用，不读 iTunes / 不下预览。
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np

from src.db.connection import conn_ctx
from src.services.recommendation.types import ResolvedSeed

log = logging.getLogger(__name__)

# 形如 "Artist - Title" / "Artist — Title" 的简单切分
_ARTIST_TITLE_SPLIT = re.compile(r"\s+[-—]\s+")

# 确定性 query 清洗兜底（docs/conversation_context.md §2.C / §5.6）：
# 主清洗在 intent_router 出槽位时做，这里是地板保证 —— 万一 LLM 漏了中文修饰，
# 别让 "Green Day的歌曲" 这种污染 Spotify Search 导致知名艺人 not_found。
# 只剥**首尾**的已知口语修饰，保守起见不动中间内容、不剥裸字（如单独的"的"/"歌"）。
_LEAD_FILLERS = (
    "想听点", "想听", "来一点", "来点", "来首", "来几首", "放一首", "放点", "放首",
    "听点", "给我放", "给我来点", "给我来首", "给我推", "帮我放", "帮我来点",
    "推荐点", "推荐", "放", "听",
)
_TRAIL_FILLERS = ("的歌曲", "的曲子", "的音乐", "的歌", "这首", "那首")


def clean_music_query(text: str) -> str:
    """剥掉首尾的中文口语修饰，返回干净的可检索文本。

    保守实现：循环剥已知前/后缀各最多几轮，剥到不再变化为止；剥空则回退原文
    （避免把 "听" 这种本身就是歌名的极端情况整个吃掉）。
    """
    s = (text or "").strip()
    if not s:
        return s
    changed = True
    while changed:
        changed = False
        for lead in _LEAD_FILLERS:
            if s.startswith(lead) and len(s) > len(lead):
                s = s[len(lead):].strip()
                changed = True
                break
        for trail in _TRAIL_FILLERS:
            if s.endswith(trail) and len(s) > len(trail):
                s = s[: -len(trail)].strip()
                changed = True
                break
    return s or (text or "").strip()


def _normalize(text: str) -> str:
    return clean_music_query(text)


def _lookup_embedding(track_id: str) -> Optional[np.ndarray]:
    """从 track_embeddings 表读 audio embedding（pgvector → numpy）。"""
    try:
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT embedding FROM track_embeddings WHERE track_id = %s;",
                (track_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        emb = row[0]
        # pgvector 返回 numpy 或 list；统一成 float32 numpy
        return np.asarray(emb, dtype=np.float32)
    except Exception:
        log.exception("读取 embedding 失败 track_id=%s", track_id)
        return None


def _try_track_search(sp, query: str) -> Optional[dict]:
    """track-only Search，返回首条命中。"""
    try:
        res = sp.search(q=query, type="track", limit=1, market="from_token")
        items = (res.get("tracks") or {}).get("items") or []
        return items[0] if items else None
    except Exception as e:  # noqa: BLE001
        log.warning("Spotify track search 失败 q=%r err=%s", query, e)
        return None


def _try_artist_search(sp, query: str) -> Optional[dict]:
    """artist-only Search，返回首条命中。"""
    try:
        res = sp.search(q=query, type="artist", limit=1, market="from_token")
        items = (res.get("artists") or {}).get("items") or []
        return items[0] if items else None
    except Exception as e:  # noqa: BLE001
        log.warning("Spotify artist search 失败 q=%r err=%s", query, e)
        return None


# Search 命中数低于此阈值就触发 Albums 兜底（#2）
_THIN_RESULT_THRESHOLD = 3
# Spotify 2024.11 把 search 的 limit 上限砍到 10（实测 >10 报 400 Invalid limit）
_SEARCH_LIMIT_CAP = 10


def get_artist_tracks(
    sp,
    artist_name: str,
    limit: int = 10,
    artist_id: Optional[str] = None,
) -> list[dict]:
    """拿某艺人的代表曲，返回 Spotify track dict 列表（按 popularity 降序）。

    **为什么不用 `artist_top_tracks`**：GET /artists/{id}/top-tracks 在 Spotify
    2026.2 changelog 里被 [REMOVED]（彻底删除、官方无替代），recommendations 也 404。
    见用户记忆 spotify_api_constraints。

    策略（#1 为主 + #2 兜底，docs/conversation_context.md 讨论确认）：
      #1 Search：`search q='artist:"X"' type=track`，按 popularity 近似 top tracks。
         1 次调用，最省。Spotify 2024.11 起 search limit≤10。
      #2 Albums 兜底：当 #1 命中 < _THIN_RESULT_THRESHOLD 时，artist_albums →
         album_tracks 收集曲目 → /tracks 批量补 popularity → 排序补全。调用更多但更全。
      最终合并去重（#1 优先，#2 补缺）。

    Args:
        artist_name: 艺人名（已清洗）。
        limit: 返回上限。
        artist_id: 已知的 Spotify artist id（list_by_artist / resolve_reference 通常已有）；
            没有且需要 #2 兜底时会现查一次。
    """
    name = (artist_name or "").strip()
    if not name:
        return []

    tracks = _search_artist_tracks(sp, name)  # #1
    if artist_id:
        tracks = [
            track
            for track in tracks
            if artist_id
            in {artist.get("id") for artist in (track.get("artists") or [])}
        ]
    if len(tracks) >= _THIN_RESULT_THRESHOLD:
        return tracks[:limit]

    # #1 太少 → #2 Albums 兜底补全
    aid = artist_id or _lookup_artist_id(sp, name)
    if aid:
        fallback = _artist_tracks_via_albums(sp, aid, limit)
        if artist_id:
            fallback = [
                track
                for track in fallback
                if artist_id
                in {artist.get("id") for artist in (track.get("artists") or [])}
            ]
        if fallback:
            seen = {t.get("id") for t in tracks}
            tracks = tracks + [t for t in fallback if t.get("id") not in seen]
    return tracks[:limit]


def _search_artist_tracks(sp, name: str) -> list[dict]:
    """#1：search `artist:"name"` type=track，过滤主艺人后按 popularity 降序。"""
    try:
        res = sp.search(
            q=f'artist:"{name}"', type="track", limit=_SEARCH_LIMIT_CAP, market="from_token"
        )
    except Exception as e:  # noqa: BLE001
        log.warning("artist 曲目 search 失败 artist=%r err=%s", name, e)
        return []
    items = (res.get("tracks") or {}).get("items") or []
    name_l = name.lower()
    matched = [
        t for t in items
        if any(name_l in (a.get("name") or "").lower() for a in (t.get("artists") or []))
    ]
    items = matched or items  # 过滤后为空就退回原始结果
    items.sort(key=lambda t: t.get("popularity") or 0, reverse=True)
    return items


def _lookup_artist_id(sp, name: str) -> Optional[str]:
    """artist search 取首条命中的 id（#2 兜底需要 artist_id 而调用方没给时用）。"""
    artist = _try_artist_search(sp, name)
    return artist.get("id") if artist else None


def _artist_tracks_via_albums(sp, artist_id: str, limit: int) -> list[dict]:
    """#2：artist_albums → album_tracks 收集曲目 → /tracks 批量补 popularity → 排序。

    album_tracks 返回的是简化 track（**不含 popularity**），所以要再用 /tracks 批量
    取完整对象才能按热度排序。只在 #1 结果过少时调用，多花的 API 调用可接受。
    """
    try:
        albums = sp.artist_albums(artist_id, album_type="album,single", limit=_SEARCH_LIMIT_CAP)
    except Exception as e:  # noqa: BLE001
        log.warning("artist_albums 失败 artist_id=%s err=%s", artist_id, e)
        return []

    track_ids: list[str] = []
    seen: set[str] = set()
    for al in (albums.get("items") or [])[:_SEARCH_LIMIT_CAP]:
        alid = al.get("id")
        if not alid:
            continue
        try:
            at = sp.album_tracks(alid, limit=_SEARCH_LIMIT_CAP)
        except Exception:  # noqa: BLE001
            continue
        for t in (at.get("items") or []):
            tid = t.get("id")
            if tid and tid not in seen:
                seen.add(tid)
                track_ids.append(tid)
        if len(track_ids) >= 50:
            break

    if not track_ids:
        return []

    full: list[dict] = []
    for i in range(0, len(track_ids), 50):  # /tracks 一次最多 50 个 id
        try:
            res = sp.tracks(track_ids[i:i + 50])
        except Exception:  # noqa: BLE001
            continue
        full.extend(t for t in (res.get("tracks") or []) if t)

    full.sort(key=lambda t: t.get("popularity") or 0, reverse=True)
    return full[:limit]


def _artist_top_track(sp, artist_name: str, artist_id: Optional[str] = None) -> Optional[dict]:
    """拿艺术家代表曲第 1 首（走 get_artist_tracks 的 #1+#2 替代逻辑）。"""
    tracks = get_artist_tracks(sp, artist_name, limit=1, artist_id=artist_id)
    return tracks[0] if tracks else None


def _track_to_repr(track: dict) -> dict:
    """把 Spotify track 对象简化成 representative_tracks 用的 dict。"""
    artists = [a.get("name") for a in (track.get("artists") or []) if a.get("name")]
    return {
        "artist": artists[0] if artists else "?",
        "title": track.get("name") or "",
        "track_id": track.get("id") or "",
    }


def resolve_reference(reference: str) -> ResolvedSeed:
    """主入口 — 把 reference 文本解析成 ResolvedSeed。

    所有 Spotify Search 失败时返回 kind='not_found' 的 seed（不抛异常）。
    """
    raw = _normalize(reference)
    if not raw:
        return ResolvedSeed(
            kind="not_found",
            text_hint="(empty reference)",
            raw_reference=raw,
        )

    # 延迟 import：避免在没装 spotipy 的测试场景报错
    from src.services.spotify.auth import get_spotify_client

    try:
        sp = get_spotify_client()
    except Exception as e:  # noqa: BLE001
        log.error("无法构造 Spotify client: %s", e)
        return ResolvedSeed(
            kind="not_found",
            text_hint=raw,
            raw_reference=raw,
        )

    # ---- 解析尝试 1: 如果含 "A - B" 形式，按 (artist, track) 双关键字查 ----
    parts = _ARTIST_TITLE_SPLIT.split(raw, maxsplit=1)
    if len(parts) == 2:
        artist_q, title_q = parts[0].strip(), parts[1].strip()
        combo_q = f'artist:"{artist_q}" track:"{title_q}"'
        track = _try_track_search(sp, combo_q)
        if track:
            return _build_track_seed(track, raw)

    # ---- 解析尝试 2: 整串当 track 查 ----
    track = _try_track_search(sp, raw)
    if track:
        return _build_track_seed(track, raw)

    # ---- 解析尝试 3: 整串当 artist 查 ----
    artist = _try_artist_search(sp, raw)
    if artist:
        return _build_artist_seed(sp, artist, raw)

    # 全部失败 — 返回 not_found，让 DJ 反问用户（Step 1 决策 5）
    log.info("reference 解析失败：%r", raw)
    return ResolvedSeed(
        kind="not_found",
        text_hint=raw,
        raw_reference=raw,
    )


def _build_track_seed(track: dict, raw: str) -> ResolvedSeed:
    tid = track.get("id")
    embedding = _lookup_embedding(tid) if tid else None
    artists = [a.get("name") for a in (track.get("artists") or []) if a.get("name")]
    artist_str = ", ".join(artists) if artists else "?"
    title = track.get("name") or "?"
    hint = f'参考歌曲: "{title}" by {artist_str}'
    return ResolvedSeed(
        kind="track",
        text_hint=hint,
        embedding=embedding,
        representative_tracks=[_track_to_repr(track)],
        raw_reference=raw,
    )


def _build_artist_seed(sp, artist: dict, raw: str) -> ResolvedSeed:
    """命中 artist 时拿 top track 第 1 首的 embedding 当 seed。"""
    artist_name = artist.get("name") or "?"
    artist_id = artist.get("id")

    embedding: Optional[np.ndarray] = None
    rep_tracks: list[dict] = []

    if artist_id:
        # 用 artist_name + id 走 #1+#2 替代逻辑（artist_top_tracks 已被删除，见上）
        top = _artist_top_track(sp, artist_name, artist_id)
        if top:
            tid = top.get("id")
            if tid:
                embedding = _lookup_embedding(tid)
            rep_tracks.append(_track_to_repr(top))

    hint = f"参考艺术家: {artist_name}"
    if rep_tracks:
        hint += f"（代表作: {rep_tracks[0]['title']}）"

    return ResolvedSeed(
        kind="artist",
        text_hint=hint,
        embedding=embedding,
        representative_tracks=rep_tracks,
        raw_reference=raw,
    )

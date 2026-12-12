"""Spotify Liked Songs 收藏管理端点（Phase 5）。

POST /api/library/like      把一首歌加入用户的 Spotify Liked Songs + 同步本地
POST /api/library/unlike    从 Liked Songs 移除（!= dislike，仅本地写 unlike 流水）
GET  /api/library/is-liked  批量查询某些 track_id 是否已 liked（5min 内存缓存）
                            并顺带把"Spotify 已收藏但本地表缺失"的歌回填进 tracks

# 与 dislike_recommendation 的区别（重要）
- like / unlike：动 **Spotify 端**的 Liked Songs（用户的 long-term 收藏）
- dislike_recommendation：仅本地标 excluded=TRUE，不动 Spotify

# 本地 tracks 表的同步规则（only 在 like 时）
1. excluded=TRUE → 改 FALSE / 清 excluded_at
   （用户重新 like 了，状态不能继续是 excluded）
2. source='llm_recommended_shown' → 'llm_recommended_accepted' + 设 added_at
   （recommend_like 推的新歌被用户接受了，正式纳入曲库）

unlike **不**动 excluded —— "我不再收藏"和"我讨厌"不是一回事。

# 真相源
Spotify Liked Songs 是真相源；本地只缓存。is-liked 查询走 Spotify
`GET /me/library/contains`（保证多设备一致），是为了捕获用户
在手机 / 桌面 Spotify app 里手动 like / unlike 的歌。

# 端点迁移（2026-02）
旧的 `/me/tracks[/contains]` 端点已废弃，对 Development mode 应用返回 403。
读写收藏统一改走 `src/services/spotify/library.py` 封装的 `/me/library` 新端点。
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.agent.playback_state import meta_at_play_start
from src.db.connection import conn_ctx
from src.services.memory.file_memory import mark_memory_dirty
from src.services.recommendation.itunes_enrich import run_embedding_blocking

log = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# In-memory is-liked cache（process-level，5 分钟 TTL）
# ---------------------------------------------------------------------------
# Spotify rate limit 充裕（个人用户 ~180 req / 30s），但同一首歌切歌 + UI 反复
# 渲染会重复调。简单 dict + 时间戳够用，重启失效也无所谓。
_LIKE_CACHE_TTL_SEC = 300
_like_cache: dict[str, tuple[bool, float]] = {}


def _cache_get(track_id: str) -> Optional[bool]:
    item = _like_cache.get(track_id)
    if item is None:
        return None
    val, expires_at = item
    if time.time() >= expires_at:
        _like_cache.pop(track_id, None)
        return None
    return val


def _cache_set(track_id: str, liked: bool) -> None:
    _like_cache[track_id] = (liked, time.time() + _LIKE_CACHE_TTL_SEC)


# ---------------------------------------------------------------------------
# Request / Response schema
# ---------------------------------------------------------------------------
class TrackIdBody(BaseModel):
    track_id: str = Field(min_length=1, max_length=64)
    play_instance_id: str | None = Field(default=None, min_length=1, max_length=64)
    play_started_at: datetime | None = None


def _record_feedback(cur, track_id: str, action: str, body: TrackIdBody) -> None:
    meta = (
        meta_at_play_start(track_id, body.play_started_at)
        if body.play_instance_id and body.play_started_at else None
    )
    cur.execute(
        """
        INSERT INTO user_events (track_id, action, context, context_id, play_instance_id)
        VALUES (%s, %s, '{}'::jsonb,
            (SELECT id FROM chat_messages WHERE id = %s AND role = 'user'), %s)
        """,
        (track_id, action, meta.context_id if meta else None, body.play_instance_id),
    )


class LikeResponse(BaseModel):
    ok: bool
    track_id: str
    liked: bool   # 操作后状态：like → True / unlike → False


class IsLikedResponse(BaseModel):
    liked: dict[str, bool]   # { track_id: bool }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _spotify_err(e: Exception) -> str:
    """把 SpotifyException 的 http_status + message 摊进 detail，便于排障。

    历史教训：旧端点 403 时只报 'SpotifyException' 没有状态码，把 API 迁移问题
    误判成 scope/token bug，debug 了很久。
    """
    status_code = getattr(e, "http_status", None)
    msg = getattr(e, "msg", None) or str(e)
    label = f"{type(e).__name__}({status_code})" if status_code else type(e).__name__
    return f"{label}: {msg}"


def _spotify_contains(track_ids: list[str]) -> dict[str, bool]:
    """批量查 Spotify contains（新 /me/library/contains 端点，内部按 40 个分批）。"""
    from src.services.spotify.auth import get_spotify_client
    from src.services.spotify.library import saved_tracks_contains

    if not track_ids:
        return {}
    sp = get_spotify_client()
    try:
        arr = saved_tracks_contains(sp, track_ids)
    except Exception as e:  # noqa: BLE001
        log.exception("Spotify contains 失败")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Spotify contains 失败: {_spotify_err(e)}",
        ) from e
    return {tid: bool(liked) for tid, liked in zip(track_ids, arr)}


def _track_exists(track_id: str) -> bool:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT 1 FROM tracks WHERE track_id = %s;", (track_id,))
        return cur.fetchone() is not None


def _existing_track_ids(track_ids: list[str]) -> set[str]:
    """批量查哪些 track_id 已在本地 tracks 表（走 PK，便宜）。"""
    if not track_ids:
        return set()
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT track_id FROM tracks WHERE track_id = ANY(%s);", (track_ids,))
        return {row[0] for row in cur.fetchall()}


# 把 Spotify Liked 的歌落本地表统一走这条 SQL：source='spotify_liked'、in_liked_songs=TRUE。
# 此时只落元数据；CLAP embedding 由调用方挂 BackgroundTasks(run_embedding_blocking) 后台补。
_INSERT_LIKED_SQL = """
    INSERT INTO tracks (
        track_id, name, artists, artist_ids, album, album_id,
        duration_ms, popularity, uri, external_url, is_local,
        source, added_at, in_liked_songs
    ) VALUES (
        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
        'spotify_liked', NOW(), TRUE
    )
    ON CONFLICT (track_id) DO NOTHING;
"""


def _spotify_track_to_row(t: dict) -> Optional[tuple]:
    """Spotify track dict → _INSERT_LIKED_SQL 的参数行；无效 track 返回 None。"""
    tid = t.get("id")
    if not tid:
        return None
    artists = [a["name"] for a in t.get("artists", []) if a.get("name")]
    artist_ids = [a["id"] for a in t.get("artists", []) if a.get("id")]
    album = t.get("album") or {}
    return (
        tid,
        t.get("name") or "(unknown)",
        artists or ["?"],
        artist_ids or None,
        album.get("name"),
        album.get("id"),
        t.get("duration_ms"),
        t.get("popularity"),
        t.get("uri"),
        (t.get("external_urls") or {}).get("spotify"),
        bool(t.get("is_local", False)),
    )


def _ensure_track_local(sp, track_id: str) -> bool:
    """保证 track 在本地 tracks 表里（user_events FK 约束需要）。

    用户可以 like 一首还没进过本地库的歌（如外部设备 / SDK 正在播的歌）。
    这种情况从 Spotify 抓 metadata 落库（source='spotify_liked'，因为 like 后它
    就是 Liked Song），再继续 like 流程。CLAP embedding 留待后续 import 补。

    Returns: True = 已在库 / 已成功落库；False = Spotify 也查无此 track（非法 id）。
    """
    if _track_exists(track_id):
        return True
    try:
        t = sp.track(track_id)
    except Exception:  # noqa: BLE001
        log.exception("like: 拉取 Spotify track 失败 (track_id=%s)", track_id)
        return False
    row = _spotify_track_to_row(t or {})
    if row is None:
        return False
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(_INSERT_LIKED_SQL, row)
    return True


def _backfill_liked_tracks(sp, track_ids: list[str]) -> list[str]:
    """把"已在 Spotify 收藏但本地 tracks 表缺失"的歌补进本地表。

    解决的 bug：is-liked 用 Spotify contains 作真相源，一首在手机/桌面 Spotify 里
    收藏过、但从没走过 MoodDJ like 流程的歌，UI 上会显示红心 —— 用户因此不会再点
    收藏，于是它永远进不了本地表，检索 / 画像 / play_history 全都摸不到它。
    这里在 is-liked 查询时顺带回填（source='spotify_liked'）。

    幂等：先批量查本地已存在的，只对缺失项打 Spotify GET /tracks（每批 50）。
    返回实际新插入的 track_id 列表（调用方据此后台补 embedding）。
    """
    if not track_ids:
        return []
    existing = _existing_track_ids(track_ids)
    missing = [t for t in track_ids if t not in existing]
    if not missing:
        return []

    rows: list[tuple] = []
    for i in range(0, len(missing), 50):  # GET /tracks 单批上限 50
        chunk = missing[i : i + 50]
        try:
            resp = sp.tracks(chunk)
        except Exception:  # noqa: BLE001
            log.exception("backfill: 批量拉取 Spotify tracks 失败 (n=%d)", len(chunk))
            continue
        for t in (resp or {}).get("tracks", []):
            row = _spotify_track_to_row(t or {})
            if row is not None:
                rows.append(row)

    if not rows:
        return []
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.executemany(_INSERT_LIKED_SQL, rows)
    return [r[0] for r in rows]  # row[0] = track_id


# ---------------------------------------------------------------------------
# POST /api/library/like
# ---------------------------------------------------------------------------
@router.post("/library/like", response_model=LikeResponse)
def like_track(body: TrackIdBody, background_tasks: BackgroundTasks) -> LikeResponse:
    """加入 Spotify Liked Songs + 同步本地 tracks + 写 user_events。

    track_id 不在本地 tracks 表时（如外部正在播的新歌）会先从 Spotify 抓 metadata
    落库，再 like —— 用户可以 like 任何歌，不限于已导入曲库。
    Spotify 成功但本地同步失败时返回 ok=True 并 log 错误（Spotify 是真相源）。

    收藏后挂后台任务补 CLAP embedding（iTunes→下载→encode），不阻塞响应；幂等。
    """
    from src.services.spotify.auth import get_spotify_client
    from src.services.spotify.library import saved_tracks_add

    track_id = body.track_id.strip()
    sp = get_spotify_client()

    if not _ensure_track_local(sp, track_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"track_id {track_id!r} 在 Spotify 查无此曲",
        )

    # ---- 1) Spotify PUT /me/library（新统一端点）----
    try:
        saved_tracks_add(sp, [track_id])
    except Exception as e:  # noqa: BLE001
        log.exception("Spotify saved_tracks_add 失败")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Spotify like 失败: {_spotify_err(e)}",
        ) from e

    # ---- 2 + 3) 本地 tracks 同步 + user_events 流水 ----
    try:
        with conn_ctx() as conn, conn.cursor() as cur:
            # excluded=TRUE → 撤销屏蔽（用户重新 like 了它）
            cur.execute(
                """
                UPDATE tracks
                   SET excluded    = FALSE,
                       excluded_at = NULL
                 WHERE track_id = %s AND excluded = TRUE;
                """,
                (track_id,),
            )
            # llm_recommended_shown → llm_recommended_accepted（推荐被用户接受）
            cur.execute(
                """
                UPDATE tracks
                   SET source   = 'llm_recommended_accepted',
                       added_at = COALESCE(added_at, NOW())
                 WHERE track_id = %s AND source = 'llm_recommended_shown';
                """,
                (track_id,),
            )
            _record_feedback(cur, track_id, "like", body)
        if body.play_instance_id:
            mark_memory_dirty()
    except Exception:  # noqa: BLE001
        # Spotify 那边已 like，本地同步失败仅 log 不阻塞主流程
        log.exception("library/like 本地同步失败 (track_id=%s)", track_id)

    # 后台补 embedding（响应后执行；已有 embedding 会被幂等跳过）
    background_tasks.add_task(run_embedding_blocking, [track_id])

    _cache_set(track_id, True)
    return LikeResponse(ok=True, track_id=track_id, liked=True)


# ---------------------------------------------------------------------------
# POST /api/library/unlike
# ---------------------------------------------------------------------------
@router.post("/library/unlike", response_model=LikeResponse)
def unlike_track(body: TrackIdBody) -> LikeResponse:
    """从 Spotify Liked Songs 移除 + 写 user_events action='unlike'。

    **不**动 excluded —— unlike 表示"不想继续收藏"，不等于"讨厌"。
    要触发"再也别推这首"的语义请用 dislike_recommendation 工具。
    """
    from src.services.spotify.auth import get_spotify_client
    from src.services.spotify.library import saved_tracks_remove

    track_id = body.track_id.strip()

    if not _track_exists(track_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"track_id {track_id!r} 不在 tracks 表",
        )

    try:
        sp = get_spotify_client()
        saved_tracks_remove(sp, [track_id])
    except Exception as e:  # noqa: BLE001
        log.exception("Spotify saved_tracks_delete 失败")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Spotify unlike 失败: {_spotify_err(e)}",
        ) from e

    try:
        with conn_ctx() as conn, conn.cursor() as cur:
            _record_feedback(cur, track_id, "unlike", body)
        if body.play_instance_id:
            mark_memory_dirty()
    except Exception:  # noqa: BLE001
        log.exception("library/unlike 写 user_events 失败 (track_id=%s)", track_id)

    _cache_set(track_id, False)
    return LikeResponse(ok=True, track_id=track_id, liked=False)


# ---------------------------------------------------------------------------
# GET /api/library/is-liked
# ---------------------------------------------------------------------------
@router.get("/library/is-liked", response_model=IsLikedResponse)
def is_liked(
    background_tasks: BackgroundTasks,
    track_ids: str = Query(..., description="逗号分隔的 track_id 列表，最多 50 个一批"),
) -> IsLikedResponse:
    """批量查询是否已在 Spotify Liked Songs。

    优先走 5 分钟缓存；缺的批量调 Spotify contains 补齐。
    前端可一次传 Queue 全部候选 + 当前 Player track。
    """
    ids = [t.strip() for t in track_ids.split(",") if t.strip()]
    if not ids:
        return IsLikedResponse(liked={})
    if len(ids) > 200:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="一次最多查 200 个 track_id",
        )

    result: dict[str, bool] = {}
    misses: list[str] = []
    for tid in ids:
        cached = _cache_get(tid)
        if cached is None:
            misses.append(tid)
        else:
            result[tid] = cached

    if misses:
        fetched = _spotify_contains(misses)
        for tid in misses:
            liked = fetched.get(tid, False)
            _cache_set(tid, liked)
            result[tid] = liked

    # 回填：Spotify 说已收藏、但本地 tracks 表缺失的歌补进来（见 _backfill_liked_tracks）。
    # 对全部 liked=True 的 id 都跑（含缓存命中的），_existing_track_ids 已过滤掉本地已有的，
    # 所以仅当真有缺失时才会打 Spotify。同步失败不影响 is-liked 主结果。
    liked_ids = [tid for tid, liked in result.items() if liked]
    if liked_ids:
        try:
            from src.services.spotify.auth import get_spotify_client

            inserted = _backfill_liked_tracks(get_spotify_client(), liked_ids)
            if inserted:
                log.info("is-liked 回填 %d 首已收藏但本地缺失的歌", len(inserted))
                # 后台给新回填的歌补 embedding（响应后执行）
                background_tasks.add_task(run_embedding_blocking, inserted)
        except Exception:  # noqa: BLE001
            log.exception("is-liked 回填本地 tracks 失败")

    return IsLikedResponse(liked=result)

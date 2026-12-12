"""用户事件采集端点（Phase 4.2c Step 4a + Phase 6.4 Round 2）。

POST /api/events/play
    前端聚合好一段播放 session 后调用，写入 play_history 表。
    与 LangGraph agent 解耦 — 这条路径不经过 planner / executor，
    纯数据收集。

Schema 见 src/db/schema.sql 的 play_history 段，设计见 docs/recommend_workflow.md §3。

# SDK 是唯一 writer。带播放实例 ID 的请求按开始时间匹配推荐批次。
- 这个端点现在是 play_history 的**唯一**写入路径（agent tools / playback 路由不再
  调 _finalize_current_play）
- 老客户端缺少播放实例 ID 时，仍由 `playback_state.resolve_meta_for_track()` 归因：
    1. 先从 pending（agent / playback 触发新歌时暂存的上一首 meta）取
    2. 否则匹配当前 _now_playing_meta
    3. 都不匹配 → source=NULL（自然结束 + 用户未让 agent 触发的场景，归因丢失，可接受）
- 详见 docs/recommend_workflow.md §3.5

注意：
- track_id 必须已存在于 tracks 表（FK 约束）。正常播放路径下 Liked Songs 和
  recommend_like 候选都会先入 tracks，所以这是合理约束。
- started_at 由**前端给**（用户实际开始播放的时间），后端只填 created_at。
- 同一播放实例的重复上报复用同一行。不同实例各自保留。
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from src.agent.playback_state import meta_at_play_start, resolve_meta_for_track
from src.db.connection import conn_ctx
from src.services.memory.file_memory import mark_memory_dirty

log = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response schema
# ---------------------------------------------------------------------------
PlaySource = Literal["recommendation", "liked_songs", "on_demand", "queue", "unknown"]


class PlayEvent(BaseModel):
    """前端发来的一段播放会话。

    source / vibe_query 留空时，后端会回退到 playback_state 的 pending/now meta
    解析（Phase 6.4 Round 2 起，详见 docs §3.5）。
    """

    track_id: str = Field(min_length=1, max_length=64)
    started_at: datetime                                # 前端给的 ISO8601（带时区）
    played_ms: int = Field(ge=0, description="实际听了多少毫秒")
    duration_ms: Optional[int] = Field(default=None, gt=0)
    # source / vibe_query 现在都 Optional。前端不知道时留空，后端从 _now_playing_meta 推断。
    source: Optional[PlaySource] = None
    vibe_query: Optional[str] = Field(default=None, max_length=500)
    play_instance_id: str | None = Field(default=None, min_length=1, max_length=64)
    end_reason: Literal["skip", "ended", "track_changed", "closed"] | None = None

    @field_validator("played_ms")
    @classmethod
    def _cap_played_ms(cls, v: int) -> int:
        # 防御性：拖动进度条可能让 played_ms 异常大（虽然前端应该聚合好）
        # 8 小时是合理上限；超过就 reject 让前端 fix bug
        if v > 8 * 3600 * 1000:
            raise ValueError("played_ms 超过 8 小时，前端聚合可能有 bug")
        return v


class PlayEventResponse(BaseModel):
    id: int
    completion_ratio: Optional[float]
    resolved_source: Optional[str]      # 实际写入的 source（debug 用）
    resolved_vibe_query: Optional[str]  # 实际写入的 vibe_query（debug 用）


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------
@router.post(
    "/events/play",
    response_model=PlayEventResponse,
    status_code=status.HTTP_201_CREATED,
)
def post_play_event(event: PlayEvent) -> PlayEventResponse:
    """记录一段播放 session。

    返回新建行的 id 和算好的 completion_ratio（generated column）。
    如果 request 没给 source/vibe_query，会从 playback_state meta 回退解析。
    """
    # ---- 归因：source / vibe_query 没给的话从 backend meta 回退（Round 2） ----
    source = event.source
    vibe_query = event.vibe_query
    meta = (
        meta_at_play_start(event.track_id, event.started_at) if event.play_instance_id
        else resolve_meta_for_track(event.track_id)
    )
    if meta is not None:
        source = source or meta.source
        vibe_query = vibe_query if vibe_query is not None else meta.vibe_query
    context_id = meta.context_id if meta else None

    try:
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO play_history (
                    track_id, started_at, played_ms, duration_ms, source, vibe_query,
                    context_id, play_instance_id, end_reason
                ) VALUES (%s, %s, %s, %s, %s, %s,
                    (SELECT id FROM chat_messages WHERE id = %s AND role = 'user'), %s, %s)
                ON CONFLICT (play_instance_id) DO UPDATE
                SET context_id = COALESCE(play_history.context_id, EXCLUDED.context_id)
                RETURNING id, completion_ratio;
                """,
                (
                    event.track_id,
                    event.started_at,
                    event.played_ms,
                    event.duration_ms,
                    source,
                    vibe_query,
                    context_id,
                    event.play_instance_id,
                    event.end_reason,
                ),
            )
            row = cur.fetchone()
    except Exception as e:  # noqa: BLE001
        # FK 违反时 psycopg2 抛 ForeignKeyViolation，最常见的失败
        msg = str(e)
        if "play_history_track_id_fkey" in msg or "violates foreign key" in msg:
            log.warning("play_history FK violation: track_id=%s 不在 tracks 表", event.track_id)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"track_id {event.track_id!r} 不在 tracks 表 — 请先入库",
            ) from e
        log.exception("play_history insert 失败")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"insert failed: {type(e).__name__}",
        ) from e

    if context_id:
        mark_memory_dirty()
    return PlayEventResponse(
        id=row[0],
        completion_ratio=row[1],
        resolved_source=source,
        resolved_vibe_query=vibe_query,
    )

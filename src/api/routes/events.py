"""用户事件采集端点（Phase 4.2c Step 4a + Phase 6.4 Round 2）。

POST /api/events/play
    前端聚合好一段播放 session 后调用，写入 play_history 表。
    与 LangGraph agent 解耦 — 这条路径不经过 planner / executor，
    纯数据收集。

Schema 见 src/db/schema.sql 的 play_history 段，设计见 docs/recommend_workflow.md §3。

# Phase 6.4 Round 2 变化：SDK 是唯一 writer + source/vibe 归因
- 这个端点现在是 play_history 的**唯一**写入路径（agent tools / playback 路由不再
  调 _finalize_current_play）
- source / vibe_query 如果请求 body 没给，会回退到 `playback_state.resolve_meta_for_track()`:
    1. 先从 pending（agent / playback 触发新歌时暂存的上一首 meta）取
    2. 否则匹配当前 _now_playing_meta
    3. 都不匹配 → source=NULL（自然结束 + 用户未让 agent 触发的场景，归因丢失，可接受）
- 详见 docs/recommend_workflow.md §3.5

注意：
- track_id 必须已存在于 tracks 表（FK 约束）。正常播放路径下 Liked Songs 和
  recommend_like 候选都会先入 tracks，所以这是合理约束。
- started_at 由**前端给**（用户实际开始播放的时间），后端只填 created_at。
- 不做服务端去重 — 同一首循环播放就该多条记录（这是偏好信号）。
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from src.agent.playback_state import resolve_meta_for_track
from src.db.connection import conn_ctx

log = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response schema
# ---------------------------------------------------------------------------
PlaySource = Literal["recommendation", "liked_songs", "queue", "unknown"]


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
    if source is None or vibe_query is None:
        meta = resolve_meta_for_track(event.track_id)
        if meta is not None:
            if source is None:
                source = meta.source
            if vibe_query is None:
                vibe_query = meta.vibe_query
    # 仍可能是 None — 自然结束 + 没经过 agent / UI 触发的场景，source/vibe 留 NULL

    try:
        with conn_ctx() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO play_history (
                    track_id, started_at, played_ms, duration_ms, source, vibe_query
                ) VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id, completion_ratio;
                """,
                (
                    event.track_id,
                    event.started_at,
                    event.played_ms,
                    event.duration_ms,
                    source,
                    vibe_query,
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

    return PlayEventResponse(
        id=row[0],
        completion_ratio=row[1],
        resolved_source=source,
        resolved_vibe_query=vibe_query,
    )

"""前端 UI 直接触发的播放控制端点。

`POST /api/playback/play` 让前端 Queue 点击事件直接驱动播放，避免每次点歌
都得跟 DJ 说话。

# Phase 6.4 Round 2 变化
SDK 是 play_history 的唯一 writer，本端点**不再** finalize 上一首。仅:
    start_play(track_id)
    set_now_playing(...)      # 暂存 source / vibe_query，SDK push 来时归因

source / vibe_query 由前端传，因为前端知道用户从哪个 list 点了哪首歌。
详见 docs/recommend_workflow.md §3.5。
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from src.agent.candidates import parse_candidates
from src.agent.playback_state import NowPlayingMeta, set_now_playing
from src.agent.tools import pick_random_from_library, recommend_for_me
from src.api.perception import enrich_candidates_with_perception
from src.services.spotify.playback import (
    pause_playback as sp_pause_playback,
)
from src.services.spotify.playback import (
    skip_to_next as sp_skip_to_next,
)
from src.services.spotify.playback import (
    start_play,
)
from src.services.spotify.playback import (
    start_play_many as sp_start_play_many,
)

log = logging.getLogger(__name__)
router = APIRouter()


PlaySource = Literal[
    "recommendation", "liked_songs", "on_demand", "queue", "unknown"
]


def _raise_for_play_error(err: str) -> None:
    """把 start_play* 返回的 error_msg 映射成统一的 HTTPException。"""
    if err == "no_active_device":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "没有 active 的 Spotify 设备。请点 Play on this device，"
                "或在 Spotify 客户端开始播放。"
            ),
        )
    if err == "premium_required_or_restricted":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Spotify 播放需要 Premium 账号",
        )
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=f"Spotify 播放失败：{err}",
    )


class PlayTrackRequest(BaseModel):
    track_id: str = Field(min_length=1, max_length=64)
    source: PlaySource = "queue"
    vibe_query: Optional[str] = Field(default=None, max_length=500)
    context_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    device_id: str | None = Field(default=None, min_length=1, max_length=128)


class PlayTrackResponse(BaseModel):
    ok: bool
    track_id: str


@router.post("/playback/play", response_model=PlayTrackResponse)
async def play_track(req: PlayTrackRequest) -> PlayTrackResponse:
    """UI 直触：播放某首歌。"""
    # 1) 启动新播放（Spotify SDK 会自动 finalize 上一首通过 /api/events/play）
    started_at = datetime.now(timezone.utc)
    ok, err = await start_play(track_id=req.track_id, device_id=req.device_id)
    if not ok:
        _raise_for_play_error(err)

    # 2) 暂存 meta：set_now_playing 会自动把旧 _now 移到 pending，等 SDK push 来
    #    finalize 它时由 events 路由通过 pop_pending_for_track 取回归因。
    set_now_playing(
        NowPlayingMeta(
            track_id=req.track_id,
            source=req.source,
            vibe_query=req.vibe_query,
            context_id=req.context_id,
            started_at_local=started_at,
        )
    )

    return PlayTrackResponse(ok=True, track_id=req.track_id)


# Spotify start_playback 的 uris 数组有上限；queue 场景几十首足够，封顶防滥用。
MAX_PLAY_ALL = 100


class PlayAllRequest(BaseModel):
    track_ids: list[str] = Field(min_length=1, max_length=MAX_PLAY_ALL)
    source: PlaySource = "queue"
    vibe_query: Optional[str] = Field(default=None, max_length=500)
    context_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    device_id: str | None = Field(default=None, min_length=1, max_length=128)


class PlayAllResponse(BaseModel):
    ok: bool
    count: int


@router.post("/playback/play-all", response_model=PlayAllResponse)
async def play_all(req: PlayAllRequest) -> PlayAllResponse:
    """UI 直触：把整条 queue 排上播放。

    第一首立即起播，其余进 Spotify 原生队列并沿用这批候选的来源。
    """
    started_at = datetime.now(timezone.utc)
    ok, err = await sp_start_play_many(track_ids=req.track_ids, device_id=req.device_id)
    if not ok:
        _raise_for_play_error(err)

    set_now_playing(
        NowPlayingMeta(
            track_id=req.track_ids[0],
            source=req.source,
            vibe_query=req.vibe_query,
            context_id=req.context_id,
            started_at_local=started_at,
        ),
        queued_track_ids=req.track_ids[1:],
    )

    return PlayAllResponse(ok=True, count=len(req.track_ids))


class SimpleOkResponse(BaseModel):
    ok: bool


@router.post("/playback/pause", response_model=SimpleOkResponse)
async def pause_track() -> SimpleOkResponse:
    """暂停 — 不写 play_history（用户可能 resume）。"""
    ok, err = await sp_pause_playback()
    if not ok:
        if err == "no_active_device":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="没有 active 的 Spotify 设备",
            )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"暂停失败：{err}",
        )
    return SimpleOkResponse(ok=True)


@router.post("/playback/skip", response_model=SimpleOkResponse)
async def skip_track() -> SimpleOkResponse:
    """切歌 — Spotify SDK 会通过 /api/events/play 写 play_history。本路由仅触发 next。"""
    ok, err = await sp_skip_to_next()
    if not ok:
        if err == "no_active_device":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="没有 active 的 Spotify 设备",
            )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"切歌失败：{err}",
        )
    return SimpleOkResponse(ok=True)


# 续播一批的默认/上限数量。电台模式无限循环，单批 8 首左右够听一阵又不浪费 LLM。
AUTOCONTINUE_DEFAULT_TOP_K = 8


class AutoContinueRequest(BaseModel):
    # 续播来源直接复用 recommend_source 档位（discover / library），不新增概念。
    source: Literal["library", "discover"]
    top_k: int = Field(default=AUTOCONTINUE_DEFAULT_TOP_K, ge=1, le=15)


class AutoContinueResponse(BaseModel):
    # candidates 形状同 SSE tool_result（track_id/name/artist/similarity/perception/duration_ms），
    # 前端 Queue 渲染零差异。
    candidates: list[dict]


@router.post("/playback/autocontinue", response_model=AutoContinueResponse)
async def autocontinue(req: AutoContinueRequest) -> AutoContinueResponse:
    """歌单放完后自动续播：按 source 产一批新候选（不起播，前端拿到后自己 play-all）。

    - library：从 Liked Songs 随机选（pick_random_from_library）。
    - discover：按用户近期画像推荐（recommend_for_me）；画像数据不足时降级随机，永不空手。

    复用现成工具 → 自动带 build_exclusion_set()（session 去重 + dislike + 24h cooldown），
    续播多轮天然不重复。本端点**不**写 play_history / 不动 _now_playing——
    那由前端 play-all 触发的 /api/playback/play-all + SDK 既有逻辑负责。
    """
    top_k = req.top_k

    if req.source == "library":
        # 同步工具丢线程池，别阻塞 event loop。
        raw = await asyncio.to_thread(
            lambda: pick_random_from_library.invoke({"top_k": top_k})
        )
    else:  # discover
        raw = await recommend_for_me.ainvoke({"top_k": top_k})
        if raw.startswith("INSUFFICIENT_DATA"):
            log.info("autocontinue: 画像数据不足，降级为随机续播")
            raw = await asyncio.to_thread(
                lambda: pick_random_from_library.invoke({"top_k": top_k})
            )

    candidates = parse_candidates(raw)
    candidates = await asyncio.to_thread(
        enrich_candidates_with_perception, candidates
    )
    return AutoContinueResponse(candidates=candidates)

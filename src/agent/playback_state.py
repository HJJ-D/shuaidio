"""Agent 端的"当前在播歌曲"轻量元数据缓存。

缓存 source、vibe_query 和场景引用等 Spotify 未提供的归因信息。真实的播放进度
(`progress_ms`) 和 track_id 由前端 SDK push 事件 / Spotify currently-playing
API 给。

# 为什么需要

写入 play_history 时希望知道这首歌是怎么播起来的：
- 是用户主动从 Liked Songs 触发的？
- 还是因为我们 recommend_like 推了一首然后用户接受了？
- 引出它的那条 vibe / reference 是什么？

Spotify 端不存这些语义信息，所以我们在 agent / playback 端点触发 play 时缓存一份。

# 归因方式

新版播放器按实例的开始时间匹配相应推荐批次。旧客户端使用 _now 和
_pending_finalize 两个槽位，以及当前批次中的后续曲目。

之前单槽位 `_now` 在"backend 已经 set 了下一首的 meta，但 SDK push 上一首
finalize 的事件还没到"这个窗口里会丢上一首的归因。

例：A 在播 → 用户点 Queue B → backend set_now_playing(B)（_now 立即覆盖成 B）→
Spotify 几百 ms 后切到 B → 前端 SDK push POST /api/events/play 给 A → 但
_now.track_id==B 不匹配 A，A 的 source 找不回来。

新方案：set_now_playing 时把旧 _now 暂存到 _pending_finalize，等 SDK push 来
finalize 它时通过 pop_pending_for_track 取回。详见 docs/recommend_workflow.md §3.5。

# 限制

- 单进程内存：进程重启就丢
- 单用户单"在播"假设：不支持多用户/多 session 并发
- pending 只 1 槽：极快连续 3 次播放 (A→B→C) 时最早的 A 的 source 会被 B 顶掉
  （Phase 4 单用户场景概率低，可接受）
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

_lock = threading.Lock()


@dataclass
class NowPlayingMeta:
    """agent 主动 play_song 后记下的语义元数据。"""

    track_id: str
    source: str  # 'recommendation' | 'liked_songs' | 'on_demand' | 'queue' | 'unknown'
    vibe_query: Optional[str] = None
    started_at_local: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    context_id: str | None = None


# 模块级单例。None = 当前 agent 没主动触发任何播放。
_now: Optional[NowPlayingMeta] = None
# 上一首的 meta，等 SDK push 它的 finalize 事件时被取走。
_pending_finalize: Optional[NowPlayingMeta] = None
_queued: dict[str, NowPlayingMeta] = {}
_batches: deque[tuple[NowPlayingMeta, set[str]]] = deque(maxlen=32)


def set_now_playing(meta: NowPlayingMeta, queued_track_ids: list[str] | None = None) -> None:
    """设置新的当前播放 meta。如果旧的 _now 是不同的歌，先暂存到 pending。"""
    global _now, _pending_finalize
    with _lock:
        if _now is not None and _now.track_id != meta.track_id:
            # 旧的 _now 还没被 SDK push 来 finalize，暂存
            _pending_finalize = _now
        _now = meta
        _batches.append((meta, {meta.track_id, *(queued_track_ids or [])}))
        _queued.clear()
        _queued.update({
            track: NowPlayingMeta(
                track_id=track, source=meta.source, vibe_query=meta.vibe_query,
                started_at_local=meta.started_at_local, context_id=meta.context_id,
            )
            for track in queued_track_ids or [] if track != meta.track_id
        })


def get_now_playing() -> Optional[NowPlayingMeta]:
    with _lock:
        return _now


def clear_now_playing() -> None:
    global _now
    with _lock:
        _now = None
        _queued.clear()
        _batches.clear()


def pop_pending_for_track(track_id: str) -> Optional[NowPlayingMeta]:
    """SDK push 来 finalize 某首歌时调用 — 如 pending 匹配则取出并清空 pending。

    返回 None 表示 pending 不匹配（或没有 pending），调用方应回退到 _now / NULL。
    """
    global _pending_finalize
    with _lock:
        if _pending_finalize is not None and _pending_finalize.track_id == track_id:
            m = _pending_finalize
            _pending_finalize = None
            return m
        return None


def resolve_meta_for_track(track_id: str) -> Optional[NowPlayingMeta]:
    """events 路由的便捷入口：按 pending → _now 顺序找匹配的 meta。

    pending 命中会消费（清空 pending）。_now 命中**不**清空（自然结束后
    track 还可能继续 = SDK 之后再 push 一次）。
    """
    p = pop_pending_for_track(track_id)
    if p is not None:
        return p
    with _lock:
        if _now is not None and _now.track_id == track_id:
            return _now
        return _queued.pop(track_id, None)


def meta_at_play_start(track_id: str, started_at: datetime) -> NowPlayingMeta | None:
    """Find the batch active when the SDK observed this playback instance start."""
    if started_at.tzinfo is None:
        started_at = started_at.replace(tzinfo=timezone.utc)
    with _lock:
        batch = max(
            (entry for entry in _batches if entry[0].started_at_local <= started_at),
            key=lambda entry: entry[0].started_at_local,
            default=None,
        )
        if batch:
            meta, tracks = batch
            if track_id in tracks and started_at - meta.started_at_local <= timedelta(hours=6):
                return meta
    return None

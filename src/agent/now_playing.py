"""当前在播歌曲的统一获取 + 格式化。

供三处复用，避免逻辑分散：
- responder 节点：把"正在播放：xxx"注入 DJ system prompt（**聊天路径也经过 responder**，
  所以这是让 DJ 永远知道用户在听什么的关键落点）
- context_enricher 节点：注入 planner 上下文（非聊天路径，让规划层也能感知在播）
- now_playing 工具：用户显式问"我在听什么"或需要基于在播做后续动作时，planner 可调

数据来源：
- Spotify currently-playing API（item.name / artists / is_playing / progress）—— 真相源，
  歌名艺人直接取自 API 响应，不查本地库（这样曲库外的歌也能识别）
- playback_state 本地缓存（source / vibe_query）—— Spotify 不知道的语义归因，
  让 DJ 能解释"这首是我刚才按你说的 xx 给你挑的"
"""

from __future__ import annotations

from typing import Any, Optional


async def fetch_now_playing() -> Optional[dict[str, Any]]:
    """查当前在播歌曲。无设备 / 没在放 / 查询失败 → None。

    Returns:
        dict（track_id / name / artist / is_playing / progress_ms / duration_ms /
        source / vibe_query）或 None。
    """
    from src.agent.playback_state import get_now_playing
    from src.services.spotify.playback import get_currently_playing

    cur = await get_currently_playing()
    if not cur or not cur.get("item"):
        return None

    item = cur["item"]
    artists = item.get("artists") or []
    artist = artists[0].get("name") if artists and artists[0].get("name") else None
    track_id = item.get("id")

    info: dict[str, Any] = {
        "track_id": track_id,
        "name": item.get("name"),
        "artist": artist,
        "is_playing": bool(cur.get("is_playing")),
        "progress_ms": cur.get("progress_ms"),
        "duration_ms": item.get("duration_ms"),
        "source": None,
        "vibe_query": None,
    }

    # 叠加本地语义归因（这首是怎么播起来的）—— 仅当缓存的就是这首歌时
    meta = get_now_playing()
    if meta is not None and meta.track_id == track_id:
        info["source"] = meta.source
        info["vibe_query"] = meta.vibe_query
    return info


def label(info: dict[str, Any]) -> str:
    """'艺人 - 歌名' 或仅歌名。"""
    name = info.get("name") or "未知曲目"
    artist = info.get("artist")
    return f"{artist} - {name}" if artist else name


def format_for_prompt(info: Optional[dict[str, Any]]) -> str:
    """给 system prompt 用的一行。无在播 → 空串（调用方据此决定是否注入）。"""
    if not info:
        return ""
    state = "正在播放" if info.get("is_playing") else "已暂停"
    line = f"正在播放的歌曲：{label(info)}（{state}）"
    if info.get("vibe_query"):
        line += f"。这首是按需求「{info['vibe_query']}」挑的"
    return line

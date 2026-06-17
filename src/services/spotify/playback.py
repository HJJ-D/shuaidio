"""Spotify Playback API 异步封装。

spotipy 是同步库；这层把常用调用包成 async（通过 run_in_executor），
并把 Spotify 特定的异常转成 (ok, error_msg) 元组，方便上层 tool 直接返回。

# 错误码（spotipy SpotifyException.http_status）
- 401: token 过期（spotipy 通常会自动 refresh，应该看不到）
- 403: 用户不是 Premium，或动作被设备限制
- 404: 没有 active device
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

import spotipy

log = logging.getLogger(__name__)


def _err_str(e: Exception) -> str:
    if isinstance(e, spotipy.SpotifyException):
        if e.http_status == 404:
            return "no_active_device"
        if e.http_status == 403:
            return "premium_required_or_restricted"
        return f"spotify_error_{e.http_status}"
    return f"{type(e).__name__}: {e}"


async def get_currently_playing() -> Optional[dict[str, Any]]:
    """返回当前播放状态（含 progress_ms / item.id / item.duration_ms / is_playing）。

    没有任何东西在播（device 离线 / 用户从没播过）→ 返回 None。
    其它异常 → 返回 None + log warning（这层不抛）。
    """
    from src.services.spotify.auth import get_spotify_client

    def _call():
        try:
            sp = get_spotify_client()
            return sp.current_user_playing_track()
        except Exception as e:  # noqa: BLE001
            log.warning("currently_playing 查询失败: %s", _err_str(e))
            return None

    return await asyncio.get_event_loop().run_in_executor(None, _call)


async def start_play(
    track_id: Optional[str] = None,
    position_ms: int = 0,
    device_id: Optional[str] = None,
) -> tuple[bool, str]:
    """开始播放。

    Args:
        track_id: 要播放的 Spotify track id。None / 空 → 仅恢复当前暂停播放（resume）。
        position_ms: 起始毫秒位置。
        device_id: 指定 device。None → 用 Spotify 端 active device。

    Returns:
        (ok, error_msg)
        ok=True 时 error_msg 是空串。
    """
    from src.services.spotify.auth import get_spotify_client

    def _call() -> tuple[bool, str]:
        try:
            sp = get_spotify_client()
            kwargs: dict[str, Any] = {}
            if device_id:
                kwargs["device_id"] = device_id
            if track_id:
                kwargs["uris"] = [f"spotify:track:{track_id}"]
                if position_ms:
                    kwargs["position_ms"] = position_ms
            sp.start_playback(**kwargs)
            return True, ""
        except Exception as e:  # noqa: BLE001
            return False, _err_str(e)

    return await asyncio.get_event_loop().run_in_executor(None, _call)


async def start_play_many(
    track_ids: list[str],
    device_id: Optional[str] = None,
) -> tuple[bool, str]:
    """一次播放一组歌曲。

    Spotify 原生把第一首设为当前播放、其余进队列，⏭ 可逐首推进——这正是
    "play all" 想要的：用户点一次，整条 queue 排上。

    Args:
        track_ids: 要播放的 Spotify track id 列表（首首即起播首）。空列表 → 报错。
        device_id: 指定 device。None → 用 Spotify 端 active device。

    Returns:
        (ok, error_msg)，ok=True 时 error_msg 是空串。
    """
    from src.services.spotify.auth import get_spotify_client

    def _call() -> tuple[bool, str]:
        if not track_ids:
            return False, "empty_track_list"
        try:
            sp = get_spotify_client()
            kwargs: dict[str, Any] = {
                "uris": [f"spotify:track:{tid}" for tid in track_ids],
            }
            if device_id:
                kwargs["device_id"] = device_id
            sp.start_playback(**kwargs)
            return True, ""
        except Exception as e:  # noqa: BLE001
            return False, _err_str(e)

    return await asyncio.get_event_loop().run_in_executor(None, _call)


async def pause_playback(device_id: Optional[str] = None) -> tuple[bool, str]:
    from src.services.spotify.auth import get_spotify_client

    def _call() -> tuple[bool, str]:
        try:
            sp = get_spotify_client()
            sp.pause_playback(device_id=device_id) if device_id else sp.pause_playback()
            return True, ""
        except Exception as e:  # noqa: BLE001
            err = _err_str(e)
            # 403 with reason "Already paused" 之类的不算失败
            msg = str(e).lower()
            if "already paused" in msg:
                return True, ""
            return False, err

    return await asyncio.get_event_loop().run_in_executor(None, _call)


async def skip_to_next(device_id: Optional[str] = None) -> tuple[bool, str]:
    from src.services.spotify.auth import get_spotify_client

    def _call() -> tuple[bool, str]:
        try:
            sp = get_spotify_client()
            sp.next_track(device_id=device_id) if device_id else sp.next_track()
            return True, ""
        except Exception as e:  # noqa: BLE001
            return False, _err_str(e)

    return await asyncio.get_event_loop().run_in_executor(None, _call)

"""把播放和反馈的曲目指代绑定到可见队列或真实在播状态。"""

from __future__ import annotations

import re
import unicodedata

from src.agent.candidates import visible_tracks
from src.agent.state import DJState

_ORDINAL = re.compile(r"第\s*([一二两三四五六七八九十〇零0-9０-９]+)\s*(?:首|个|条)")
_DIGITS = "零一二三四五六七八九"
_EXPLICIT_PLAYING = re.compile(r"(?:正在|现在|当前|此刻)(?:在)?(?:播|放|听)|在播的")
_QUEUE_REFERENCE = re.compile(r"(?:刚才|刚刚|刚)(?:为我|给我)?(?:推|选|推荐)|队列里|列表里")
_DEMONSTRATIVE = re.compile(r"[这那](?:一)?(?:首|歌)|\b(?:this|that) (?:song|track)\b", re.I)


def _position(token: str) -> int:
    token = unicodedata.normalize("NFKC", token).replace("两", "二").replace("〇", "零")
    if token.isdecimal():
        return int(token) if len(token) <= 3 else 0
    tens, sep, ones = token.partition("十")
    if not sep:
        return _DIGITS.index(tens) if len(tens) == 1 else 0
    if len(tens) > 1 or len(ones) > 1 or "十" in ones:
        return 0
    return (_DIGITS.index(tens) if tens else 1) * 10 + (_DIGITS.index(ones) if ones else 0)


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip(" 《》「」\"'").casefold()


def resolve_track(state: DJState, text: str) -> str | None:
    """仅当上下文足以确定唯一曲目时返回 ID。"""
    queue = visible_tracks(state)
    playing = (state.get("enriched_context") or {}).get("now_playing") or {}
    playing_id = playing.get("track_id")
    positions = {_position(match) for match in _ORDINAL.findall(text)}
    if positions:
        if len(positions) != 1:
            return None
        position = positions.pop()
        return queue[position - 1]["track_id"] if 1 <= position <= len(queue) else None

    queued_reference = bool(_QUEUE_REFERENCE.search(text))
    explicit_playing = bool(_EXPLICIT_PLAYING.search(text))
    pending = state.get("pending_request") or {}
    title = _normalized(pending.get("track") or "")
    artist = _normalized(pending.get("artist") or "")
    if title and title in _normalized(text):
        available = queue if queued_reference or not playing_id else [*queue, playing]
        if explicit_playing and not queued_reference:
            available = [playing] if playing_id else []
        matching = {
            track["track_id"] for track in available
            if _normalized(track.get("name") or "") == title
            and (not artist or _normalized(track.get("artist") or "") == artist)
        }
        return next(iter(matching)) if len(matching) == 1 else None

    if explicit_playing and not queued_reference:
        return playing_id

    if not _DEMONSTRATIVE.search(text):
        return None
    queue_ids = {track["track_id"] for track in queue}
    if not queued_reference and playing_id and (not queue_ids or playing_id in queue_ids):
        return playing_id
    if len(queue_ids) == 1 and (queued_reference or not playing_id):
        return next(iter(queue_ids))
    return None

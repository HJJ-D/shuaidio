"""候选歌列表解析。

search_by_vibe / recommend_like 工具返回的是纯文本格式（每行一首歌），方便 LLM 阅读。
但 reflector / responder / SSE 都需要结构化候选列表，所以这里统一解析。

放在 src/agent/ 而不是 src/api/ 是为了避免 agent → api 的反向依赖。

支持的行格式:
    [0.823] Artist — Title  (id=spotify_track_id)
    [0.823] Artist — Title  (id=spotify_track_id, new=true)
    [n/a]   Artist — Title  (id=spotify_track_id, new=true)
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.agent.state import CandidateQueue, DJState, VisibleTrack

# similarity 段: 数字或 "n/a"
# id 段: 只捕获 base62 字符（22 位 Spotify track ID），后面可能跟 ", new=true" 等 meta
_CANDIDATE_RE = re.compile(
    r"^\[(?P<sim>[\d.]+|n/a)\]\s+"
    r"(?P<artist>.+?)\s+—\s+(?P<name>.+?)\s+"
    r"\(id=(?P<id>[A-Za-z0-9]+)(?P<meta>[^)]*)\)\s*$"
)


def parse_candidates(raw: str) -> list[dict]:
    """把工具的文本输出解析成结构化列表。

    解析失败的行会被跳过（容错）。返回字段：
        track_id: str
        name: str
        artist: str
        similarity: float  — 0~1；n/a 时为 -1.0
        is_new: bool       — meta 含 "new=true" 时为 True
    """
    out: list[dict] = []
    for line in raw.splitlines():
        m = _CANDIDATE_RE.match(line.strip())
        if not m:
            continue
        sim_raw = m["sim"]
        similarity = -1.0 if sim_raw == "n/a" else float(sim_raw)
        meta = (m["meta"] or "").lower()
        is_new = "new=true" in meta
        out.append(
            {
                "track_id": m["id"],
                "name": m["name"],
                "artist": m["artist"],
                "similarity": similarity,
                "is_new": is_new,
            }
        )
    return out


def visible_tracks(state: DJState) -> list[VisibleTrack]:
    """前端可随请求提交眼前的队列，自动续播时它优先于对话已发布的队列。"""
    tracks = state.get("visible_queue")
    if tracks is not None:
        return tracks
    queue = state.get("published_queue")
    return queue["candidates"] if queue else []


def matching_published_queue(state: DJState) -> CandidateQueue | None:
    """只有实际曲序与已发布的队列一致时，才复用检索来源。"""
    queue = state.get("published_queue")
    visible = state.get("visible_queue")
    if queue and (visible is None or [row["track_id"] for row in visible] == [
        row["track_id"] for row in queue["candidates"]
    ]):
        return queue
    return None


def queue_provenance(tool: str, args: dict) -> tuple[str, str | None]:
    if tool == "search_by_vibe":
        return "liked_songs", args.get("query")
    if tool == "pick_random_from_library":
        return "liked_songs", None
    vibe = (args.get("vibe") or "").strip()
    if tool == "deep_discover":
        seeds = args.get("seed_track_ids") or []
        return "recommendation", vibe or (f"{len(seeds)} 首种子" if seeds else None)
    if tool == "recommend_like":
        reference = (args.get("reference") or "").strip()
        return "recommendation", " | ".join(value for value in (reference, vibe) if value) or None
    if tool in {"recommend_for_me", "discover_by_vibe"}:
        return "recommendation", vibe or None
    if tool == "list_by_artist":
        return "on_demand", (args.get("artist") or "").strip() or None
    return "queue", None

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

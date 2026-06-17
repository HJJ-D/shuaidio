"""Spotify Liked Songs 收藏的读写封装（February 2026 API 迁移后）。

# 背景：旧端点已废弃
2026-02 Spotify 把分散的 library 端点合并成统一端点。旧的 spotipy 方法
（`current_user_saved_tracks_add / _delete / _contains`）打的是 **已废弃**的
`PUT|DELETE|GET /me/tracks[/contains]`，对 Development mode 应用返回 403 Forbidden
（且报错信息为空，极易误判成 scope/token 问题）。

# 新端点（已对账号实测）
- 查收藏: GET    /me/library/contains?uris=spotify:track:<id>,...
- 加收藏: PUT    /me/library?uris=spotify:track:<id>,...
- 删收藏: DELETE /me/library?uris=spotify:track:<id>,...

关键差异：
1. **uris 走 query param**（JSON body 会 400 "Missing required field: uris"）。
2. **要 Spotify URI**（spotify:track:<id>），不是裸 ID。
3. 单次最多 40 个 URI（旧端点是 50）。

这里用 spotipy 的内部 `_get/_put/_delete`，复用它的 token 自动刷新 + 429 重试。
"""

from __future__ import annotations

import spotipy

# 新端点单批上限（旧端点 50，新端点 40）
_MAX_PER_BATCH = 40


def _to_uri(track_id: str) -> str:
    """裸 track_id → spotify:track:<id>；已是 URI 则原样返回。"""
    tid = track_id.strip()
    return tid if tid.startswith("spotify:") else f"spotify:track:{tid}"


def saved_tracks_contains(sp: spotipy.Spotify, track_ids: list[str]) -> list[bool]:
    """批量查是否已收藏，返回与输入等长、同序的 bool 列表。

    迁移自 `sp.current_user_saved_tracks_contains`（已废 /me/tracks/contains）。
    """
    out: list[bool] = []
    for i in range(0, len(track_ids), _MAX_PER_BATCH):
        chunk = track_ids[i : i + _MAX_PER_BATCH]
        uris = ",".join(_to_uri(t) for t in chunk)
        arr = sp._get("me/library/contains", uris=uris) or []
        out.extend(bool(x) for x in arr)
    return out


def saved_tracks_add(sp: spotipy.Spotify, track_ids: list[str]) -> None:
    """加入 Liked Songs。迁移自 `sp.current_user_saved_tracks_add`（已废 PUT /me/tracks）。"""
    for i in range(0, len(track_ids), _MAX_PER_BATCH):
        chunk = track_ids[i : i + _MAX_PER_BATCH]
        uris = ",".join(_to_uri(t) for t in chunk)
        sp._put("me/library", uris=uris)


def saved_tracks_remove(sp: spotipy.Spotify, track_ids: list[str]) -> None:
    """从 Liked Songs 移除。迁移自 `sp.current_user_saved_tracks_delete`（已废 DELETE /me/tracks）。"""
    for i in range(0, len(track_ids), _MAX_PER_BATCH):
        chunk = track_ids[i : i + _MAX_PER_BATCH]
        uris = ",".join(_to_uri(t) for t in chunk)
        sp._delete("me/library", uris=uris)

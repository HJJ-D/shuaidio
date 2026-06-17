"""Spotify OAuth token 中转端点（Phase 6.4 Web Playback SDK 用）。

GET /api/auth/spotify-token
    前端 Spotify Web Playback SDK 的 `getOAuthToken` 回调用这个端点拉当前
    有效的 access token。Spotipy 已经在本地（data/.spotify_token_cache）
    管理刷新；token 过期时 spotipy 会自动 refresh。

为什么不让前端直接走 OAuth：
    - Client secret 不能暴露在前端
    - spotipy 已经接管了 token 缓存/刷新逻辑，前端复用最省事
    - 单用户桌面应用，前后端跑在同一台机器上，无跨网络风险
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from src.services.spotify.auth import get_spotify_client

log = logging.getLogger(__name__)
router = APIRouter()


class SpotifyTokenResponse(BaseModel):
    access_token: str
    expires_at: int          # Unix 秒；前端可据此决定何时再来取
    token_type: str = "Bearer"


@router.get("/auth/spotify-token", response_model=SpotifyTokenResponse)
def get_spotify_token() -> SpotifyTokenResponse:
    """返回当前有效的 Spotify access token + 过期时间。"""
    try:
        sp = get_spotify_client()
        # spotipy 的 SpotifyOAuth 内部缓存 + 自动 refresh
        token_info = sp.auth_manager.get_cached_token()
    except Exception as e:  # noqa: BLE001
        log.exception("Spotify 客户端构造失败")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"spotify client error: {type(e).__name__}",
        ) from e

    if not token_info:
        # 还没完成首次 OAuth — 用户需要先跑一遍 fetch_metadata.py 之类的脚本
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Spotify 未授权 — 请先在后端跑过任意 Spotify 调用完成 OAuth",
        )

    # spotipy 在 get_cached_token() 里已经处理过 refresh（如果过期）
    return SpotifyTokenResponse(
        access_token=token_info["access_token"],
        expires_at=int(token_info["expires_at"]),
    )

"""Spotify OAuth 2.0 授权模块

使用 spotipy 库封装 Authorization Code Flow：
- 首次运行：打开浏览器让用户授权，回调获取 token
- 后续运行：自动从缓存加载 token，过期时自动刷新
"""

import os
from pathlib import Path

import requests
import spotipy
from dotenv import load_dotenv
from spotipy.oauth2 import SpotifyOAuth

from src.retry import call_with_retry

# 项目根目录
ROOT_DIR = Path(__file__).resolve().parents[3]

load_dotenv(ROOT_DIR / ".env")

# 我们需要的权限范围
SCOPES = [
    # 读取歌单
    "playlist-read-private",
    "playlist-read-collaborative",
    # 读取 / 修改收藏（Phase 4.2b remove_from_library 需要 modify）
    "user-library-read",
    "user-library-modify",
    # 播放控制（后续需要）
    "streaming",
    "user-modify-playback-state",
    "user-read-playback-state",
    "user-read-currently-playing",
    # 用户信息
    "user-read-private",
    "user-read-email",
    # 读取最近播放
    "user-read-recently-played",
    "user-top-read",
]

# token 缓存文件路径
TOKEN_CACHE_PATH = ROOT_DIR / "data" / ".spotify_token_cache"


class _SpotifyClient(spotipy.Spotify):
    def _get(self, url, args=None, payload=None, **kwargs):
        read = super()._get
        return call_with_retry("spotify_read", lambda: read(url, args, payload, **kwargs))


def spotify_oauth(*, redirect_uri: str | None = None) -> SpotifyOAuth:
    """Share credentials, scopes and the token cache across OAuth entry points."""
    TOKEN_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return SpotifyOAuth(
        client_id=os.environ["SPOTIFY_CLIENT_ID"],
        client_secret=os.environ["SPOTIFY_CLIENT_SECRET"],
        redirect_uri=redirect_uri or os.environ["SPOTIFY_REDIRECT_URI"],
        scope=" ".join(SCOPES),
        cache_path=str(TOKEN_CACHE_PATH),
        open_browser=redirect_uri is None,
    )


def get_spotify_client() -> spotipy.Spotify:
    """获取 Spotify 客户端，首次 CLI 授权会打开浏览器。"""
    # 复用连接池。Requests 默认 adapter 不会重试，播放等写请求只发送一次。
    return _SpotifyClient(auth_manager=spotify_oauth(), requests_session=requests.Session())


def test_connection():
    """测试 Spotify 连接是否正常。"""
    sp = get_spotify_client()
    user = sp.current_user()
    print(f"✓ 已连接 Spotify，用户: {user['display_name']} ({user['id']})")
    print(f"  国家/地区: {user.get('country', 'N/A')}")
    print(f"  会员类型: {user.get('product', 'N/A')}")
    return sp


if __name__ == "__main__":
    test_connection()

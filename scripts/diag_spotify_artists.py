"""诊断 Spotify /v1/artists 端点的可用性（应 fetch_artist_genres.py 403 排查）。

测试以下 5 个端点，确认哪些被 2024.11 政策收紧到 Development Mode 无法访问：
    1. /v1/artists/{id}                       — 单个 artist 详情（含 genres）
    2. /v1/artists?ids=...                    — 批量 artist 详情（fetch_artist_genres 用的）
    3. /v1/artists/{id}/top-tracks            — artist 热门曲（play_track_by_name fallback 用的，应该 work）
    4. /v1/search?type=artist                 — 搜索（recommend_like 用的，应该 work；含 genres）
    5. /v1/me                                 — 用户信息（基线 sanity check）

每个端点跑一次，输出 OK / 403 / 其它错误。
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.db.connection import conn_ctx
from src.services.spotify.auth import get_spotify_client


def grab_sample_artist_ids(limit: int = 3) -> list[tuple[str, str]]:
    """从 tracks 表抽几个 (artist_id, artist_name) 作样本。"""
    with conn_ctx() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT t.artist_ids[1], t.artists[1]
                FROM tracks t
                WHERE t.artist_ids IS NOT NULL
                  AND array_length(t.artist_ids, 1) >= 1
                LIMIT %s
                """,
                (limit,),
            )
            return [(row[0], row[1]) for row in cur.fetchall()]


def test_endpoint(label: str, fn):
    """运行 fn，打印结果。"""
    print(f"\n[{label}]")
    try:
        result = fn()
        print(f"  ✓ OK")
        return result
    except Exception as e:
        # spotipy 的 SpotifyException 有 http_status 字段
        status = getattr(e, "http_status", None)
        msg = getattr(e, "msg", None) or str(e)
        if status == 403:
            print(f"  ✗ 403 Forbidden — {msg[:200]}")
        else:
            print(f"  ✗ {type(e).__name__}: {msg[:200]}")
            traceback.print_exc(limit=1)
        return None


def main():
    sp = get_spotify_client()

    samples = grab_sample_artist_ids(3)
    if not samples:
        print("tracks 表里没找到样本，先确保 import_tracks.py 跑过")
        sys.exit(1)

    print(f"样本 artist：")
    for aid, name in samples:
        print(f"  {aid}  {name}")

    aid, name = samples[0]
    aids = [s[0] for s in samples]

    # 1. 单个 artist
    test_endpoint(
        "GET /v1/artists/{id}（单个，spotipy.artist）",
        lambda: sp.artist(aid),
    )

    # 2. 批量 artist
    test_endpoint(
        "GET /v1/artists?ids=...（批量 3 个，spotipy.artists）",
        lambda: sp.artists(aids),
    )

    # 3. artist top tracks
    test_endpoint(
        "GET /v1/artists/{id}/top-tracks（spotipy.artist_top_tracks）",
        lambda: sp.artist_top_tracks(aid, country="US"),
    )

    # 4. search type=artist
    result = test_endpoint(
        f"GET /v1/search?q={name!r}&type=artist（spotipy.search）",
        lambda: sp.search(q=name, type="artist", limit=1),
    )
    if result:
        items = result.get("artists", {}).get("items", [])
        if items:
            art = items[0]
            print(
                f"     → 返回 artist: {art.get('name')} | "
                f"id={art.get('id')} | genres={art.get('genres')!r}"
            )

    # 5. /me（基线 sanity check）
    test_endpoint(
        "GET /v1/me（基线，spotipy.current_user）",
        lambda: sp.current_user(),
    )

    print("\n" + "=" * 60)
    print("结论判读：")
    print("  - 若 #1 #2 都 403，#3 #4 都 OK → /v1/artists 系列被砍，走 Search 兜底")
    print("  - 若 #1 OK #2 403 → 仅批量被砍，可串行调 /v1/artists/{id}")
    print("  - 若全部 OK → 之前的 403 是临时问题，重试 fetch_artist_genres.py")
    print("  - 若 #5 也 403 → Auth/scope/quota 整体出了问题")


if __name__ == "__main__":
    main()

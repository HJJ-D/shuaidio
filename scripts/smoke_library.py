"""Phase 5 Library 端点烟雾测试。

验证：
    1. POST /api/library/like — Spotify 调用 + 本地 user_events 写入 + 缓存
    2. like 已 excluded 的歌 → excluded 重置为 FALSE
    3. like source='llm_recommended_shown' 的歌 → 升级为 'llm_recommended_accepted'
    4. POST /api/library/like 对不存在的 track_id → 404
    5. POST /api/library/unlike — Spotify 调用 + user_events 'unlike'；excluded 不动
    6. GET /api/library/is-liked — 批量查询 + 缓存命中

为了避免在真实账号上动 Liked Songs，monkey-patch get_spotify_client 返回
stub 对象记录调用。

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_library.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes import library as library_route
from src.db.connection import conn_ctx


# ---------------------------------------------------------------------------
# Spotify stub — 替代 spotipy.Spotify，记录调用 + 返回可控
# ---------------------------------------------------------------------------
class SpotifyStub:
    def __init__(self) -> None:
        self.add_calls: list[list[str]] = []
        self.delete_calls: list[list[str]] = []
        self.contains_calls: list[list[str]] = []
        # 状态：哪些 track_id 当前是 liked（模拟 Spotify 端真相）
        self.liked: set[str] = set()

    def current_user_saved_tracks_add(self, ids):
        self.add_calls.append(list(ids))
        for tid in ids:
            self.liked.add(tid)

    def current_user_saved_tracks_delete(self, ids):
        self.delete_calls.append(list(ids))
        for tid in ids:
            self.liked.discard(tid)

    def current_user_saved_tracks_contains(self, ids):
        self.contains_calls.append(list(ids))
        return [tid in self.liked for tid in ids]


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------
def _pick_three_existing_track_ids() -> tuple[str, str, str]:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT track_id FROM tracks WHERE excluded = FALSE LIMIT 3;"
        )
        rows = cur.fetchall()
    return rows[0][0], rows[1][0], rows[2][0]


def _get_track_meta(track_id: str) -> dict:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT excluded, source, added_at FROM tracks WHERE track_id = %s;",
            (track_id,),
        )
        row = cur.fetchone()
    if row is None:
        return {}
    return {"excluded": bool(row[0]), "source": row[1], "added_at": row[2]}


def _count_events(track_id: str, action: str) -> int:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM user_events WHERE track_id = %s AND action = %s;",
            (track_id, action),
        )
        return cur.fetchone()[0]


def _set_track_state(
    track_id: str, *, excluded: bool, source: str, added_at=None
) -> None:
    """直接 SQL 改 tracks 的状态，用于构造测试前置条件。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE tracks "
            "   SET excluded = %s, excluded_at = CASE WHEN %s THEN NOW() ELSE NULL END, "
            "       source = %s, added_at = %s "
            " WHERE track_id = %s;",
            (excluded, excluded, source, added_at, track_id),
        )


def _cleanup(track_ids: list[str]) -> None:
    """删测试期间写入的 user_events，恢复 tracks 为默认（excluded=FALSE, source='spotify_liked'）。"""
    with conn_ctx() as conn, conn.cursor() as cur:
        for tid in track_ids:
            cur.execute(
                "DELETE FROM user_events WHERE track_id = %s "
                "  AND action IN ('like', 'unlike');",
                (tid,),
            )
            cur.execute(
                "UPDATE tracks SET excluded = FALSE, excluded_at = NULL, "
                "  source = 'spotify_liked' "
                "WHERE track_id = %s;",
                (tid,),
            )


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------
def main() -> int:
    tid_a, tid_b, tid_c = _pick_three_existing_track_ids()
    print(f"用 track_a={tid_a}\n   track_b={tid_b}\n   track_c={tid_c}\n")

    # 清理上次残留
    _cleanup([tid_a, tid_b, tid_c])

    # ---- monkey-patch spotipy ----
    stub = SpotifyStub()
    # library.py 里的 lazy import：from src.services.spotify.auth import get_spotify_client
    # 所以要 patch auth 模块里的符号
    import src.services.spotify.auth as auth_mod

    original_get_client = auth_mod.get_spotify_client
    auth_mod.get_spotify_client = lambda: stub  # type: ignore[assignment]

    # 清缓存
    library_route._like_cache.clear()

    app = FastAPI()
    app.include_router(library_route.router, prefix="/api")
    client = TestClient(app)

    failed = False
    try:
        # ----- 用例 1: like 一首未 excluded 的歌 -----
        print("--- 用例 1: like 普通已收藏歌（excluded=FALSE） ---")
        resp = client.post("/api/library/like", json={"track_id": tid_a})
        print(f"  status={resp.status_code} body={resp.json()}")
        assert resp.status_code == 200
        body = resp.json()
        assert body == {"ok": True, "track_id": tid_a, "liked": True}
        assert stub.add_calls == [[tid_a]], f"Spotify add 调用不对: {stub.add_calls}"
        assert _count_events(tid_a, "like") == 1
        meta = _get_track_meta(tid_a)
        assert not meta["excluded"], "excluded 不应该被设为 TRUE"
        print(f"  ✓ Spotify add 调用，user_events 1 条，cache[{tid_a[:6]}..]=True\n")

        # ----- 用例 2: like 一首之前 excluded 的歌 → 撤销屏蔽 -----
        print("--- 用例 2: like 一首 excluded=TRUE 的歌 → 应撤销屏蔽 ---")
        _set_track_state(tid_b, excluded=True, source="spotify_liked")
        assert _get_track_meta(tid_b)["excluded"] is True
        resp = client.post("/api/library/like", json={"track_id": tid_b})
        print(f"  status={resp.status_code} body={resp.json()}")
        assert resp.status_code == 200
        meta = _get_track_meta(tid_b)
        assert meta["excluded"] is False, "excluded 应被重置为 FALSE"
        assert _count_events(tid_b, "like") == 1
        print(f"  ✓ excluded 已撤销为 FALSE\n")

        # ----- 用例 3: like source='llm_recommended_shown' → 升级 -----
        print("--- 用例 3: like 一首 source='llm_recommended_shown' 的歌 → 升级 source ---")
        _set_track_state(tid_c, excluded=False, source="llm_recommended_shown", added_at=None)
        assert _get_track_meta(tid_c)["source"] == "llm_recommended_shown"
        assert _get_track_meta(tid_c)["added_at"] is None
        resp = client.post("/api/library/like", json={"track_id": tid_c})
        print(f"  status={resp.status_code} body={resp.json()}")
        assert resp.status_code == 200
        meta = _get_track_meta(tid_c)
        assert meta["source"] == "llm_recommended_accepted", (
            f"source 应升级为 llm_recommended_accepted，实际 {meta['source']}"
        )
        assert meta["added_at"] is not None, "added_at 应该被设值"
        print(f"  ✓ source -> llm_recommended_accepted，added_at={meta['added_at']}\n")

        # ----- 用例 4: like 不存在的 track_id → 404 -----
        print("--- 用例 4: like 不存在的 track_id → 期待 404 ---")
        prev_add = len(stub.add_calls)
        resp = client.post(
            "/api/library/like", json={"track_id": "fakefakefakefakefakefake"}
        )
        print(f"  status={resp.status_code} body={resp.json()}")
        assert resp.status_code == 404
        # 重要：track 不在 tracks 表时不应该调 Spotify
        assert len(stub.add_calls) == prev_add, "404 路径不应调 Spotify"
        print(f"  ✓ 正确 404，未调 Spotify\n")

        # ----- 用例 5: unlike 一首 -----
        print("--- 用例 5: unlike — 不动 excluded ---")
        # 验证 excluded 在 unlike 前后保持 FALSE
        assert _get_track_meta(tid_a)["excluded"] is False
        resp = client.post("/api/library/unlike", json={"track_id": tid_a})
        print(f"  status={resp.status_code} body={resp.json()}")
        assert resp.status_code == 200
        body = resp.json()
        assert body == {"ok": True, "track_id": tid_a, "liked": False}
        assert stub.delete_calls == [[tid_a]]
        assert _count_events(tid_a, "unlike") == 1
        assert _get_track_meta(tid_a)["excluded"] is False, "unlike 不应该置 excluded"
        print(f"  ✓ Spotify delete 调用，user_events 'unlike' 1 条，excluded 仍 FALSE\n")

        # ----- 用例 6: is-liked 批量查询 + 缓存 -----
        print("--- 用例 6: is-liked 批量查询 ---")
        # 清缓存以测 cache miss → Spotify 路径
        library_route._like_cache.clear()
        # 让 stub 反映"真相": tid_b/tid_c 是 liked，tid_a 是 unliked
        # （前面 like 操作 stub.liked 跟着变了，但我们 unlike 了 tid_a，所以 tid_a 不在 set）
        # tid_b/tid_c 经过 like 操作仍在 stub.liked 里
        assert tid_a not in stub.liked
        assert tid_b in stub.liked
        assert tid_c in stub.liked

        prev_contains = len(stub.contains_calls)
        resp = client.get(
            "/api/library/is-liked",
            params={"track_ids": f"{tid_a},{tid_b},{tid_c}"},
        )
        print(f"  status={resp.status_code} body={resp.json()}")
        assert resp.status_code == 200
        liked_map = resp.json()["liked"]
        assert liked_map[tid_a] is False
        assert liked_map[tid_b] is True
        assert liked_map[tid_c] is True
        # cache miss → 应该调了一次 Spotify
        assert len(stub.contains_calls) == prev_contains + 1
        print(f"  ✓ 批量查询正确，Spotify contains 调用 1 次\n")

        # ----- 用例 7: is-liked 第二次同样的 query → cache hit 不再调 Spotify -----
        print("--- 用例 7: is-liked 缓存命中 ---")
        prev_contains = len(stub.contains_calls)
        resp = client.get(
            "/api/library/is-liked",
            params={"track_ids": f"{tid_a},{tid_b},{tid_c}"},
        )
        print(f"  status={resp.status_code} body={resp.json()}")
        assert resp.status_code == 200
        assert len(stub.contains_calls) == prev_contains, (
            "全部 cache hit 时不应再调 Spotify"
        )
        print(f"  ✓ cache hit 命中所有 3 个 track\n")

        # ----- 用例 8: like 后 cache 立即反映新状态（无需再调 Spotify）-----
        print("--- 用例 8: like 后 cache 立刻反映新状态 ---")
        prev_contains = len(stub.contains_calls)
        # tid_a 当前在缓存里是 False（用例 6 灌的）
        resp = client.post("/api/library/like", json={"track_id": tid_a})
        assert resp.status_code == 200
        resp = client.get(
            "/api/library/is-liked", params={"track_ids": tid_a}
        )
        liked_map = resp.json()["liked"]
        assert liked_map[tid_a] is True, "like 后 cache 应立即为 True"
        assert len(stub.contains_calls) == prev_contains, (
            "like 后 cache 已更新，不应再调 Spotify"
        )
        print(f"  ✓ like 后 cache 立即生效\n")

    except AssertionError as e:
        print(f"\n❌ 失败: {e}")
        failed = True
    except Exception as e:  # noqa: BLE001
        print(f"\n❌ 异常: {type(e).__name__}: {e}")
        failed = True
    finally:
        # 还原 spotipy
        auth_mod.get_spotify_client = original_get_client  # type: ignore[assignment]
        # 清理
        print("清理测试数据...")
        _cleanup([tid_a, tid_b, tid_c])

    if failed:
        return 1
    print("全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())

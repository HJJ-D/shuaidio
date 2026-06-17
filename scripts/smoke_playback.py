"""Phase 4.2c Step 3 + Phase 6.4 Round 2 端到端烟雾测试。

Round 2 改动后，agent play_song / skip **不再** finalize 上一首 — play_history
由前端 SDK 通过 POST /api/events/play 写入。本测试验证新的协议:
    1. play_song(A) → 调 start_play，set_now_playing(A)；play_history 不写
    2. play_song(B) → 同上；旧的 _now=A 被移到 pending
    3. POST /api/events/play(A) → pop_pending_for_track(A) 拿到 A 的 source/vibe
       → play_history 写入 A 的归因
    4. pause / resume 不动 meta 也不写 play_history
    5. skip 仅触发 next；后续 SDK push 才写
    6. no_active_device 友好返回

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_playback.py
"""

from __future__ import annotations

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent.playback_state import (
    clear_now_playing,
    get_now_playing,
    pop_pending_for_track,
)
from src.agent.state_context import reset_current_state, set_current_state
from src.db.connection import conn_ctx

# ---- 真实模块（待会 monkeypatch Spotify 部分）----
from src.services.spotify import playback as sp_playback
from src.agent import tools as agent_tools
from src.api.routes.events import router as events_router


# ---------------------------------------------------------------------------
# Fake Spotify
# ---------------------------------------------------------------------------
class FakeSpotifyState:
    def __init__(self):
        self.no_device = False
        self.actions_log: list[str] = []


_fake = FakeSpotifyState()


async def fake_start_play(track_id=None, position_ms=0, device_id=None):
    if _fake.no_device:
        return False, "no_active_device"
    _fake.actions_log.append(f"start_play(track={track_id})")
    return True, ""


async def fake_pause_playback(device_id=None):
    if _fake.no_device:
        return False, "no_active_device"
    _fake.actions_log.append("pause")
    return True, ""


async def fake_skip_to_next(device_id=None):
    if _fake.no_device:
        return False, "no_active_device"
    _fake.actions_log.append("skip")
    return True, ""


sp_playback.start_play = fake_start_play
sp_playback.pause_playback = fake_pause_playback
sp_playback.skip_to_next = fake_skip_to_next


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------
def _pick_two_tracks() -> tuple[str, str]:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT track_id FROM tracks WHERE excluded = FALSE LIMIT 2;")
        rows = cur.fetchall()
    return rows[0][0], rows[1][0]


def _count_play_history(track_id: str) -> int:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM play_history WHERE track_id = %s;", (track_id,))
        return cur.fetchone()[0]


def _get_last_play_history(track_id: str) -> dict | None:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, track_id, played_ms, duration_ms, source, vibe_query, completion_ratio
            FROM play_history WHERE track_id = %s
            ORDER BY id DESC LIMIT 1;
            """,
            (track_id,),
        )
        row = cur.fetchone()
    if not row:
        return None
    keys = ["id", "track_id", "played_ms", "duration_ms", "source", "vibe_query", "completion_ratio"]
    return dict(zip(keys, row))


def _cleanup(track_ids: list[str]) -> None:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM play_history WHERE track_id = ANY(%s) AND created_at > NOW() - INTERVAL '5 minutes';",
            (track_ids,),
        )


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
async def main() -> int:
    tid_a, tid_b = _pick_two_tracks()
    print(f"用 track_a={tid_a}, track_b={tid_b}\n")
    _cleanup([tid_a, tid_b])
    clear_now_playing()
    # 也清掉 pending 残留
    pop_pending_for_track(tid_a)
    pop_pending_for_track(tid_b)

    # Events 路由用真实的 — 模拟前端 SDK 调用
    app = FastAPI()
    app.include_router(events_router, prefix="/api")
    client = TestClient(app)

    # ----- 用例 1: play_song(A) → set_now_playing，play_history 不写 -----
    print("--- 用例 1: play_song(A) 仅设 meta，不写 play_history ---")
    state_with_search = {
        "messages": [
            HumanMessage(content="想听点雨天的歌"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_by_vibe", "args": {"query": "rainy day melancholy"}, "id": "tc1"},
                ],
            ),
            ToolMessage(
                name="search_by_vibe",
                tool_call_id="tc1",
                content=f"[0.83] Artist — Song  (id={tid_a})",
            ),
        ],
    }
    token = set_current_state(state_with_search)
    try:
        before_a = _count_play_history(tid_a)
        result = await agent_tools.play_song.ainvoke({"track_id": tid_a})
        print(f"  返回: {result}")
        after_a = _count_play_history(tid_a)
        assert after_a == before_a, "play_song 不应再直接写 play_history"
        meta = get_now_playing()
        assert meta is not None and meta.track_id == tid_a
        assert meta.source == "liked_songs"
        assert meta.vibe_query == "rainy day melancholy"
        print(f"  ✓ play_history 未直接写入；_now=A (source={meta.source}, vibe={meta.vibe_query!r})\n")
    finally:
        reset_current_state(token)

    # ----- 用例 2: play_song(B) → 旧的 A meta 进 pending，play_history 仍不写 -----
    print("--- 用例 2: play_song(B) 把 A 移到 pending；play_history 仍未写 ---")
    state_with_recommend = {
        "messages": [
            HumanMessage(content="放点像 Bon Iver 的"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "recommend_like", "args": {"reference": "Bon Iver", "vibe": "warmer"}, "id": "tc2"},
                ],
            ),
            ToolMessage(
                name="recommend_like",
                tool_call_id="tc2",
                content=f"[0.71] X — Y  (id={tid_b}, new=true)",
            ),
        ],
    }
    token = set_current_state(state_with_recommend)
    try:
        before_a = _count_play_history(tid_a)
        before_b = _count_play_history(tid_b)
        result = await agent_tools.play_song.ainvoke({"track_id": tid_b})
        print(f"  返回: {result}")
        after_a = _count_play_history(tid_a)
        after_b = _count_play_history(tid_b)
        assert after_a == before_a and after_b == before_b, "play_song 不应直接写 play_history"
        meta = get_now_playing()
        assert meta is not None and meta.track_id == tid_b
        assert meta.source == "recommendation"
        print(f"  ✓ play_history 未写；_now=B (source=recommendation)；A 已进 pending\n")
    finally:
        reset_current_state(token)

    # ----- 用例 3: POST /api/events/play(A) → 从 pending pop 出 A 的 source -----
    print("--- 用例 3: 模拟 SDK push POST /api/events/play(A) → 从 pending 取出 A 归因 ---")
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "track_id": tid_a,
        "started_at": now,
        "played_ms": 30_000,
        "duration_ms": 240_000,
        # 不传 source / vibe_query，让后端从 pending 解析
    }
    r = client.post("/api/events/play", json=payload)
    print(f"  HTTP {r.status_code}, body={r.json()}")
    assert r.status_code == 201
    resp = r.json()
    assert resp["resolved_source"] == "liked_songs", f"应从 pending 取 A 的 source: {resp['resolved_source']}"
    assert resp["resolved_vibe_query"] == "rainy day melancholy"
    hist = _get_last_play_history(tid_a)
    assert hist is not None and hist["played_ms"] == 30_000
    assert abs(hist["completion_ratio"] - 30_000 / 240_000) < 1e-4
    print(f"  ✓ A 写入 play_history: source={hist['source']}, vibe={hist['vibe_query']!r}, ratio={hist['completion_ratio']:.3f}")
    # pending 应已消费
    assert pop_pending_for_track(tid_a) is None, "pop_pending 应已消费 pending"
    print(f"  ✓ pending 已被消费\n")

    # ----- 用例 4: 再 POST /api/events/play(B) → pending 空 → 用 _now=B 的 source -----
    print("--- 用例 4: SDK push POST /api/events/play(B) → 从 _now 取 B 归因 ---")
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "track_id": tid_b,
        "started_at": now,
        "played_ms": 90_000,
        "duration_ms": 240_000,
    }
    r = client.post("/api/events/play", json=payload)
    assert r.status_code == 201
    resp = r.json()
    assert resp["resolved_source"] == "recommendation"
    assert "Bon Iver" in (resp["resolved_vibe_query"] or "")
    hist = _get_last_play_history(tid_b)
    assert hist["played_ms"] == 90_000
    print(f"  ✓ B 写入 play_history: source={hist['source']}, vibe={hist['vibe_query']!r}\n")

    # ----- 用例 5: pause() / skip() 不写 play_history -----
    print("--- 用例 5: pause / skip 工具不再直接写 play_history ---")
    before_b = _count_play_history(tid_b)
    await agent_tools.pause.ainvoke({})
    await agent_tools.skip.ainvoke({})
    after_b = _count_play_history(tid_b)
    assert after_b == before_b, "pause/skip 不应直接写"
    print(f"  ✓ pause/skip 调用后 play_history 未增加（等 SDK push 来写）\n")

    # ----- 用例 6: no_active_device 友好返回 -----
    print("--- 用例 6: 无 active device → 友好提示 ---")
    _fake.no_device = True
    result = await agent_tools.play_song.ainvoke({"track_id": tid_a})
    print(f"  返回: {result[:60]}...")
    assert "active" in result or "设备" in result
    print(f"  ✓ 错误信息合理\n")
    _fake.no_device = False

    # ----- 用例 7: 自然结束场景（meta 仍是上一首，pending 空）-----
    print("--- 用例 7: 自然结束 — 假设 X 在播完没经过 agent 切歌 ---")
    # 先模拟某首 X 已经 in _now
    from src.agent.playback_state import NowPlayingMeta, set_now_playing
    tid_x, _ = _pick_two_tracks()
    # 用 tid_a 当 X 也行；先清干净
    _cleanup([tid_a, tid_b])
    clear_now_playing()
    set_now_playing(NowPlayingMeta(track_id=tid_a, source="liked_songs", vibe_query="evening relax"))
    # SDK 检测 paused + position>=duration*0.95 → POST
    payload = {
        "track_id": tid_a,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "played_ms": 240_000,
        "duration_ms": 240_000,
    }
    r = client.post("/api/events/play", json=payload)
    assert r.status_code == 201
    resp = r.json()
    assert resp["resolved_source"] == "liked_songs"
    assert resp["resolved_vibe_query"] == "evening relax"
    print(f"  ✓ 自然结束写入: source={resp['resolved_source']}, vibe={resp['resolved_vibe_query']!r}")
    # _now 仍保留（自然结束后未必切歌；下一轮 SDK push 或重新 set_now_playing 接管）
    assert get_now_playing() is not None and get_now_playing().track_id == tid_a
    print(f"  ✓ _now 未被消费（resolve_meta_for_track 对 _now 是只读 + 不清空）\n")

    # ----- 清理 -----
    print("清理测试数据...")
    _cleanup([tid_a, tid_b])
    clear_now_playing()
    print("全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

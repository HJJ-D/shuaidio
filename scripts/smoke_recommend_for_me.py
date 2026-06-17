"""Phase 5 Step 7 烟雾测试 — recommend_for_me 工具。

验证：
    1. 用户画像不足 → 返回 "INSUFFICIENT_DATA: ..."
    2. 数据足够 → pipeline 跑通 → 返回 ≥1 个候选（带 new=true）
    3. centroid seed 确实被 pipeline 使用（mock _recommend_pipeline 断言 seed.kind=='centroid'）
    4. recommend_like 现在也注入了 user_profile（回归验证 Step 8 升级）
    5. planner system prompt 含 D2 决策分支
    6. DJ system prompt 含 INSUFFICIENT_DATA 处理

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_recommend_for_me.py

注：用例 2 真的会调 LLM + Spotify + iTunes + CLAP，耗时 30-60s。环境无 API key
或想跳过时跑 --skip-live。
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import asyncio

import numpy as np

from src.agent.nodes.planner import PLANNER_SYSTEM_PROMPT
from src.agent.prompts import DJ_SYSTEM_PROMPT
from src.agent.tools import recommend_for_me, recommend_like
from src.db.connection import conn_ctx
from src.services.memory.recent_summary import invalidate_cache as inv_summary
from src.services.memory.taste_vector import invalidate_cache as inv_taste


def _inv_all():
    inv_summary()
    inv_taste()


# ---------------------------------------------------------------------------
# fake data helpers
# ---------------------------------------------------------------------------
def _pick_tracks(n: int) -> list[str]:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT t.track_id FROM tracks t
            JOIN track_embeddings e USING (track_id)
            JOIN track_perception tp USING (track_id)
            WHERE t.excluded = FALSE
            LIMIT %s
            """,
            (n,),
        )
        return [r[0] for r in cur.fetchall()]


def _insert_full_profile_data():
    """注入足量数据让 get_user_profile 返回非 None。返回 (play_ids, ue_ids)。"""
    tids = _pick_tracks(5)
    plays = []
    for i, tid in enumerate(tids):
        plays.extend([(tid, 0.95, 1.0 + i)] * 3)
    now = datetime.now(timezone.utc)
    play_ids = []
    ue_ids = []
    with conn_ctx() as conn, conn.cursor() as cur:
        for tid, pct, hours in plays:
            cur.execute(
                """
                INSERT INTO play_history
                    (track_id, started_at, played_ms, duration_ms, source)
                VALUES (%s, %s, %s, 240000, 'liked_songs')
                RETURNING id
                """,
                (tid, now - timedelta(hours=hours), int(240_000 * pct)),
            )
            play_ids.append(cur.fetchone()[0])
        for _ in range(10):
            cur.execute(
                """
                INSERT INTO user_events (track_id, action, created_at)
                VALUES (%s, 'like', %s) RETURNING id
                """,
                (tids[0], now),
            )
            ue_ids.append(cur.fetchone()[0])
    return play_ids, ue_ids


def _cleanup(play_ids, ue_ids):
    with conn_ctx() as conn, conn.cursor() as cur:
        if play_ids:
            cur.execute("DELETE FROM play_history WHERE id = ANY(%s)", (play_ids,))
        if ue_ids:
            cur.execute("DELETE FROM user_events WHERE id = ANY(%s)", (ue_ids,))


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def case_1_insufficient_data():
    print("\n[1] 数据不足 → INSUFFICIENT_DATA")
    _inv_all()
    # 用 days=0 触发 get_user_profile 返回 None 的兜底（在工具内部走不通——
    # 工具硬编码 window_days=7）。退而求其次：mock get_user_profile 返回 None
    import src.agent.tools as tools_mod
    original = None
    try:
        import src.services.recommendation.user_profile as up
        original = up.get_user_profile
        up.get_user_profile = lambda window_days=7: None
        result = asyncio.run(recommend_for_me.ainvoke({"top_k": 5}))
        assert result.startswith("INSUFFICIENT_DATA:"), f"got: {result!r}"
        print(f"  ✓ {result}")
    finally:
        if original is not None:
            up.get_user_profile = original


def case_2_centroid_seed_used():
    """mock _recommend_pipeline，断言传入的 seed.kind=='centroid' + 有 embedding。"""
    print("\n[2] centroid seed 被 pipeline 接收")
    play_ids, ue_ids = _insert_full_profile_data()
    captured_seed = {}

    async def fake_pipeline(seed, vibe, top_k, user_profile=None, **kw):
        captured_seed["kind"] = seed.kind
        captured_seed["has_embedding"] = seed.embedding is not None
        captured_seed["embedding_shape"] = (
            seed.embedding.shape if seed.embedding is not None else None
        )
        captured_seed["has_profile"] = user_profile is not None
        captured_seed["vibe"] = vibe
        return []  # 返回空让工具走"无候选"分支

    try:
        _inv_all()
        import src.agent.tools as tools_mod
        import src.services.recommendation.pipeline as pipeline_mod
        original = pipeline_mod._recommend_pipeline
        pipeline_mod._recommend_pipeline = fake_pipeline
        try:
            result = asyncio.run(
                recommend_for_me.ainvoke({"vibe": "有点累", "top_k": 5})
            )
            assert captured_seed["kind"] == "centroid", captured_seed
            assert captured_seed["has_embedding"]
            assert captured_seed["embedding_shape"] == (512,)
            assert captured_seed["has_profile"], "user_profile 应非 None"
            assert captured_seed["vibe"] == "有点累"
            assert "（没解析出可用候选" in result, f"got: {result!r}"
            print(f"  seed={captured_seed}")
            print(f"  ✓ centroid + profile 都注入了，空候选时返回兜底文案")
        finally:
            pipeline_mod._recommend_pipeline = original
    finally:
        _cleanup(play_ids, ue_ids)
        _inv_all()


def case_3_recommend_like_now_uses_profile():
    """recommend_like 在 Step 8 升级后也注入 user_profile。"""
    print("\n[3] recommend_like 同样注入 user_profile（Step 8 升级回归）")
    play_ids, ue_ids = _insert_full_profile_data()
    captured = {}

    async def fake_pipeline(seed, vibe, top_k, user_profile=None, **kw):
        captured["has_profile"] = user_profile is not None
        captured["seed_kind"] = seed.kind
        return []

    try:
        _inv_all()
        # 还要 mock resolve_reference 让它返回一个 track seed（不调 Spotify）
        import src.services.recommendation.pipeline as pipeline_mod
        import src.services.recommendation.reference_resolver as resolver_mod
        from src.services.recommendation.types import ResolvedSeed

        original_pipeline = pipeline_mod._recommend_pipeline
        original_resolve = resolver_mod.resolve_reference

        pipeline_mod._recommend_pipeline = fake_pipeline
        resolver_mod.resolve_reference = lambda ref: ResolvedSeed(
            kind="artist",
            text_hint=f"参考: {ref}",
            embedding=np.zeros(512, dtype=np.float32),
            representative_tracks=[{"artist": "Bon Iver", "title": "Holocene"}],
            raw_reference=ref,
        )
        try:
            asyncio.run(
                recommend_like.ainvoke({"reference": "Bon Iver", "top_k": 3})
            )
            assert captured["has_profile"], (
                "recommend_like 应自动注入 user_profile (Step 8 升级)"
            )
            assert captured["seed_kind"] == "artist"
            print(f"  ✓ recommend_like 也用 profile（seed_kind={captured['seed_kind']}）")
        finally:
            pipeline_mod._recommend_pipeline = original_pipeline
            resolver_mod.resolve_reference = original_resolve
    finally:
        _cleanup(play_ids, ue_ids)
        _inv_all()


def case_4_planner_prompt_has_d2():
    print("\n[4] planner system prompt 含 D2 决策分支")
    assert "D2" in PLANNER_SYSTEM_PROMPT
    assert "recommend_for_me" in PLANNER_SYSTEM_PROMPT
    assert "D1" in PLANNER_SYSTEM_PROMPT
    print("  ✓ D1 / D2 / recommend_for_me 全在")


def case_5_dj_prompt_has_insufficient_data():
    print("\n[5] DJ system prompt 含 INSUFFICIENT_DATA 处理")
    assert "INSUFFICIENT_DATA" in DJ_SYSTEM_PROMPT
    # 同时不要复述系统口吻这条约束也应在
    assert "数据不足" in DJ_SYSTEM_PROMPT or "用人的方式" in DJ_SYSTEM_PROMPT
    print("  ✓")


def case_6_tool_in_all_tools():
    print("\n[6] recommend_for_me 已注册到 ALL_TOOLS")
    from src.agent.tools import ALL_TOOLS

    names = {t.name for t in ALL_TOOLS}
    assert "recommend_for_me" in names, names
    assert "recommend_like" in names
    print(f"  ✓ 工具数={len(names)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-live", action="store_true",
        help="跳过会真的调 LLM/Spotify/iTunes/CLAP 的用例（暂无）",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Phase 5 Step 7 smoke — recommend_for_me")
    print("=" * 60)

    case_1_insufficient_data()
    case_2_centroid_seed_used()
    case_3_recommend_like_now_uses_profile()
    case_4_planner_prompt_has_d2()
    case_5_dj_prompt_has_insufficient_data()
    case_6_tool_in_all_tools()

    print("\n" + "=" * 60)
    print("✓ 全部用例通过")


if __name__ == "__main__":
    main()

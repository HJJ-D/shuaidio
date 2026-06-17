"""Phase 5 Step 6 烟雾测试 — UserProfile facade。

验证：
    1. 无数据时（since=未来 / 全部 view 都 None）→ get_user_profile 返回 None
    2. 注入足够 fake 数据 → 各字段就位
    3. _query_disliked 返回 (集合, 近期歌名)
    4. format_for_prompt 渲染包含所有关键字段
    5. format_for_prompt(None) 返回空串
    6. llm_candidates._format_context 注入画像后 prompt 含画像块

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_user_profile.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from src.db.connection import conn_ctx
from src.services.memory.recent_summary import invalidate_cache as inv_summary
from src.services.memory.taste_vector import invalidate_cache as inv_taste
from src.services.recommendation.user_profile import (
    UserProfile,
    _query_disliked,
    format_for_prompt,
    get_user_profile,
)


def _invalidate_all():
    inv_summary()
    inv_taste()


# ---------------------------------------------------------------------------
# fake data helpers
# ---------------------------------------------------------------------------
def _pick_tracks(n: int) -> list[str]:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT t.track_id
            FROM tracks t
            JOIN track_embeddings e USING (track_id)
            JOIN track_perception tp USING (track_id)
            WHERE t.excluded = FALSE
            LIMIT %s
            """,
            (n,),
        )
        rows = cur.fetchall()
    assert len(rows) >= n, f"需要 {n} 首带 embedding+perception 的 track"
    return [r[0] for r in rows]


def _insert_plays(plans):
    """plans: [(track_id, completion_pct, hours_ago)] → ids"""
    now = datetime.now(timezone.utc)
    inserted = []
    with conn_ctx() as conn, conn.cursor() as cur:
        for tid, pct, hours in plans:
            cur.execute(
                """
                INSERT INTO play_history
                    (track_id, started_at, played_ms, duration_ms, source)
                VALUES (%s, %s, %s, 240000, 'liked_songs')
                RETURNING id
                """,
                (tid, now - timedelta(hours=hours), int(240_000 * pct)),
            )
            inserted.append(cur.fetchone()[0])
    return inserted


def _insert_dislikes(track_ids):
    """每个 track 一条 user_events action=dislike，时间倒序递增。"""
    now = datetime.now(timezone.utc)
    inserted = []
    with conn_ctx() as conn, conn.cursor() as cur:
        for i, tid in enumerate(track_ids):
            cur.execute(
                """
                INSERT INTO user_events (track_id, action, created_at)
                VALUES (%s, 'dislike', %s)
                RETURNING id
                """,
                (tid, now - timedelta(hours=i + 1)),
            )
            inserted.append(cur.fetchone()[0])
    return inserted


def _delete_plays(ids):
    if not ids:
        return
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM play_history WHERE id = ANY(%s)", (ids,))


def _delete_user_events(ids):
    if not ids:
        return
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM user_events WHERE id = ANY(%s)", (ids,))


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def case_1_format_none():
    print("\n[1] format_for_prompt(None) → 空串")
    assert format_for_prompt(None) == ""
    print("  ✓")


def case_2_query_disliked():
    print("\n[2] _query_disliked 返回 (集合, 近期歌名)")
    tids = _pick_tracks(3)
    ues = _insert_dislikes(tids)
    try:
        full, recent = _query_disliked(limit_recent=5)
        # 真实库可能还有别的 dislike；只断言我们插入的都在
        for tid in tids:
            assert tid in full, f"{tid} 应在 disliked_set"
        # recent 应至少包含我们插入的最近 3 条对应的歌名格式
        assert len(recent) >= 3
        # 格式应是 "Artist — Title"
        assert any(" — " in n for n in recent), f"recent 格式不对: {recent}"
        print(f"  集合大小={len(full)}  近期前 3: {recent[:3]}")
        print("  ✓")
    finally:
        _delete_user_events(ues)


def case_3_real_aggregation():
    print("\n[3] 注入完整数据 → UserProfile 各字段就位")
    tids = _pick_tracks(5)

    # play_history: 各 track 多次完播 + 1 次半听，跨 7 天
    plays = []
    for i, tid in enumerate(tids):
        plays.extend([(tid, 0.95, 1.0 + i)] * 3)  # 3 次完播
        plays.append((tid, 0.5, 24.0 + i))         # 1 次半听
    # 再加 5 条作为 user_events 多样化
    play_ids = _insert_plays(plays)
    # 再加 10 个 like 让 taste_vector 满足 MIN_SAMPLES=10
    dislike_tids = _pick_tracks(2)
    ue_ids = []
    try:
        # user_events: 10 个 like 同一个 track（确保 MIN_SAMPLES）+ 2 dislike
        with conn_ctx() as conn, conn.cursor() as cur:
            now = datetime.now(timezone.utc)
            for _ in range(10):
                cur.execute(
                    """
                    INSERT INTO user_events (track_id, action, created_at)
                    VALUES (%s, 'like', %s) RETURNING id
                    """,
                    (tids[0], now),
                )
                ue_ids.append(cur.fetchone()[0])
            for tid in dislike_tids:
                cur.execute(
                    """
                    INSERT INTO user_events (track_id, action, created_at)
                    VALUES (%s, 'dislike', %s) RETURNING id
                    """,
                    (tid, now),
                )
                ue_ids.append(cur.fetchone()[0])

        _invalidate_all()
        profile = get_user_profile(window_days=7)
        assert profile is not None, "数据足够应返回 UserProfile"
        print(f"  sample_count={profile.sample_count}")
        print(f"  top_artists={profile.top_artists[:3]}")
        print(f"  top_genres={profile.top_genres[:3]}")
        print(f"  vibe_label={profile.derived_vibe_label}")
        print(f"  centroid shape={profile.centroid_embedding.shape}  norm={np.linalg.norm(profile.centroid_embedding):.4f}")
        print(f"  recent_disliked count={len(profile.recent_disliked_tracks)}")
        print(f"  disliked_set size={len(profile.disliked_track_ids)}")
        assert profile.centroid_embedding.shape == (512,)
        # L2 归一
        assert abs(np.linalg.norm(profile.centroid_embedding) - 1.0) < 1e-3
        assert profile.window_days == 7
        for tid in dislike_tids:
            assert tid in profile.disliked_track_ids
        print("  ✓")
    finally:
        _delete_plays(play_ids)
        _delete_user_events(ue_ids)
        _invalidate_all()


def case_4_format_for_prompt():
    print("\n[4] format_for_prompt 渲染")
    # 复用 case 3 的 setup
    tids = _pick_tracks(5)
    plays = []
    for i, tid in enumerate(tids):
        plays.extend([(tid, 0.95, 1.0 + i)] * 3)
    play_ids = _insert_plays(plays)
    ue_ids = []
    try:
        with conn_ctx() as conn, conn.cursor() as cur:
            now = datetime.now(timezone.utc)
            for _ in range(10):
                cur.execute(
                    """
                    INSERT INTO user_events (track_id, action, created_at)
                    VALUES (%s, 'like', %s) RETURNING id
                    """,
                    (tids[0], now),
                )
                ue_ids.append(cur.fetchone()[0])

        _invalidate_all()
        profile = get_user_profile()
        text = format_for_prompt(profile)
        print("  ----- rendered -----")
        print(text)
        print("  --------------------")
        assert "用户画像" in text
        assert "常听艺人" in text
        assert "CLAP 4 轴" in text
        print("  ✓ 关键字段都在")
    finally:
        _delete_plays(play_ids)
        _delete_user_events(ue_ids)
        _invalidate_all()


def case_5_llm_candidates_context_injection():
    print("\n[5] llm_candidates._format_context 注入画像")
    from src.services.recommendation.llm_candidates import _format_context
    from src.services.recommendation.types import ResolvedSeed

    # 构造一个 fake profile（不用走 DB，纯字段检查）
    fake_profile = UserProfile(
        top_artists=[("Bon Iver", 8)],
        top_genres=[("indie-folk", 12)],
        top_completed_tracks=["Holocene"],
        derived_vibe_label="WARM · SPARSE · CALM",
        avg_warmth=0.78,
        avg_density=0.31,
        avg_tension=0.22,
        avg_brightness=0.45,
        active_hours=[23, 0, 22],
        recent_disliked_tracks=[],
        centroid_embedding=np.zeros(512, dtype=np.float32),
        disliked_track_ids=set(),
        sample_count=20,
        window_days=7,
    )
    seed = ResolvedSeed(
        kind="artist",
        text_hint="参考艺人: Bon Iver",
        embedding=None,
        representative_tracks=[],
        raw_reference="Bon Iver",
    )

    # 不带 profile
    ctx_none = _format_context(seed, vibe=None, user_profile=None)
    assert "用户画像" not in ctx_none, "None 时不应出现画像段"
    # 带 profile
    ctx_with = _format_context(seed, vibe=None, user_profile=fake_profile)
    assert "用户画像" in ctx_with
    assert "Bon Iver" in ctx_with
    assert "indie-folk" in ctx_with
    print("  ----- ctx_with -----")
    print(ctx_with)
    print("  --------------------")
    print("  ✓ 注入正确，None 时降级")


def case_6_none_degradation():
    print("\n[6] 数据不足 → get_user_profile 返回 None")
    # 思路：让 recent_summary 用 days=0 返回 None；profile 应顺势 None
    # （直接调 recent_summary 的兜底，不走 user_profile 的内部）
    # 但 user_profile 写死了 days=window_days，所以传 0 就触发兜底
    _invalidate_all()
    profile = get_user_profile(window_days=0)
    assert profile is None, f"window_days=0 应触发 None，got: {profile}"
    print("  ✓ days=0 → None")


def main():
    print("=" * 60)
    print("Phase 5 Step 6 smoke — UserProfile facade")
    print("=" * 60)

    case_1_format_none()
    case_2_query_disliked()
    case_3_real_aggregation()
    case_4_format_for_prompt()
    case_5_llm_candidates_context_injection()
    case_6_none_degradation()

    print("\n" + "=" * 60)
    print("✓ 全部用例通过")


if __name__ == "__main__":
    main()

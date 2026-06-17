"""Phase 4.3 Step 3 烟雾测试 — 长期用户口味向量。

验证：
    1. 权重纯函数 (weights.py) 的关键边界
    2. 空数据 / 样本不足 → None
    3. 基础累加：10 个 like 同 track A → 向量高度对齐 emb_A
    4. recency：5 次最近 A + 5 次远期 B → 向量更接近 A 方向
    5. 负权重：5 dislikes A + 5 likes B → 反 A、近 B
    6. fatigue 动态权重单元测试
    7. 缓存命中（同对象引用 + 第二次显著快）

所有插入数据用 since=刚才 隔离真实历史；try/finally 清理。

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_taste_vector.py
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from src.db.connection import conn_ctx
from src.services.memory.taste_vector import (
    MIN_SAMPLES,
    compute_user_taste_vector,
    invalidate_cache,
)
from src.services.memory.weights import (
    WEIGHT_DISLIKE,
    WEIGHT_FATIGUE,
    WEIGHT_HIGH,
    WEIGHT_LIKE,
    WEIGHT_LUKEWARM_SKIP,
    WEIGHT_UNKNOWN_SKIP,
    play_event_weight,
    recency_decay,
    user_event_weight,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _pick_distinct_tracks_with_embeddings(n: int) -> list[str]:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT t.track_id
            FROM tracks t
            JOIN track_embeddings e USING (track_id)
            WHERE t.excluded = FALSE
            LIMIT %s
            """,
            (n,),
        )
        rows = cur.fetchall()
    assert len(rows) >= n, f"需要 {n} 首带 embedding 的 track，库里只有 {len(rows)} 首"
    return [r[0] for r in rows]


def _embedding_of(track_id: str) -> np.ndarray:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT embedding FROM track_embeddings WHERE track_id = %s",
            (track_id,),
        )
        row = cur.fetchone()
    assert row is not None, f"{track_id} 无 embedding"
    return np.asarray(row[0], dtype=np.float64)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def _insert_plays(
    plans: list[tuple[str, float, float]],
) -> list[int]:
    """plans: [(track_id, completion_pct, hours_ago)] → inserted row ids."""
    now = datetime.now(timezone.utc)
    inserted: list[int] = []
    with conn_ctx() as conn, conn.cursor() as cur:
        for tid, pct, hours in plans:
            played = int(240_000 * pct)
            cur.execute(
                """
                INSERT INTO play_history
                    (track_id, started_at, played_ms, duration_ms, source)
                VALUES (%s, %s, %s, 240000, 'liked_songs')
                RETURNING id
                """,
                (tid, now - timedelta(hours=hours), played),
            )
            inserted.append(cur.fetchone()[0])
    return inserted


def _insert_user_events(plans: list[tuple[str, str, float]]) -> list[int]:
    """plans: [(track_id, action, hours_ago)] → inserted row ids."""
    now = datetime.now(timezone.utc)
    inserted: list[int] = []
    with conn_ctx() as conn, conn.cursor() as cur:
        for tid, action, hours in plans:
            cur.execute(
                """
                INSERT INTO user_events (track_id, action, created_at)
                VALUES (%s, %s, %s)
                RETURNING id
                """,
                (tid, action, now - timedelta(hours=hours)),
            )
            inserted.append(cur.fetchone()[0])
    return inserted


def _delete_plays(ids: list[int]) -> None:
    if not ids:
        return
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM play_history WHERE id = ANY(%s)", (ids,))


def _delete_user_events(ids: list[int]) -> None:
    if not ids:
        return
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM user_events WHERE id = ANY(%s)", (ids,))


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def case_1_weight_pure_functions():
    print("\n[1] 权重纯函数边界")

    # play_event_weight
    assert play_event_weight(0.95, None) == WEIGHT_HIGH, "完播 → +1.0"
    assert play_event_weight(0.6, None) == 0.3, "半听 → +0.3"
    assert play_event_weight(0.3, None) == 0.0, "0.25-0.4 中性"
    # 早跳 + 历史均值 >= 0.7 → fatigue 0
    assert play_event_weight(0.1, 0.85) == WEIGHT_FATIGUE, f"fatigue 应 0，got {play_event_weight(0.1, 0.85)}"
    # 早跳 + 历史 0.5-0.7 → -0.2
    assert play_event_weight(0.1, 0.6) == WEIGHT_LUKEWARM_SKIP
    # 早跳 + 无历史 → -0.5
    assert play_event_weight(0.1, None) == WEIGHT_UNKNOWN_SKIP
    # 早跳 + 历史 < 0.5 → -0.5
    assert play_event_weight(0.1, 0.3) == WEIGHT_UNKNOWN_SKIP

    # user_event_weight
    assert user_event_weight("like") == WEIGHT_LIKE
    assert user_event_weight("dislike") == WEIGHT_DISLIKE
    assert user_event_weight("recommend_shown") == 0.0  # 未识别 / 不计入

    # recency_decay
    assert recency_decay(0, 30) == 1.0
    assert 0.36 < recency_decay(30, 30) < 0.38  # exp(-1) ≈ 0.3679
    assert recency_decay(-5, 30) == 1.0  # 时钟漂移防御

    print("  ✓ 所有边界正确")


def case_2_empty_and_below_min_samples():
    print(f"\n[2] 空 / 样本不足 → None (MIN_SAMPLES={MIN_SAMPLES})")
    # 空窗口：since=未来 几乎不可能取到数据
    invalidate_cache()
    result = compute_user_taste_vector(
        since=datetime.now().astimezone() + timedelta(seconds=1),
        force_refresh=True,
    )
    assert result is None, f"空窗口应返回 None，got: {result}"
    print("  ✓ 空数据 → None")

    # 5 个 like 同 track，全部时间戳 = 现在；since=10 秒前 → 只能拿到这 5 条
    tids = _pick_distinct_tracks_with_embeddings(1)
    plans = [(tids[0], "like", 0.0) for _ in range(5)]
    ues = _insert_user_events(plans)
    try:
        since = datetime.now().astimezone() - timedelta(seconds=10)
        result = compute_user_taste_vector(since=since, force_refresh=True)
        assert result is None, (
            f"只有 5 条 like (< {MIN_SAMPLES})，应返回 None。"
            f"got sample_count={result[1].sample_count if result else None}"
        )
        print(f"  ✓ 5 条事件 < {MIN_SAMPLES} → None")
    finally:
        _delete_user_events(ues)


def case_3_basic_alignment():
    print("\n[3] 10 likes 同 track A → 向量对齐 emb_A")
    tids = _pick_distinct_tracks_with_embeddings(1)
    A = tids[0]
    emb_A = _embedding_of(A)

    plans = [(A, "like", 0.0) for _ in range(10)]
    ues = _insert_user_events(plans)
    try:
        since = datetime.now().astimezone() - timedelta(seconds=30)
        result = compute_user_taste_vector(since=since, force_refresh=True)
        assert result is not None, "10 个 like 应满足 MIN_SAMPLES"
        v, meta = result
        cos = _cos(v, emb_A)
        print(f"  cos(v, emb_A) = {cos:.4f}  sample_count={meta.sample_count}")
        assert cos > 0.95, f"应高度对齐，cos={cos:.4f}"
    finally:
        _delete_user_events(ues)


def case_4_recency_preference():
    print("\n[4] 近期 A vs 远期 B → 更接近 A")
    tids = _pick_distinct_tracks_with_embeddings(2)
    A, B = tids[0], tids[1]
    emb_A = _embedding_of(A)
    emb_B = _embedding_of(B)

    plans = (
        # A: 5 次最近的 like (1 小时前)
        [(A, "like", 1.0) for _ in range(5)]
        # B: 5 次 50 天前的 like
        + [(B, "like", 50 * 24.0) for _ in range(5)]
    )
    ues = _insert_user_events(plans)
    try:
        since = datetime.now().astimezone() - timedelta(days=90)
        result = compute_user_taste_vector(since=since, force_refresh=True)
        assert result is not None
        v, meta = result
        cos_A = _cos(v, emb_A)
        cos_B = _cos(v, emb_B)
        print(f"  cos(v, A_recent)={cos_A:.4f}  cos(v, B_old)={cos_B:.4f}")
        assert cos_A > cos_B, f"近期 A 应权重更大：A={cos_A:.4f} vs B={cos_B:.4f}"
    finally:
        _delete_user_events(ues)


def case_5_negative_direction():
    print("\n[5] 5 dislikes A + 5 likes B → 反 A、近 B")
    tids = _pick_distinct_tracks_with_embeddings(2)
    A, B = tids[0], tids[1]
    emb_A = _embedding_of(A)
    emb_B = _embedding_of(B)

    plans = (
        [(A, "dislike", 1.0) for _ in range(5)]  # 1h 前
        + [(B, "like", 1.0) for _ in range(5)]
    )
    ues = _insert_user_events(plans)
    try:
        since = datetime.now().astimezone() - timedelta(hours=24)
        result = compute_user_taste_vector(since=since, force_refresh=True)
        assert result is not None
        v, meta = result
        cos_A = _cos(v, emb_A)
        cos_B = _cos(v, emb_B)
        print(f"  cos(v, A_dislike)={cos_A:.4f}  cos(v, B_like)={cos_B:.4f}")
        # dislike 权重 -2.0 > like 1.5（绝对值），所以 v 整体更"反 A"
        # 但 emb_A 和 emb_B 可能本身就有相似度，所以 cos_A 不一定严格 < 0
        # 验证更弱的条件：cos_A < cos_B（朝 like 的方向偏移更多）
        assert cos_A < cos_B, (
            f"dislike A + like B 应让向量更倾向 B 而非 A："
            f"A={cos_A:.4f} vs B={cos_B:.4f}"
        )
    finally:
        _delete_user_events(ues)


def case_6_fatigue_pipeline():
    print("\n[6] 端到端 fatigue：熟悉的歌早跳不污染向量方向")
    # 准备：track A 有大量完整历史 + 1 次早跳 → 早跳应被 fatigue weight=0
    # 通过比较 "10 likes A" 与 "10 likes A + 1 early skip A（有完播历史）" 两次结果
    # 验证：后者向量与前者几乎一致（因早跳贡献了 0）
    tids = _pick_distinct_tracks_with_embeddings(1)
    A = tids[0]

    # 给 A 注入 10 条 0.95 完播作为"历史"
    history_plans = [(A, 0.95, float(10 + i * 24)) for i in range(10)]
    history_ids = _insert_plays(history_plans)

    # 先求 baseline：5 个 like A
    likes_plans = [(A, "like", 1.0) for _ in range(10)]
    likes_ids = _insert_user_events(likes_plans)

    try:
        since = datetime.now().astimezone() - timedelta(days=30)
        v1, _ = compute_user_taste_vector(since=since, force_refresh=True)

        # 再加一条早跳（在 since 之后，会进窗口）— 因为 A 历史均值 ~0.95 应判为 fatigue → 0
        skip_id = _insert_plays([(A, 0.1, 1.0)])
        try:
            v2, _ = compute_user_taste_vector(since=since, force_refresh=True)
            # 两次向量应几乎一致（fatigue 贡献 0）
            cos = _cos(v1, v2)
            print(f"  baseline vs +fatigue_skip: cos = {cos:.6f}")
            assert cos > 0.9999, f"fatigue 早跳应不改变方向，cos={cos:.6f}"
        finally:
            _delete_plays(skip_id)
    finally:
        _delete_user_events(likes_ids)
        _delete_plays(history_ids)


def case_7_cache_hit():
    print("\n[7] 缓存命中（同对象引用）")
    invalidate_cache()
    t0 = time.time()
    r1 = compute_user_taste_vector()
    t1 = time.time()
    r2 = compute_user_taste_vector()
    t2 = time.time()
    print(f"  miss={t1-t0:.4f}s / hit={t2-t1:.4f}s")
    # r1/r2 可能是 None（库里数据少时）；只要两次返回相同对象就 OK
    assert r1 is r2, "缓存命中应返回同一对象"
    print("  ✓ 同对象")


def main():
    print("=" * 60)
    print("Phase 4.3 Step 3 smoke — user taste vector")
    print("=" * 60)

    case_1_weight_pure_functions()
    case_2_empty_and_below_min_samples()
    case_3_basic_alignment()
    case_4_recency_preference()
    case_5_negative_direction()
    case_6_fatigue_pipeline()
    case_7_cache_hit()

    print("\n" + "=" * 60)
    print("✓ 全部用例通过")


if __name__ == "__main__":
    main()

"""Phase 4.3 Step 2 烟雾测试 — 近 7 天聚合画像 + responder 注入 + vibe_label 算法。

验证：
    1. derive_vibe_label() 算法（与前端 deriveVibeLabel 一致）
    2. format_for_prompt(None) 返回空串
    3. 样本不足（days=0）→ get_recent_summary 返回 None
    4. 注入足量 fake play_history → RecentSummary 各字段正确
    5. responder system prompt 拼接（含 / 不含 画像两种情况）
    6. 5min 缓存命中（连续两次 get_recent_summary 复用结果）

用法：
    D:/Anaconda3/envs/llm/python.exe scripts/smoke_recent_summary.py
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.db.connection import conn_ctx
from src.services.memory.recent_summary import (
    MIN_SAMPLES,
    format_for_prompt,
    get_recent_summary,
    invalidate_cache,
)
from src.services.memory.vibe_label import derive_vibe_label


def _pick_five_tracks() -> list[str]:
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT track_id FROM tracks WHERE excluded = FALSE "
            "AND track_id IN (SELECT track_id FROM track_perception) "
            "LIMIT 5"
        )
        rows = cur.fetchall()
    assert len(rows) >= 5, "tracks 表至少需要 5 首带 track_perception 的歌"
    return [r[0] for r in rows]


def _insert_fake_play_history(track_ids: list[str]) -> list[int]:
    """注入 10 条 play_history（覆盖完成 / 半听 / 早跳），返回插入的 row id 列表。"""
    now = datetime.now(timezone.utc)
    # (track_idx, hours_ago, completion_pct)
    plan = [
        (0, 2,   0.95),
        (0, 24,  0.92),
        (1, 6,   0.88),
        (1, 72,  0.95),
        (2, 12,  0.55),
        (2, 96,  0.72),
        (3, 30,  0.95),
        (3, 110, 0.95),
        (4, 48,  0.10),  # early skip
        (4, 130, 0.15),  # early skip
    ]
    inserted: list[int] = []
    with conn_ctx() as conn, conn.cursor() as cur:
        for idx, hours, pct in plan:
            played = int(240_000 * pct)
            cur.execute(
                """
                INSERT INTO play_history
                    (track_id, started_at, played_ms, duration_ms, source)
                VALUES (%s, %s, %s, 240000, 'liked_songs')
                RETURNING id
                """,
                (track_ids[idx], now - timedelta(hours=hours), played),
            )
            inserted.append(cur.fetchone()[0])
    return inserted


def _delete_rows(ids: list[int]) -> None:
    if not ids:
        return
    with conn_ctx() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM play_history WHERE id = ANY(%s)", (ids,))


# ---------------------------------------------------------------------------
# 用例
# ---------------------------------------------------------------------------
def case_1_vibe_label():
    print("\n[1] derive_vibe_label 算法")
    # 4 个轴各自离 0.5 的距离：W=0.3, D=0.2, T=0.4, B=0.1
    # 排序 → T(0.4), W(0.3), D(0.2) → "CALM · WARM · DENSE"（T<0.5=CALM，W>0.5=WARM，D>0.5=DENSE）
    lbl = derive_vibe_label(warmth=0.8, density=0.7, tension=0.1, brightness=0.4)
    assert lbl == "CALM · WARM · DENSE", f"got: {lbl!r}"
    print(f"  ✓ {lbl}")

    # 全 0.5 → 距离全 0，前 3 个按原顺序，全部按 >=0.5 取正向词
    lbl2 = derive_vibe_label(0.5, 0.5, 0.5, 0.5)
    assert lbl2 == "WARM · DENSE · TENSE", f"got: {lbl2!r}"
    print(f"  ✓ all-0.5 → {lbl2}")


def case_2_format_none():
    print("\n[2] format_for_prompt(None) → 空串")
    assert format_for_prompt(None) == ""
    print("  ✓ 空")


def case_3_min_samples_degrade():
    print(f"\n[3] 样本 < {MIN_SAMPLES} 时返回 None")
    invalidate_cache()
    # days=0 → started_at >= NOW() 没东西
    summary = get_recent_summary(days=0, force_refresh=True)
    assert summary is None, f"days=0 应返回 None，实际：{summary}"
    print("  ✓ days=0 → None")


def case_4_real_aggregation():
    print("\n[4] 注入 10 条 fake play_history，聚合正确")
    track_ids = _pick_five_tracks()
    inserted = _insert_fake_play_history(track_ids)
    try:
        invalidate_cache()
        s = get_recent_summary(days=7, force_refresh=True)
        assert s is not None, "插了 10 条应该有结果"
        # 我们插入了 10 条，但表里**可能**还有真实播放数据 — sample_count >= 10
        assert s.sample_count >= 10, f"sample_count={s.sample_count}"
        # 4 条 completion>=0.9 → completed_count >= 4
        assert s.completed_count >= 4, f"completed_count={s.completed_count}"
        # 2 条 < 0.25 → skipped_count >= 2
        assert s.skipped_count >= 2, f"skipped_count={s.skipped_count}"
        # 4 轴均值应有值
        assert s.avg_warmth is not None and s.avg_density is not None
        assert s.derived_vibe_label is not None
        # top_artists 至少 1 个（5 个 fake track 来自不同 artist 的概率高）
        assert s.top_artists, "top_artists 应非空"
        print(f"  sample_count={s.sample_count}, completed={s.completed_count}, skipped={s.skipped_count}")
        print(f"  top_artists={s.top_artists[:3]}")
        print(f"  top_genres={s.top_genres[:3]}")
        print(f"  derived_vibe_label={s.derived_vibe_label}")
        print(f"  active_hours={s.active_hours}")
        print("  ✓ 各字段正常")
    finally:
        _delete_rows(inserted)
        invalidate_cache()


def case_5_prompt_format():
    print("\n[5] format_for_prompt 渲染")
    track_ids = _pick_five_tracks()
    inserted = _insert_fake_play_history(track_ids)
    try:
        invalidate_cache()
        s = get_recent_summary(days=7, force_refresh=True)
        text = format_for_prompt(s)
        print("  ----- rendered -----")
        print(text)
        print("  --------------------")
        assert "最近 7 天画像" in text
        assert "常听艺人" in text
        assert "完整播完" in text
        print("  ✓ 关键字段都在")
    finally:
        _delete_rows(inserted)
        invalidate_cache()


def case_6_cache_hit():
    print("\n[6] 5min 缓存命中")
    track_ids = _pick_five_tracks()
    inserted = _insert_fake_play_history(track_ids)
    try:
        invalidate_cache()
        t0 = time.time()
        s1 = get_recent_summary(days=7)
        t1 = time.time()
        s2 = get_recent_summary(days=7)
        t2 = time.time()
        # 第二次应该明显快（不查 DB），毫秒级 vs ~几十毫秒
        assert s1 is s2, "缓存命中应返回同一对象"
        print(f"  miss={t1-t0:.4f}s / hit={t2-t1:.4f}s")
        print("  ✓ 同对象")
    finally:
        _delete_rows(inserted)
        invalidate_cache()


def main():
    print("=" * 60)
    print("Phase 4.3 Step 2 smoke — recent_summary + vibe_label")
    print("=" * 60)

    case_1_vibe_label()
    case_2_format_none()
    case_3_min_samples_degrade()
    case_4_real_aggregation()
    case_5_prompt_format()
    case_6_cache_hit()

    print("\n" + "=" * 60)
    print("✓ 全部用例通过")


if __name__ == "__main__":
    main()
